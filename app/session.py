# -*- coding: utf-8 -*-
"""会话：把帧、状态机、地图和落盘串起来。

收帧与周期接口返回待发帧列表，分别由 NetworkClient 和 runtime.scheduler 发送。
这样会话层完全不知道自己跑在 WebSocket 上，能被单测直接驱动。

对应关系（见 Nanodocs/Nano/nano-architecture.md）：
    帧编解码   → driver/protocol
    回合状态   → app/round_state
    申领协商   → app/claim
    地图与点   → app/map_manager
    落盘       → driver/storage（通过注入的 storage 钩子，可为 None）
"""
import logging
import time

from app import path_planner
from app.claim import ClaimMachine
from app.map_manager import MapGrid
from app.round_state import RoundState
from driver import protocol

logger = logging.getLogger("nano.session")

#: push 之后等广播的宽限期。这段时间内不再申领，避免"push 完立刻又抢号"的空转；
#: 超时还没等到 meta 就认为这条 push 丢了，允许重试（自愈）。
AWAIT_META_GRACE = 2.0

#: 单次寻路耗时超过它就记 warning（2026-12-23 本地最大图实测最坏 ~78ms）。
PATH_SLOW_WARN_SECONDS = 0.5


class Session(object):
    """每次程序启动创建一次，网络重连时沿用同一实例。

    grid 保存地形与点，round_state 决定当前数据能否使用，claim 跟踪申领。
    now 一律由事件循环传入，单位为单调时钟秒。存储回调失败只记录日志，
    内存状态仍然生效。底盘的停车顺序由 runtime.commands 保证。
    """
    def __init__(self, car_id, storage=None, grid=None, claim=None,
                 round_state=None, log=None, turn_penalty=1.0):
        self.car_id = car_id
        self._storage = storage
        self._grid = grid if grid is not None else MapGrid()
        self._claim = claim if claim is not None else ClaimMachine()
        self._round = round_state if round_state is not None else RoundState()
        self._log = log or logger
        self._turn_penalty = float(turn_penalty)

        self._await_meta_until = 0.0
        self._frames_in = 0
        self._frames_out = 0
        self._pushes = 0
        self._local_clear_generation = 0

        # M2 寻路结果（内存里的当前一份；历史在 MAP/path/path<X>.<Y>.json）
        self._path_points = None        # 压缩拐点序列，含起点/终点；None = 无解/未算
        self._path_version = None       # 形如 "1.1"；None 表示当前没有有效路径
        self._path_key = None           # 上次计算的输入签名
        self._path_major = None         # 当前 path 大版本（来自 meta.Version）
        self._path_minor = 0            # 本地重算修订号（不跟 claim 的 n）

    # ---------------- 只读 ----------------

    @property
    def grid(self):
        return self._grid

    @property
    def path(self):
        """S2 吃的压缩拐点序列（含起点/终点）；没有路径时 None。"""
        return None if self._path_points is None else list(self._path_points)

    @property
    def path_version(self):
        """当前路径版本（形如 "1.1"）；没有路径时 None。"""
        return self._path_version

    @property
    def claim(self):
        return self._claim

    @property
    def round_state(self):
        return self._round

    @property
    def local_clear_generation(self):
        """本地障碍集合被清空的次数（Start/End；给视觉去重判断新一轮用）。

        注意 `Start` 从 Paused / Running 回来时 `round_index` 不变（RoundState 的
        既有语义），但 `_grid.clear_round()` 仍会清本地障碍，所以视觉不能只看
        round_index；这个只读计数专门让上层识别“集合真的被清过”。
        """
        return self._local_clear_generation

    @property
    def stats(self):
        return {"in": self._frames_in, "out": self._frames_out, "push": self._pushes}

    def snapshot(self):
        return "%s | %s | %s" % (self._round.snapshot(), self._claim.snapshot(),
                                 self._grid.snapshot())

    # ---------------- 连接 ----------------

    def on_connected(self, now):
        """连上了：立刻 hello（protocol §2），并清掉上一轮的申领残留。"""
        self._claim.on_end(now)
        self._round.reset_snapshot()
        self._await_meta_until = 0.0
        self._log.info("已连接，发送 hello（carId=%s）", self.car_id)
        return self._out([protocol.encode_hello(self.car_id)])

    def on_disconnected(self, now):
        """断开：放弃手上的申领。内存里的数据保留，但不再被当作可信快照。"""
        self._claim.on_end(now)
        self._round.reset_snapshot()
        self._await_meta_until = 0.0
        self._log.warning("连接断开（%s）", self.snapshot())
        return []

    # ---------------- 收帧 ----------------

    def on_text(self, text, now):
        """收到一帧原始文本，返回要回的帧。"""
        self._frames_in += 1
        frame = protocol.decode_frame(text)

        if frame.kind == protocol.KIND_EMPTY:
            return []

        if frame.kind == protocol.KIND_BAD:
            self._log.warning("丢弃坏帧：%s", frame.detail)
            return []

        if frame.kind == protocol.KIND_CMD:
            return self._on_command(frame.cmd, now)

        if frame.cmd == "map":
            return self._on_map(frame.data, text, now)
        if frame.cmd == "meta":
            return self._on_meta(frame.data, now)
        if frame.cmd == "ack":
            return self._on_ack(frame.data, now)
        if frame.cmd == "no":
            return self._on_no(frame.data, now)

        self._log.debug("忽略未知 cmd：%s", frame.cmd)
        return []

    # ---------------- 主动驱动 ----------------

    def tick(self, now):
        """主循环每 50ms 调一次：该申领就发 req。"""
        want = (self._round.can_claim
                and self._grid.dirty
                and now >= self._await_meta_until)

        n = self._claim.tick(now, want)
        if n is None:
            return []

        self._log.info("申领 %d.%d（未同步障碍 %d 个）",
                       self._claim.x, n, len(self._grid.unsynced))
        return self._out([protocol.encode_req(self._claim.x, n)])

    def add_obstacle(self, x, y, now):
        """接收格子坐标，更新本地图并落盘，不在这里直接发 req。

        同一拍可以有多个来源。下一次 tick 统一判断是否需要申请版本，
        收到 ack 后才发送 push，最终以服务器广播的 meta 确认。
        """
        if not self._grid.ready:
            self._log.warning("还没有地图，忽略障碍 (%d,%d)", x, y)
            return []

        if not self._grid.add_obstacle(x, y):
            return []

        self._log.info("发现障碍 (%d,%d)，当前未同步 %d 个",
                       x, y, len(self._grid.unsynced))
        self._persist_tmap()
        self._recompute_path()
        return []

    # ---------------- 各类帧 ----------------

    def _on_map(self, data, raw_frame, now):
        try:
            width, height, cells = protocol.parse_map(data)
        except protocol.FrameError as exc:
            self._log.warning("map 帧拒收：%s", exc)
            return []

        changed = self._grid.load_map(width, height, cells, data.get("Geo"))
        if changed:
            self._clear_paths()
        self._round.mark_map_ready(changed)

        self._log.info("收到地图 %s（%dx%d，%s）",
                       self._grid.map_id(), width, height,
                       "换图，点集合已清空" if changed else "同图重发，保留点集合")

        self._persist_map(raw_frame)
        self._recompute_path()
        return []

    def _on_meta(self, data, now):
        try:
            version, points = protocol.parse_meta(data)
        except protocol.FrameError as exc:
            self._log.warning("meta 帧拒收：%s", exc)
            return []

        major, minor = protocol.parse_version(version)
        version_changed = self._claim.on_meta(major, now)

        added, _, _ = self._grid.apply_points(version, points)
        self._round.mark_meta_ready()
        self._await_meta_until = 0.0

        self._log.info("收到 meta %s：障碍 %d 个（新增 %d）起点 %s 终点 %s%s",
                       version, len(self._grid.server_obstacles), added,
                       self._grid.start, self._grid.goal,
                       "，大版本变化" if version_changed else "")

        self._persist_meta(version, points)
        self._recompute_path()
        return []

    def _on_ack(self, data, now):
        try:
            x, n = protocol.parse_claim(data)
        except protocol.FrameError as exc:
            self._log.warning("ack 帧拒收：%s", exc)
            return []

        self._claim.on_ack(x, n, now)
        self._await_meta_until = now + AWAIT_META_GRACE
        self._pushes += 1

        points = self._grid.to_push_points()
        self._log.info("拿到 %d.%d，立刻 push %d 个障碍", x, n, len(points))
        return self._out([protocol.encode_push(points)])

    def _on_no(self, data, now):
        try:
            x, n = protocol.parse_claim(data)
        except protocol.FrameError as exc:
            self._log.warning("no 帧拒收：%s", exc)
            return []

        old_x = self._claim.x
        self._claim.on_no(x, n, now)
        self._log.info("被拒 %d.%d（本地大版本 %d → %d，%d 秒后重试）",
                       x, n, old_x, self._claim.x,
                       max(0.0, self._claim.retry_at - now))
        return []

    def _on_command(self, command, now):
        # 回合状态幂等不代表本地数据保持不变。重复 Start 也要清本地集合，
        # 视觉去重使用 local_clear_generation 识别这种情况。
        changed = self._round.on_command(command)
        had_local = bool(self._grid.local_obstacles)

        if command == "Start":
            self._grid.clear_round()
            self._local_clear_generation += 1
            self._claim.reset_for_round(now)
            if had_local:
                self._persist_tmap()
        elif command == "End":
            self._grid.clear_round()
            self._local_clear_generation += 1
            self._claim.on_end(now)
            if had_local:
                self._persist_tmap()

        if changed:
            self._log.info("命令 %s → %s", command, self._round.state)
        else:
            self._log.debug("命令 %s 幂等忽略（已在 %s）", command, self._round.state)

        if self._round.degraded:
            self._log.warning("在跑但数据不齐（需先 Send）：%s", self._round.snapshot())

        if command == "End":
            self._drop_runtime_path()
        elif command == "R":
            self._recompute_path(force=True)
        else:
            self._recompute_path()
        return []

    # ---------------- 寻路（M2） ----------------

    def _path_origin(self):
        """当前车所在格：有融合定位的 cell 就用它，否则退回 _M 的起点格。"""
        tracker = getattr(self, "position", None)
        if tracker is not None:
            try:
                state = tracker.snapshot()
            except Exception:
                state = None
            cell = getattr(state, "cell", None)
            if cell is not None:
                return (int(cell[0]), int(cell[1]))
        return self._grid.start

    def _recompute_path(self, force=False):
        """数据到齐/变化时重算。只在事件时发生，不进 50ms tick。"""
        if not self._round.has_snapshot:
            return
        start = self._path_origin()
        goal = self._grid.goal
        major = protocol.parse_version(self._grid.version)[0]
        key = (major, self._grid.map_id(), tuple(self._grid.obstacles()), start, goal)
        if not force and key == self._path_key:
            return

        began = time.monotonic()
        points = path_planner.find_path(self._grid, start, goal,
                                        self._turn_penalty, log=self._log)
        elapsed = time.monotonic() - began
        if elapsed > PATH_SLOW_WARN_SECONDS:
            self._log.warning("寻路耗时 %.2fs（阈值 %.1fs），地图 %s",
                              elapsed, PATH_SLOW_WARN_SECONDS, self._grid.map_id())
        if points is None:
            self._path_points = None
            self._path_version = None
            self._path_key = key
            return

        minor = 0 if self._path_major != major else self._path_minor + 1
        version = protocol.format_version(major, minor)
        doc = path_planner.build_document(points, version, self._grid.obstacles())
        self._path_major = major
        self._path_minor = minor
        self._path_points = tuple(points)
        self._path_version = version
        self._path_key = key
        self._log.info("寻路 path %s：%d 个拐点（起点 %s 终点 %s）",
                       version, len(points), start, goal)
        self._persist_path(doc)

    def _clear_paths(self):
        """真换图：丢掉内存结果 + 清空磁盘 path 历史。"""
        self._path_points = None
        self._path_version = None
        self._path_key = None
        self._path_major = None
        self._path_minor = 0
        clear = getattr(self._storage, "clear_paths", None)
        if clear is not None:
            try:
                clear()
            except Exception as exc:
                self._log.error("清空 path 失败：%s", exc)

    def _drop_runtime_path(self):
        """End：只清内存中的当前路径；历史 path 文件保留。"""
        self._path_points = None
        self._path_version = None
        self._path_key = None

    # ---------------- 落盘 ----------------

    def _persist_path(self, doc):
        writer = getattr(self._storage, "on_path", None)
        if writer is None:
            return
        try:
            writer(doc)
        except Exception as exc:
            self._log.error("落盘 path 失败：%s", exc)

    def _persist_map(self, raw_frame):
        if self._storage is None:
            return
        try:
            self._storage.on_map(self._grid, raw_frame)
        except Exception as exc:      # 落盘失败不许影响会话
            self._log.error("落盘 map 失败：%s", exc)

    def _persist_meta(self, version, points):
        if self._storage is None:
            return
        try:
            self._storage.on_meta(self._grid, version, points)
        except Exception as exc:
            self._log.error("落盘 meta 失败：%s", exc)

    def _persist_tmap(self):
        if self._storage is None:
            return
        try:
            self._storage.on_tmap(self._grid)
        except Exception as exc:
            self._log.error("落盘 Tmap 失败：%s", exc)

    # ---------------- 内部 ----------------

    def _out(self, frames):
        self._frames_out += len(frames)
        return frames
