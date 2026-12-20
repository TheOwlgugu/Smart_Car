# -*- coding: utf-8 -*-
"""视觉障碍门控（纯逻辑，无 I/O、无模型、无时钟读取）。

输入是子进程回传的 `Detection(x, y, conf, ts)`（车体地面系，米），
以及父进程注入的当前 `Pose` 和主循环的 `now`。输出是**可以交给
Session.add_obstacle() 的格子**；本模块不碰网格、网络或落盘。

门限/去重/限频的权威定义在 Nanodocs/Nano/yolo-vision.md §6。
"""
import math
from collections import deque


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


class ObstaclePolicy(object):
    DEFAULT_MIN_CONFIDENCE = 0.5
    DEFAULT_MAX_DISTANCE_M = 3.0
    DEFAULT_MIN_FORWARD_M = 0.05
    DEFAULT_MAX_RESULT_AGE_S = 1.0
    DEFAULT_MAX_REPORTS_PER_SECOND = 2.0
    DEFAULT_MAX_PENDING = 8

    def __init__(self, cell_size,
                 min_confidence=DEFAULT_MIN_CONFIDENCE,
                 max_distance_m=DEFAULT_MAX_DISTANCE_M,
                 min_forward_m=DEFAULT_MIN_FORWARD_M,
                 max_result_age_s=DEFAULT_MAX_RESULT_AGE_S,
                 max_reports_per_second=DEFAULT_MAX_REPORTS_PER_SECOND,
                 max_pending=DEFAULT_MAX_PENDING):
        cell_size = float(cell_size)
        min_confidence = float(min_confidence)
        max_distance_m = float(max_distance_m)
        min_forward_m = float(min_forward_m)
        max_result_age_s = float(max_result_age_s)
        max_reports_per_second = float(max_reports_per_second)

        if not math.isfinite(cell_size) or cell_size <= 0.0:
            raise ValueError("cell_size 必须 > 0")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError("min_confidence 必须在 0..1")
        if not math.isfinite(max_distance_m) or max_distance_m <= 0.0:
            raise ValueError("max_distance_m 必须 > 0")
        if not math.isfinite(min_forward_m) or min_forward_m < 0.0:
            raise ValueError("min_forward_m 必须 >= 0")
        if not math.isfinite(max_result_age_s) or max_result_age_s <= 0.0:
            raise ValueError("max_result_age_s 必须 > 0")
        if not math.isfinite(max_reports_per_second) or max_reports_per_second <= 0.0:
            raise ValueError("max_reports_per_second 必须 > 0")
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("max_pending 必须是 >=1 的整数")

        self.cell_size = cell_size
        self.min_confidence = min_confidence
        self.max_distance_m = max_distance_m
        self.min_forward_m = min_forward_m
        self.max_result_age_s = max_result_age_s
        self.max_reports_per_second = max_reports_per_second
        self.max_pending = max_pending

        self._key = None
        self._seen = set()       # 待报 + 已报，同一轮/图/清空代次只出现一次
        self._pending = deque()  # (cell, ts)，FIFO；只存已通过全部门限的新格
        self._next_allowed = None
        self._stats = {
            "accepted": 0,
            "reported": 0,
            "invalid": 0,
            "stale": 0,
            "low_conf": 0,
            "far": 0,
            "pose": 0,
            "outside": 0,
            "duplicate": 0,
            "overflow": 0,
            "expired": 0,
        }

    # ---------------- 生命周期 ----------------

    def sync(self, round_index, map_id, clear_generation=None):
        """对齐到当前回合/地图/清空代次；任一变化就清空去重与待报队列。"""
        key = (round_index, map_id, clear_generation)
        if key != self._key:
            self._key = key
            self._seen = set()
            self._pending = deque()
            self._next_allowed = None

    # ---------------- 输入 ----------------

    def ingest(self, detection, pose, now, width, height):
        """吃进一条检测；通过所有门限则进待报队列并返回 True，否则 False。"""
        try:
            x, y, conf, ts = detection
        except (TypeError, ValueError):
            self._stats["invalid"] += 1
            return False

        if not all(_finite_number(v) for v in (x, y, conf, ts, now)):
            self._stats["invalid"] += 1
            return False
        x, y, conf, ts, now = [float(v) for v in (x, y, conf, ts, now)]

        age = now - ts
        if age > self.max_result_age_s:
            self._stats["stale"] += 1
            return False

        if conf < self.min_confidence:
            self._stats["low_conf"] += 1
            return False

        if x <= self.min_forward_m or math.hypot(x, y) > self.max_distance_m:
            self._stats["far"] += 1
            return False

        if pose is None:
            self._stats["pose"] += 1
            return False
        try:
            px, py, yaw = pose
        except (TypeError, ValueError):
            self._stats["pose"] += 1
            return False
        if not all(_finite_number(v) for v in (px, py, yaw)):
            self._stats["pose"] += 1
            return False
        px, py, yaw = float(px), float(py), float(yaw)

        # 车体系 (+x 前、+y 左) → 世界系 (+X 东、+Y 北)，yaw=0 朝东、逆时针为正。
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        world_x = px + x * cosine - y * sine
        world_y = py + x * sine + y * cosine
        if not math.isfinite(world_x) or not math.isfinite(world_y):
            self._stats["invalid"] += 1
            return False

        cell = (int(math.floor(world_x / self.cell_size)),
                int(math.floor(world_y / self.cell_size)))
        try:
            in_bounds = 0 <= cell[0] < int(width) and 0 <= cell[1] < int(height)
        except (TypeError, ValueError, OverflowError):
            in_bounds = False
        if not in_bounds:
            self._stats["outside"] += 1
            return False

        if cell in self._seen:
            self._stats["duplicate"] += 1
            return False
        if len(self._pending) >= self.max_pending:
            self._stats["overflow"] += 1
            return False

        self._seen.add(cell)
        self._pending.append((cell, ts))
        self._stats["accepted"] += 1
        return True

    # ---------------- 输出 ----------------

    def drain(self, now):
        """按限频弹出一个当前仍新鲜的待报格；返回 [] 或 [(cx, cy)]。"""
        if not _finite_number(now):
            return []
        now = float(now)

        while self._pending:
            _, ts = self._pending[0]
            if now - ts > self.max_result_age_s:
                cell, _ = self._pending.popleft()
                self._seen.discard(cell)
                self._stats["expired"] += 1
                continue
            break

        if not self._pending:
            return []
        if self._next_allowed is not None and now < self._next_allowed:
            return []

        cell, _ = self._pending.popleft()
        self._next_allowed = now + 1.0 / self.max_reports_per_second
        self._stats["reported"] += 1
        return [cell]

    # ---------------- 诊断 ----------------

    @property
    def pending_count(self):
        return len(self._pending)

    @property
    def stats(self):
        return dict(self._stats)

    def snapshot(self):
        dropped = sum(v for k, v in self._stats.items()
                      if k not in ("accepted", "reported"))
        return ("reports=%d pending=%d seen=%d dropped=%d"
                % (self._stats["reported"], len(self._pending),
                   len(self._seen), dropped))
