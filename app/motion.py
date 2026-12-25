# -*- coding: utf-8 -*-
"""S2 运动闭环：vx/wz 积分里程计 + 纯追踪（pure pursuit）。

规格见 Nanodocs/Nano/car-motion.md §4–§6 / §9 与 open-decisions §B（B1–B4
先按建议写死，均为**台架初值，待实测回填**）：

    - 里程计：每帧遥测按时间戳 dt 积分 vx / wz；vy 保留公式位置，本车恒 0。
    - 跟踪：输入是 path.md 的压缩拐点序列，内部用 path_planner.expand()
      展开成逐格四邻接序列；把每格中心当路径点（§3：world = (cell+0.5)*cell_size）。
    - 前视距离 Ld=0.8 格；ω = 2 v sinα / Ld；到拐角前降速；
      距终点 < 0.2 格即 v=0（并减速滑入）。
    - P/R：暂停保留位姿、挡位；R 从「当前位姿」重新锚到路径最近点，
      不沿用暂停前的进度。End / 断线只挡速度源（调用方已先停车）。
    - 对外只读 `pose`（Pose = (x, y, yaw)），不暴露积分器。

本模块是纯计算：不读时钟、不碰 I/O。时间由调用方传 `now` / 遥测时间戳。
`tick(now)` 返回 `Velocity(vx, vy, wz)`（也是可解包的 3 元组），
未获许可 / 已到点 / 遥测中断 / 无路径时返回零速度。
"""
import logging
import math
from collections import namedtuple

from app import path_planner
from app.localization import Pose

logger = logging.getLogger("nano.motion")

Velocity = namedtuple("Velocity", "vx vy wz")
ZERO = Velocity(0.0, 0.0, 0.0)

# ---- 台架初值，待实测回填（open-decisions §B1–B4；别当标定结论） ----
LOOKAHEAD_CELLS = 0.8      # Ld，格（§5 建议值）
ARRIVE_CELLS = 0.05        # 到点判据，格（验收上限 0.2 格；自适应前视后收到 0.05）
CORNER_SLOW_CELLS = 1.0    # 离拐点多少格开始降速
CORNER_MIN_FACTOR = 0.35   # 紧贴拐点时的最低速度系数
GOAL_SLOW_CELLS = 0.2      # 距终点多少格开始滑入（3 m 格下=0.6 m，不能太大否则整格都在爬）
GOAL_MIN_FACTOR = 0.2      # 滑入段最低速度系数（不能正好 0，否则只渐近不到点）
CURVATURE_GAIN = 1.0       # 曲率降速：v /= 1 + gain*|κ|（κ=2 sinα / Ld）
TELEMETRY_TIMEOUT = 1.0    # 遥测超过多久没更新算中断（§6：停 + 报错）


def _wrap(angle):
    """把角度折回 (-π, π]。"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


class Motion(object):
    """里程计 + 纯追踪。既当速度源，又只通过 ``pose`` 对外给位姿。

    ``path`` 可以传 path.md 的压缩拐点序列（也接受已展开的逐格序列，expand 幂等）。
    ``observe(telemetry, ts)`` 必须由运行层**每拍**喂最新一帧遥测（暂停时也喂，
    否则 1s 后会判遥测中断）；本类不看时钟。
    """

    def __init__(self, path=None, cell_size=1.0, max_speed=0.5,
                 max_yaw_rate=1.0, lookahead=LOOKAHEAD_CELLS,
                 arrive=ARRIVE_CELLS, steer_trim=0.0, log=None):
        self._cell_size = float(cell_size)
        self._max_speed = abs(float(max_speed))
        self._max_yaw_rate = abs(float(max_yaw_rate))
        self._lookahead = float(lookahead) * self._cell_size
        self._arrive = float(arrive) * self._cell_size
        # 转向零位前馈：wz += steer_trim * vx（(rad/s)/(m/s)）。标定值走 config；默认 0。
        self._steer_trim = float(steer_trim)
        if self._cell_size <= 0.0 or self._lookahead <= 0.0 or self._arrive < 0.0:
            raise ValueError("cell_size / lookahead 必须为正，arrive 不能为负")
        self._log = log or logger

        self._pose = None
        self._cells = None
        self._points = None
        self._corners = []
        self._total = 0.0
        self._s = 0.0
        self._armed = False
        self._done = False
        self._timed_out = False
        self._last_sample_ts = None

        if path is not None:
            self.set_path(path, reset_pose=True)

    # ---------------- 只读 ----------------

    @property
    def enabled(self):
        """有可跟踪的路径。速度源接口用；和是否 armed 是两件事。"""
        return self._points is not None

    @property
    def armed(self):
        return self._armed

    @property
    def done(self):
        return self._done

    @property
    def pose(self):
        """只读里程计位姿。Pose(x, y, yaw)：米、弧度，yaw=0 朝 +X。"""
        return self._pose

    @property
    def timed_out(self):
        """最近是否因遥测中断被挡在零速度。"""
        return self._timed_out

    # ---------------- 路径 ----------------

    def set_path(self, points, reset_pose=False):
        """装一条压缩拐点序列，展开成逐格路径并换成格中心世界坐标。

        ``reset_pose=True``（首条路径）：把车放到起点格中心，初始 yaw
        取第一段方向（car-motion §5 假设）。中途重算则保留位姿，
        把路径进度重新锚到离车最近的路径点（B3）。
        """
        cells = path_planner.expand(points)
        if not cells:
            raise ValueError("空路径")
        self._cells = [(int(x), int(y)) for x, y in cells]
        self._points = [((x + 0.5) * self._cell_size,
                         (y + 0.5) * self._cell_size)
                        for x, y in self._cells]
        self._total = (len(self._points) - 1) * self._cell_size
        self._corners = []
        for i in range(1, len(self._cells) - 1):
            a = (self._cells[i][0] - self._cells[i - 1][0],
                 self._cells[i][1] - self._cells[i - 1][1])
            b = (self._cells[i + 1][0] - self._cells[i][0],
                 self._cells[i + 1][1] - self._cells[i][1])
            if a != b:
                self._corners.append(i * self._cell_size)

        if reset_pose or self._pose is None:
            x, y = self._points[0]
            if len(self._cells) > 1:
                a, b = self._cells[0], self._cells[1]
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            else:
                yaw = 0.0
            self._pose = Pose(x, y, yaw)
            self._s = 0.0
        else:
            self._s = self._nearest_s()
        self._done = False

    # ---------------- 状态迁移（命令） ----------------

    def arm(self, now=None):
        """Start：允许动。没有路径时也不会产生速度（enabled=False）。"""
        self._armed = True

    def resume(self, now=None):
        """R：从暂停恢复，并从**当前位姿**重新锚到路径最近点（B3）。"""
        self._armed = True
        self._timed_out = False
        if self._points is not None:
            self._s = self._nearest_s()

    def pause(self, now=None):
        """P：立刻不许动（调用方负责把 0 帧发出去）；位姿与进度保留。"""
        self._armed = False

    def stop(self, now=None):
        """End / 退出：不许动。"""
        self._armed = False

    # ---------------- 遥测 → 里程计（§4） ----------------

    def observe(self, telemetry, ts):
        """喂一帧遥测并积分里程计。

        telemetry 需要 ``vx``（m/s）和 ``wz``（rad/s）；vy 缺失按 0。
        dt 用两帧的 ts 差（秒）。第一帧只建立时间基线；dt<=0 忽略；
        dt 超过 TELEMETRY_TIMEOUT 视为中断：不积分，标记 timed_out，等新帧恢复。
        """
        if self._last_sample_ts is None:
            self._last_sample_ts = ts
            return
        dt = ts - self._last_sample_ts
        if dt <= 0.0:
            return
        self._last_sample_ts = ts
        if dt > TELEMETRY_TIMEOUT:
            self._timed_out = True
            self._log.warning("遥测中断 %.2fs（阈值 %.1fs）", dt, TELEMETRY_TIMEOUT)
            return
        self._timed_out = False
        if self._pose is None:
            return

        vx = float(telemetry.vx)
        vy = float(getattr(telemetry, "vy", 0.0))
        wz = float(telemetry.wz)
        yaw = self._pose.yaw
        c, s = math.cos(yaw), math.sin(yaw)
        self._pose = Pose(
            self._pose.x + (vx * c - vy * s) * dt,
            self._pose.y + (vx * s + vy * c) * dt,
            _wrap(yaw + wz * dt),
        )

    # ---------------- 每拍速度（§5） ----------------

    def tick(self, now=None):
        """返回这拍 Velocity(vx, vy, wz)。零速度时 vy 也恒 0。"""
        if not self._armed or not self.enabled or self._done:
            return ZERO
        if self._last_sample_ts is None:
            return ZERO
        if now is not None and now - self._last_sample_ts > TELEMETRY_TIMEOUT:
            if not self._timed_out:
                self._timed_out = True
                self._log.warning("遥测超过 %.1fs 没更新，停车等待",
                                  TELEMETRY_TIMEOUT)
        if self._timed_out:
            return ZERO

        goal_x, goal_y = self._points[-1]
        d_goal = math.hypot(goal_x - self._pose.x, goal_y - self._pose.y)
        if d_goal <= self._arrive:
            self._done = True
            return ZERO

        # 进度只进不退；R/set_path 时已重新锚定。
        nearest = self._nearest_s()
        if nearest > self._s:
            self._s = nearest
        # 终点附近自适应缩短前视：目标还是终点，但转向增益不再被 2.4 m 的 Ld 稀释。
        # d_goal → 小的时候 Ld_eff 收小（下限 0.15 格），否则纯追踪在终点会绕圈，
        # 只能靠 0.2 格的到点半径粗粗停住。2026-12-25 仿真：收到 0.05 格仍能收敛。
        ld = self._lookahead
        if d_goal < ld:
            ld = max(0.15 * self._cell_size, d_goal)
        target_s = min(self._total, self._s + ld)
        tx, ty = self._point_at(target_s)
        alpha = _wrap(math.atan2(ty - self._pose.y, tx - self._pose.x)
                      - self._pose.yaw)
        sin_a = math.sin(alpha)

        v = self._max_speed
        # 纯追踪的转向需求 + 侧向（曲率）降速。
        if abs(sin_a) > 1e-9:
            v = min(v, self._max_yaw_rate * ld
                    / (2.0 * abs(sin_a)))
        kappa = 2.0 * sin_a / ld
        v = v / (1.0 + CURVATURE_GAIN * abs(kappa) * self._cell_size)
        # 到拐点前线性降速，拐点处最低 CORNER_MIN_FACTOR 倍。
        d_corner = self._corner_ahead()
        if d_corner is not None:
            span = CORNER_SLOW_CELLS * self._cell_size
            if d_corner < span:
                factor = max(CORNER_MIN_FACTOR, d_corner / span)
                v *= factor
        # 到终点前滑入（最低 0.2×，不给 0 是避免永远停在 0.2 格边界外）。
        span = GOAL_SLOW_CELLS * self._cell_size
        factor = max(GOAL_MIN_FACTOR, (d_goal - self._arrive) / span)
        v = min(v, self._max_speed * factor)

        if v <= 0.0:
            return ZERO
        wz = 2.0 * v * sin_a / ld
        wz += self._steer_trim * v
        if wz > self._max_yaw_rate:
            wz = self._max_yaw_rate
        elif wz < -self._max_yaw_rate:
            wz = -self._max_yaw_rate
        return Velocity(v, 0.0, wz)

    # ---------------- 路径几何 ----------------

    def _nearest_s(self):
        """位姿到折线的最近投影，返回对应弧长（米）。"""
        best_d2 = float("inf")
        best_s = self._s
        px, py = self._pose.x, self._pose.y
        cs = self._cell_size
        for i in range(len(self._points) - 1):
            ax, ay = self._points[i]
            bx, by = self._points[i + 1]
            dx, dy = bx - ax, by - ay
            t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx, qy = ax + dx * t, ay + dy * t
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = (i + t) * cs
        return best_s

    def _point_at(self, s):
        """弧长 s 处的世界坐标点（折线是每格一段，等长）。"""
        if s <= 0.0:
            return self._points[0]
        if s >= self._total:
            return self._points[-1]
        cs = self._cell_size
        i = int(s / cs)
        if i >= len(self._points) - 1:
            i = len(self._points) - 2
        t = (s - i * cs) / cs
        ax, ay = self._points[i]
        bx, by = self._points[i + 1]
        return (ax + (bx - ax) * t, ay + (by - ay) * t)

    def _corner_ahead(self):
        """前方最近的拐点距离（米）；没有拐点返回 None。"""
        for s in self._corners:
            if s > self._s + 1e-9:
                return s - self._s
        return None

    # ---------------- 日志 ----------------

    def snapshot(self):
        pose = self._pose
        if pose is None:
            return "motion 无路径"
        return ("motion pose=(%.2f,%.2f,%.2f) s=%.2f/%.2f "
                "armed=%s done=%s%s"
                % (pose.x, pose.y, pose.yaw, self._s, self._total,
                   self._armed, self._done,
                   " telemetry_lost" if self._timed_out else ""))
