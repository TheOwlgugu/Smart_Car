# -*- coding: utf-8 -*-
"""父进程胶水：视觉子进程结果 → 当前位姿 → 障碍门控 → 可提交的地图格。

`VisionBridge.tick(session, now)` 是 `user/main.py` 唯一调用点。它只做纯计算
和非阻塞 poll；不直接 `add_obstacle`、不碰网络/串口，方便单测注入假实现。
"""
import logging
import math
import time

from vision.contract import Pose
from vision.obstacle import ObstaclePolicy
from vision.supervisor import VisionSupervisor

logger = logging.getLogger("nano.vision")


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _value_or_default(config, key, default):
    value = config.get(key, default)
    return default if value is None else value


def make_pose_provider(config):
    """静态台架位姿：{"x":m,"y":m,"yaw":rad}；没配 → 永远 None（不上报）。"""
    if config is None:
        return lambda: None
    if not isinstance(config, dict):
        raise ValueError("vision.pose 必须是含 x/y/yaw 的对象")
    values = (config.get("x"), config.get("y"), config.get("yaw"))
    if not all(_finite_number(v) for v in values):
        raise ValueError("vision.pose.x/y/yaw 必须都是有限数值")
    pose = Pose(float(values[0]), float(values[1]), float(values[2]))
    return lambda: pose


class VisionBridge(object):
    def __init__(self, config, project_root, cell_size=None, log=None,
                 supervisor_factory=None, pose_provider=None, clock=None):
        cfg = dict(config or {})
        self._log = log or logger
        self._clock = clock or time.monotonic
        if cell_size is None:
            cell_size = _value_or_default(cfg, "cell_size", 1.0)
        if not _finite_number(cell_size) or float(cell_size) <= 0.0:
            raise ValueError("视觉使用的 cell_size 必须 > 0")

        self._policy = ObstaclePolicy(
            cell_size=float(cell_size),
            min_confidence=_value_or_default(
                cfg, "min_confidence", ObstaclePolicy.DEFAULT_MIN_CONFIDENCE),
            max_distance_m=_value_or_default(
                cfg, "max_distance_m", ObstaclePolicy.DEFAULT_MAX_DISTANCE_M),
            min_forward_m=_value_or_default(
                cfg, "min_forward_m", ObstaclePolicy.DEFAULT_MIN_FORWARD_M),
            max_result_age_s=_value_or_default(
                cfg, "max_result_age_s", ObstaclePolicy.DEFAULT_MAX_RESULT_AGE_S),
            max_reports_per_second=_value_or_default(
                cfg, "max_reports_per_second",
                ObstaclePolicy.DEFAULT_MAX_REPORTS_PER_SECOND),
            max_pending=_value_or_default(
                cfg, "max_pending", ObstaclePolicy.DEFAULT_MAX_PENDING),
        )

        if pose_provider is None:
            if cfg.get("pose") is None:
                self._log.warning("vision.pose 未配置：只跑推理，不会向地图上报障碍")
            pose_provider = make_pose_provider(cfg.get("pose"))
        self._pose_provider = pose_provider

        maker = supervisor_factory or VisionSupervisor
        self._supervisor = maker(cfg, project_root, log=self._log)
        self._started = False
        self._stopped = False

    # ---------------- 生命周期 ----------------

    def start(self):
        if self._started:
            return self
        if self._stopped:
            raise RuntimeError("VisionBridge 已停止，不能再次启动")
        self._supervisor.start()
        self._started = True
        return self

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        self._supervisor.stop()

    # ---------------- 主循环每 tick ----------------

    def tick(self, session, now=None):
        """返回这一拍允许提交给 Session.add_obstacle() 的格子（0 或 1 个）。"""
        now = self._clock() if now is None else now
        # 无论是否在跑都先把队列读空：暂停/空闲/降级期间的结果直接丢，不跨回合积压。
        detections = self._supervisor.poll(now)
        if not session.round_state.can_claim:
            return []

        grid = session.grid
        self._policy.sync(session.round_state.round_index, grid.map_id(),
                          session.local_clear_generation)
        if detections:
            pose = self._pose_provider() if self._pose_provider is not None else None
            for detection in detections:
                self._policy.ingest(detection, pose, now, grid.width, grid.height)
        return self._policy.drain(now)

    # ---------------- 诊断 ----------------

    @property
    def policy(self):
        return self._policy

    @property
    def supervisor(self):
        return self._supervisor

    def snapshot(self):
        return "worker[%s] policy[%s]" % (
            self._supervisor.snapshot(), self._policy.snapshot())
