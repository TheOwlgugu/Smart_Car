# -*- coding: utf-8 -*-
"""台架联调专用速度源：定速直行 / 停车。

它只回答一个问题："这一拍该发多少速度"。**没有终点判定、没有里程计、不认地图**，
只用于台架冒烟（``python3 -m user.main --bench-speed 0.15``）。后续由
``app/motion.Motion`` 换掉它，接口保持 ``tick(now) -> (vx, vy, wz)`` 不变。

约定（与 Nanodocs/Nano/car-motion.md §3 一致）：
    vx  前进为正，m/s
    vy  横向，本车恒 0（阿克曼不能横移）
    wz  角速度，rad/s，逆时针为正

静止时永远返回 ``(0.0, 0.0, 0.0)`` 而不是 ``None``：调用方不需要分支。
本模块是**纯计算**，不做 I/O、不读时钟（``now`` 由调用方传入），可以直接单测。
"""

#: 停车速度。用常量而不是每次新建元组，方便断言
ZERO = (0.0, 0.0, 0.0)


class BenchDrive(object):
    """定速直行。``speed == 0`` 表示关闭，此时 arm 也不会动。"""

    def __init__(self, speed=0.0, max_speed=None):
        requested = float(speed or 0.0)
        self._limit = abs(float(max_speed)) if max_speed is not None else None
        self._speed = _clamp(requested, self._limit)
        self._armed = False
        self._clamped = self._speed != requested

    # ---------------- 只读 ----------------

    @property
    def enabled(self):
        """配了非零速度。关闭时整个速度源等于不存在。"""
        return self._speed != 0.0

    @property
    def armed(self):
        """允许动（收到 Start / R 之后，P / End 之前）。"""
        return self._armed

    @property
    def speed(self):
        return self._speed

    @property
    def clamped(self):
        """构造时是否被速度上限夹过（日志用）。"""
        return self._clamped

    # ---------------- 状态迁移（命令） ----------------

    def arm(self, now=None):
        """``Start``：允许动。已 armed 时重复调用无害。"""
        self._armed = True

    def resume(self, now=None):
        """``R``：从暂停恢复。"""
        self._armed = True

    def pause(self, now=None):
        """``P``：立刻不许动（调用方还要负责把 0 发出去）。"""
        self._armed = False

    def stop(self, now=None):
        """``End`` / 退出：不许动。"""
        self._armed = False

    # ---------------- 每拍 ----------------

    def tick(self, now=None):
        """返回这一拍的速度 ``(vx, vy, wz)``。"""
        if not self._armed or not self.enabled:
            return ZERO
        return (self._speed, 0.0, 0.0)

    # ---------------- 日志 ----------------

    def snapshot(self):
        return "bench speed=%.2f armed=%s" % (self._speed, self._armed)


def _clamp(speed, limit):
    """把速度夹到 ±limit。limit 为 None 或 0 表示不夹。"""
    value = float(speed or 0.0)
    if limit:
        if value > limit:
            value = limit
        elif value < -limit:
            value = -limit
    return value
