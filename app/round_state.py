# -*- coding: utf-8 -*-
"""回合状态机：Idle / Running / Paused。

对应 Unity 的 ActiveState（Idle / Running / Paused 那三个会话层状态），
但**只管"这一轮在不在跑"**，不碰数据、不碰网络。

Start、P、R、End 对回合状态的重复操作幂等。Session 另行管理本轮障碍。
"""

STATE_IDLE = "idle"
STATE_RUNNING = "running"
STATE_PAUSED = "paused"


class RoundState(object):
    """独立记录回合状态和当前连接的数据完整性。

    running 仅说明收到运行指令。断线时保留回合并重置快照，补齐 map 和
    meta 之后才可以申领。是否可以实际输出速度还要检查速度源自己的许可。
    """
    def __init__(self):
        self._state = STATE_IDLE
        self._map_ready = False
        self._meta_ready = False
        self._round_index = 0

    # ---------------- 只读 ----------------

    @property
    def state(self):
        return self._state

    @property
    def idle(self):
        return self._state == STATE_IDLE

    @property
    def running(self):
        return self._state == STATE_RUNNING

    @property
    def paused(self):
        return self._state == STATE_PAUSED

    @property
    def round_index(self):
        """第几轮（Start 进入 Running 时 +1），只用于日志。"""
        return self._round_index

    @property
    def map_ready(self):
        return self._map_ready

    @property
    def meta_ready(self):
        return self._meta_ready

    @property
    def has_snapshot(self):
        """图和点都到齐了，可以寻路。"""
        return self._map_ready and self._meta_ready

    @property
    def degraded(self):
        """在跑，但缺图或缺点 —— 不申领、不寻路，只告警。"""
        return self._state == STATE_RUNNING and not self.has_snapshot

    @property
    def can_claim(self):
        """允许发起障碍申领：正在跑、没暂停、数据齐。"""
        return self._state == STATE_RUNNING and self.has_snapshot

    # ---------------- 数据到齐 ----------------

    def mark_map_ready(self, terrain_changed):
        """收到一张可以用的地图。

        `terrain_changed` 为真表示换图了，此时上一条 meta 已经不属于这张图，
        必须等新的 meta 到了才算"数据齐"；若只是重发/重连补发，则保持不变。
        """
        self._map_ready = True
        if terrain_changed:
            self._meta_ready = False

    def mark_meta_ready(self):
        self._meta_ready = True

    def reset_snapshot(self):
        """连接断开：数据本身还在内存里，但"这一轮是否可信"要重新确认。"""
        self._map_ready = False
        self._meta_ready = False

    # ---------------- 命令 ----------------

    def on_command(self, command):
        """统一入口。返回 True 表示状态真的变了。"""
        if command == "Start":
            return self.on_start()
        if command == "P":
            return self.on_pause()
        if command == "R":
            return self.on_resume()
        if command == "End":
            return self.on_end()
        return False

    def on_start(self):
        """任何状态 → Running。重复 Start 不重置轮次。"""
        if self._state == STATE_RUNNING:
            return False

        if self._state == STATE_IDLE:
            self._round_index += 1

        self._state = STATE_RUNNING
        return True

    def on_pause(self):
        """Running → Paused。已经暂停/空闲时不动。"""
        if self._state != STATE_RUNNING:
            return False
        self._state = STATE_PAUSED
        return True

    def on_resume(self):
        """Paused → Running。已经在跑/空闲时不动。"""
        if self._state != STATE_PAUSED:
            return False
        self._state = STATE_RUNNING
        return True

    def on_end(self):
        """任何状态 → Idle。"""
        if self._state == STATE_IDLE:
            return False
        self._state = STATE_IDLE
        return True

    def snapshot(self):
        return ("state=%s map=%s meta=%s round=%d"
                % (self._state, self._map_ready, self._meta_ready, self._round_index))
