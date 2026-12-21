"""离线联调的假障碍。只产生格子坐标，真实的去重、存盘和申领仍由 Session 处理。"""

INJECT_DELAY = 2.0  # 秒，从首个处于 Running 的控制周期起算


def parse_injects(values, log):
    """接受 X,Y 或 X;Y。单个坏参数只告警，不影响其他点。"""
    points = []
    for text in values:
        parts = text.replace(";", ",").split(",")
        if len(parts) != 2:
            log.warning("忽略格式不对的 --inject: %s", text)
            continue
        try:
            points.append((int(parts[0]), int(parts[1])))
        except ValueError:
            log.warning("忽略不是整数的 --inject: %s", text)
    return points


class ObstacleInjector:
    """每次程序启动仅触发一次，保持原 --inject 行为。

    暂停期间不提交，但单调时钟继续走。恢复时若已到期，立即返回全部坐标。
    重复 Start 不重置计时器。是否接受越界、重复或无地图的点由会话决定。
    """

    def __init__(self, points, log):
        self._pending = points
        self._log = log
        self._deadline = None

    def tick(self, session, now):
        """now 为单调时钟秒数。接口与 VisionBridge 的产出格式一致。"""
        if not self._pending or not session.round_state.running:
            return []
        if self._deadline is None:
            self._deadline = now + INJECT_DELAY
        if now < self._deadline:
            return []
        points, self._pending = self._pending, []
        self._log.info("已注入障碍 %s", points)
        return points
