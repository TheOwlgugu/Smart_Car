"""底盘输出边界。只管理许可、编码和串口输出，不解析网络帧或计算路径。

速度源由装配层提供，单位为车体坐标系的 m/s、m/s、rad/s。
串口线程持有实际设备。这里设置的是它下一次发送的内容，并不保证硬件已经收到。
"""
import logging

logger = logging.getLogger("nano.drive")


def may_drive(session):
    """这一拍允不允许动：在跑、没暂停、且图和点都到齐（degraded 时不动）。"""
    state = session.round_state
    return state.running and not state.degraded


class DriveOutput(object):
    """连接速度源、车插件和串口。

    source 为 None 时只发停车帧。source.enabled 表示已启用该来源，source 自己管理命令许可。
    allowed 由回合状态决定。两者彼此独立，网络补发地图不应解除断线停车。

    只做三件事：把 `(vx, vy, wz)` 编成字节、交给 `serial`、在"不许动"时置停车帧。
    没接串口（PC 上只跑网络）时退化成空实现，其余逻辑照跑。
    """

    def __init__(self, car, serial, source, link=None, log=None):
        self._car = car
        self._serial = serial
        self._link = link
        self.source = source
        self._log = log or logger
        self._sending_velocity = False

    @property
    def fatal(self):
        return None if self._serial is None else self._serial.fatal

    @property
    def sample(self):
        return self._link.sample if self._link else None

    def tick(self, now, allowed):
        """主循环每 50ms 调一次。

        **每拍都必须 set_frame**：`serial_driver` 的看门狗只认"最近 `watchdog` 秒内
        收到过新帧"，省掉重复帧会让它在 0.3 秒后自己切到停车帧——车走不起来。
        """
        if not allowed or self.source is None or not self.source.enabled:
            self.idle()
            return

        vx, vy, wz = self.source.tick(now)
        self._write(vx, vy, wz)

    def idle(self):
        """立刻要求停车（并持续发停车帧）。重复调用无害。"""
        if self._sending_velocity:
            self._sending_velocity = False
            self._log.info("已置停车帧")
        if self._serial is not None:
            self._serial.set_idle()

    def shutdown(self):
        """退出前：先停，再关串口（`stop()` 自己还会补发几帧停车帧）。"""
        try:
            self.idle()
        finally:
            if self._serial is not None:
                self._serial.stop()

    def _write(self, vx, vy, wz):
        if self._serial is None:
            return
        if not self._sending_velocity:
            self._sending_velocity = True
            self._log.info("开始下发速度 vx=%.2f m/s wz=%.2f rad/s",
                           vx, wz)
        self._serial.set_frame(self._car.encode_velocity(vx, vy, wz))

    def snapshot(self):
        """仅采集计数和最近遥测的年龄，不在事件循环里等待串口数据。"""
        description = self.source.snapshot() if self.source is not None else "速度源未启用"
        if self._serial is None:
            return "底盘 未接（只跑网络）| %s" % description
        text = "底盘 tx=%d" % self._serial.tx_frames
        if self._link is not None:
            link = self._link.stats()
            age = link["age"]
            text += " rx=%d dropped=%d 遥测龄=%s" % (
                link["rx"], link["dropped"],
                "无" if age is None else "%.1fs" % age)
        return "%s | %s" % (text, description)
