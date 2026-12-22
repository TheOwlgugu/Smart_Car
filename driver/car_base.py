# -*- coding: utf-8 -*-
"""车驱动插件的契约。

车队里的小车不一定同一款：帧格式不同、单位不同、运动能力也不同（阿克曼不能横移，
麦轮可以）。所以**"怎么和这款车说话"被抽成插件**，放在 ``asset/`` 下，一款车一个文件；
上层（``app/motion.py``、``tools/teleop.py``、``tools/drive_cli.py``）只认这个接口。

三层关系::

    app/motion.py / tools/*        业务：要往哪走、走多快
            ↓ 只依赖接口
    driver/car_base.py             契约：CarDriver / Capabilities / Telemetry
            ↑ 实现
    asset/wheeltec_r550.py         某款车：帧格式、能力、遥测解码
            ↓ 产出字节
    driver/serial_driver.py        纯字节管道 + 看门狗（不认识帧含义）

为什么遥测要归一化：上层不该关心这款车是 13 线霍尔还是 500 线光电。
插件负责把自家协议换算成 SI 单位（m/s、rad/s、V），上层只吃统一结构。
"""
import importlib
import logging
import re
import time
from collections import namedtuple

logger = logging.getLogger("nano.car")

#: 插件只允许从 ``asset/`` 目录加载，且模块名必须是这种形态。
#: 配置里写什么就 import 什么是注入漏洞，所以要卡死。
PLUGIN_PACKAGE = "asset"
_PLUGIN_NAME = re.compile(r"^[a-z][a-z0-9_]*$")

#: 一款车的运动能力。上层靠它决定"能不能横移、能不能原地转、转弯多急"。
#:
#: holonomic             能不能横移（麦轮/全向 True，阿克曼/差速 False）
#: can_rotate_in_place   能不能原地转向（麦轮 True，阿克曼 False）
#: min_turn_radius       最小转弯半径，m（不能原地转的车必须有值）
#: max_speed             建议线速度上限，m/s（策略值，不是硬件极限）
#: max_yaw_rate          建议角速度上限，rad/s
Capabilities = namedtuple(
    "Capabilities",
    "holonomic can_rotate_in_place min_turn_radius max_speed max_yaw_rate")

#: 归一化遥测。**单位一律 SI**，车自己的换算在插件里做完。
#:
#: vx/vy  车体系速度，m/s（vy 只对全向底盘有意义）
#: wz     车体系角速度，rad/s（逆时针为正）
#: voltage 电池电压，V（没有电压检测的车给 0）
#: enabled 底盘是否处于可运动状态（急停/失能时为 False）
#: raw     原始帧字节，排障用
#: extra   车特有的调试字段（比如加速度原始值），上层不许依赖它的内容
Telemetry = namedtuple(
    "Telemetry", "vx vy wz voltage enabled raw extra")


class CarDriverError(RuntimeError):
    """插件加载失败，或插件没有正确实现契约。"""


class FrameError(ValueError):
    """一帧数据结构不合法（长度/帧头/校验不过）。"""


class CarDriver(object):
    """所有车驱动必须实现的接口。

    只做"翻译"：把归一化的速度变成字节，把字节变回归一化的遥测。
    **不做任何决策**（什么时候走、走哪、走多快都不归它管）。
    """

    #: 与 config.motion.car_mode 一致；加载时会校验
    MODE = ""
    #: 上行帧的帧头字节，给通用解析器找帧边界用（假定单字节帧头）
    head = 0x7B
    #: 上行帧长，字节
    rx_len = 0
    #: 能力声明
    CAPS = Capabilities(False, False, 0.35, 0.5, 1.0)
    #: 底盘开机后丢弃串口指令的时长（秒）。固件有屏蔽期的车填 >0（本款 10 秒）
    boot_ignore_seconds = 0.0
    #: 硬件轮速限幅（m/s）；没有这个概念的车填 None
    max_wheel_speed = None

    def encode_velocity(self, vx, vy, wz):
        """目标速度 -> 一帧下行字节。vx/vy 单位 m/s，wz 单位 rad/s。"""
        raise NotImplementedError

    def encode_idle(self):
        """停车帧（全零）。看门狗超时后就反复发这一帧。"""
        raise NotImplementedError

    def decode_telemetry(self, frame):
        """一帧上行字节 -> Telemetry。

        结构不合法必须抛 ``FrameError``（解析器靠它判断要不要滑一个字节重找帧头）。
        """
        raise NotImplementedError

    def on_open(self):
        """串口打开后调用。需要解锁序列/使能握手 的车在这里做。"""
        return None

    def on_close(self):
        """串口关闭前调用。"""
        return None


class TelemetryParser(object):
    """把串口字节流切成 Telemetry。

    串口是裸字节流：程序可能晚于底盘上电（第一帧从中间开始），运行中也可能丢字节。
    所以必须能重同步 —— 认不出就丢一个字节重新找帧头，而不是清空整个缓冲区
    （那样一帧坏数据会连坐后面好几帧）。

    车相关的部分全部委托给 ``driver.decode_telemetry()``。
    """

    def __init__(self, driver):
        self._driver = driver
        self._length = int(getattr(driver, "rx_len", 0))
        self._head = bytes((int(getattr(driver, "head", 0x7B)),))
        self._buffer = bytearray()
        #: 累计丢掉的字节数；持续增长说明波特率或接线有问题
        self.dropped = 0
        #: 累计解析成功的帧数
        self.frames = 0

    def reset(self):
        self._buffer = bytearray()

    def feed(self, chunk):
        """喂一段字节，返回本次能解析出的所有 Telemetry。"""
        if not chunk or self._length <= 0:
            return []

        self._buffer.extend(chunk)
        out = []

        while True:
            start = self._buffer.find(self._head)

            if start < 0:
                self.dropped += len(self._buffer)
                del self._buffer[:]
                break

            if start > 0:
                self.dropped += start
                del self._buffer[:start]

            if len(self._buffer) < self._length:
                break

            frame = bytes(self._buffer[:self._length])
            try:
                telemetry = self._driver.decode_telemetry(frame)
            except FrameError:
                self.dropped += 1
                del self._buffer[:1]
                continue

            del self._buffer[:self._length]
            self.frames += 1
            out.append(telemetry)

        return out


class ChassisLink(object):
    """车 + 解析器 + 最近一帧遥测。

    ``SerialDriver`` 收到字节就调 ``feed(chunk)``，别的什么都不用懂。
    上层通过 ``telemetry`` / ``telemetry_age`` 读状态。
    """

    def __init__(self, driver, clock=None):
        self.driver = driver
        self._parser = TelemetryParser(driver)
        self._clock = clock or time.monotonic
        self.telemetry = None
        self.last_rx = 0.0
        self.sample = None

    def feed(self, chunk):
        """串口线程调用；可以随时调，非阻塞。"""
        for telemetry in self._parser.feed(chunk):
            self.telemetry = telemetry
            self.last_rx = self._clock()
            self.sample = (telemetry, self.last_rx)

    @property
    def telemetry_age(self):
        """距上一帧遥测过了多久（秒）；从没收到过返回 None。"""
        if self.last_rx <= 0.0:
            return None
        return self._clock() - self.last_rx

    def stats(self):
        return {
            "rx": self._parser.frames,
            "dropped": self._parser.dropped,
            "age": self.telemetry_age,
        }


def load_car_driver(mode, config=None, log=None):
    """按名字加载 ``asset/<mode>.py``，返回车驱动实例。

    模块必须提供 ``MODE`` 与 ``create(config, log)``。
    """
    if not isinstance(mode, str) or not _PLUGIN_NAME.match(mode):
        raise CarDriverError(
            "非法的 car_mode：%r（必须以小写字母开头，只含小写字母/数字/下划线）" % (mode,))

    name = PLUGIN_PACKAGE + "." + mode
    try:
        module = importlib.import_module(name)
    except ImportError as exc:
        raise CarDriverError("找不到车驱动 %s：%s" % (name, exc))

    factory = getattr(module, "create", None)
    if not callable(factory):
        raise CarDriverError("%s 没有实现 create(config, log)" % name)

    driver = factory(config or {}, log or logger)

    if getattr(driver, "MODE", None) != mode:
        raise CarDriverError("%s 的 MODE 是 %r，与 car_mode=%r 不一致"
                             % (name, getattr(driver, "MODE", None), mode))

    rx_len = getattr(driver, "rx_len", 0)
    if not isinstance(rx_len, int) or rx_len <= 0:
        raise CarDriverError("%s 没有声明 rx_len" % name)

    return driver
