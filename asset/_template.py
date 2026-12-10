# -*- coding: utf-8 -*-
"""车驱动插件模板 —— **复制成 `asset/<car_mode>.py` 再改**。

不要直接 import 这个文件：它以 `_` 开头，`load_car_driver()` 的模块名白名单
（`^[a-z][a-z0-9_]*$`）会拒绝它，所以永远不会被误加载。

契约全文见 `Nanodocs/Nano/car-plugin-v1.md`；一个能跑的完整样例是
`asset/wheeltec_r550.py` + `tests/test_wheeltec_r550.py`。

复制步骤::

    cp asset/_template.py asset/mycar.py
    # 改 MODE / 协议常量 / 三个方法
    # 写 tests/test_mycar.py（golden 帧 + 坏帧重同步）
    # config.json 里把 motion.car_mode 改成 "mycar"
"""
from driver import car_base
from driver.car_base import Capabilities, FrameError, Telemetry

#: 与 config.motion.car_mode 一致（= 文件名去掉 .py）
MODE = "your_car_mode"

# ---------------- 协议常量（按你的车填） ----------------

#: 上行帧头字节（解析器靠它找帧边界，只支持单字节头）
HEAD = 0x00
#: 下行帧长，只用于文档和日志
TX_LEN = 0
#: 上行帧长 ★必填，解析器按它切帧
RX_LEN = 0
#: 速度定点倍数：协议里 1 m/s 等于多少整数单位（mm/s 就是 1000）
SCALE = 1000.0


def encode_frame(vx, vy=0.0, wz=0.0):
    """TODO 把 (vx, vy, wz) 打包成一帧下行字节。

    vx / vy 单位 m/s，wz 单位 rad/s（逆时针为正）。
    ★ 超范围要**饱和**，不要抛异常：抛异常会让调用方丢掉整帧，
      车继续按上一条指令跑，比饱和危险得多。
    """
    raise NotImplementedError("encode_frame 还没实现")


def decode_frame(frame):
    """TODO 把一帧上行字节解析成归一化的 Telemetry。

    ★ 单位必须换成 SI（m/s、rad/s、V）——上层不认识编码器计数。
    ★ 结构不合法要抛 FrameError（解析器靠它滑窗重同步）。
    ★ 长度/帧头/校验都要查，任何一项不符就 raise。
    """
    raise FrameError("decode_frame 还没实现")


class TemplateCar(car_base.CarDriver):
    """本车驱动。只做"翻译"，不做任何决策。"""

    MODE = MODE
    head = HEAD
    rx_len = RX_LEN
    TX_LEN = TX_LEN

    #: ★ 如实填写！填错不会报错，但会让 teleop / 路径跟踪行为诡异
    CAPS = Capabilities(
        holonomic=False,             # 能不能横移：麦轮/全向 = True，差速/阿克曼 = False
        can_rotate_in_place=False,   # 能不能原地转：差速/麦轮 = True，阿克曼 = False
        min_turn_radius=0.0,         # 不能原地转时必填，单位 m
        max_speed=0.3,               # 建议线速度上限 m/s
        max_yaw_rate=1.0,            # 建议角速度上限 rad/s
    )

    #: 底盘开机后丢弃串口指令的时长（秒），没有这个行为就保持 0
    boot_ignore_seconds = 0.0
    #: 硬件轮速限幅（m/s），没有这个概念就 None
    max_wheel_speed = None

    def __init__(self, config=None, log=None):
        self.config = config or {}
        self.log = log

    def encode_velocity(self, vx, vy, wz):
        return encode_frame(vx, vy, wz)

    def encode_idle(self):
        """停车帧。看门狗超时会反复发它，所以必须是"真的停"。"""
        return encode_frame(0.0, 0.0, 0.0)

    def decode_telemetry(self, frame):
        return decode_frame(frame)

    def on_open(self):
        """需要解锁序列 / 使能握手的车在这里做；没有就 return None。"""

    def on_close(self):
        """关串口前清理；没有就 return None。"""


def create(config=None, log=None):
    """`load_car_driver()` 的工厂入口，名字必须是 create。"""
    return TemplateCar(config, log)
