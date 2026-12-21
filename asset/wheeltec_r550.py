# -*- coding: utf-8 -*-
"""WHEELTEC R550_C30D（STM32F4 + 霍尔编码器，**阿克曼后驱**）。

帧格式从固件源码核出（HARDWARE/usartx.c 的 USART3_IRQHandler 与 data_transition），
协议与坐标定义见 Nanodocs/Nano/car-motion.md §3。

下行（11 字节）::

    0x7B | mode | 0x00 | VxH VxL | VyH VyL | VzH VzL | XOR(b0..b8) | 0x7D
    Vx / Vy  线速度，int16 大端，mm/s（= m/s × 1000）
    Vz       角速度，int16 大端，mrad/s（= rad/s × 1000）
    mode     0x00 = 正常运动控制（同时清掉底盘上 APP/手柄/CAN 的标志）

    阿克曼**不要**在这里换算转角：固件在 Vz_to_Akm_Angle() 里自己把
    (Vx, Vz) 换成前轮转角，我们始终发角速度。

上行（24 字节，底盘固定 20 Hz 主动上报）::

    0x7B | Flag_Stop | Vx | Vy | Vz | Ax Ay Az | Gx Gy Gz | 电压 mV | XOR | 0x7D
"""
import struct

from driver import car_base
from driver.car_base import Capabilities, FrameError, Telemetry

#: 与 config.motion.car_mode 一致
MODE = "wheeltec_r550"

# ---------------- 协议常量 ----------------

HEAD = 0x7B
TAIL = 0x7D
TX_LEN = 11
RX_LEN = 24

#: 正常运动控制。收到该帧会清掉底盘上的 APP / 手柄 / 航模 / CAN 标志，夺回控制权
MODE_MOVE = 0x00
#: 自动回充：上位机导航段
MODE_RECHARGE_NAV = 0x01
#: 自动回充：红外段
MODE_RECHARGE_IR = 0x02
#: 设定红外对接速度（不影响当前运动）
MODE_RED_DOCK = 0x03
#: 下发 IP 帧
MODE_IP = 0xFF

#: 协议里速度的定点倍数
SCALE = 1000.0

# ---------------- 固件里的车型约束 ----------------

#: 开机后固件丢弃串口数据的时长（CONTROL_DELAY=1000，在 100 Hz 任务里递增）
BOOT_IGNORE_SECONDS = 10.0

#: 阿克曼最小转弯半径，m。命令更小的半径时固件会夹到这个值（车不照做）
MIN_TURN_RADIUS = 0.35

#: 轮速限幅，m/s（Drive_Motor 的 amplitude）
MAX_WHEEL_SPEED = 3.5

#: 阿克曼：不能横移，不能原地转向（Vx=0 时固件把转角强制归零）
CAPS = Capabilities(
    holonomic=False,
    can_rotate_in_place=False,
    min_turn_radius=MIN_TURN_RADIUS,
    max_speed=0.5,
    max_yaw_rate=1.0,
)

_RAW_MAX = 32767
_RAW_MIN = -32768


# ---------------- 编码（纯函数，便于单测） ----------------

def checksum(data):
    """逐字节异或。"""
    value = 0
    for byte in data:
        value ^= byte
    return value & 0xFF


def encode_frame(vx, vy=0.0, wz=0.0, mode=MODE_MOVE):
    """打包一帧 11 字节下行控制帧。vx/vy 单位 m/s，wz 单位 rad/s。

    超出 int16 可表示范围的值会被**饱和**而不是报错：底盘那边本来就有限幅，
    这里报错只会让调用方在异常速度时丢掉整帧、车继续按旧速度跑，更危险。
    """
    body = bytes((HEAD, mode & 0xFF, 0x00))
    body += _pack_s16(vx) + _pack_s16(vy) + _pack_s16(wz)
    return body + bytes((checksum(body), TAIL))


def encode_zero(mode=MODE_MOVE):
    """停车帧。"""
    return encode_frame(0.0, 0.0, 0.0, mode)


def _pack_s16(value):
    """浮点 -> int16 大端两字节，带饱和。"""
    try:
        raw = int(round(float(value) * SCALE))
    except (TypeError, ValueError):
        raw = 0
    if raw > _RAW_MAX:
        raw = _RAW_MAX
    elif raw < _RAW_MIN:
        raw = _RAW_MIN
    return struct.pack(">h", raw)


# ---------------- 解码（纯函数） ----------------

def decode_frame(frame):
    """解析一帧完整的 24 字节遥测，返回归一化的 Telemetry。

    长度 / 帧头 / 帧尾 / 校验任一对不上都抛 FrameError。
    字节流的分帧交给 car_base.TelemetryParser。
    """
    if not isinstance(frame, (bytes, bytearray)):
        raise FrameError("telemetry: frame is not bytes")
    if len(frame) != RX_LEN:
        raise FrameError("telemetry: length %d != %d" % (len(frame), RX_LEN))
    if frame[0] != HEAD:
        raise FrameError("telemetry: bad head 0x%02X" % frame[0])
    if frame[23] != TAIL:
        raise FrameError("telemetry: bad tail 0x%02X" % frame[23])
    if checksum(frame[:22]) != frame[22]:
        raise FrameError("telemetry: bad checksum")

    vx, vy, vz = struct.unpack(">hhh", frame[2:8])
    ax, ay, az = struct.unpack(">hhh", frame[8:14])
    gx, gy, gz = struct.unpack(">hhh", frame[14:20])
    millivolt = struct.unpack(">h", frame[20:22])[0]

    return Telemetry(
        vx=vx / SCALE,
        vy=vy / SCALE,
        wz=vz / SCALE,
        voltage=millivolt / SCALE,
        enabled=(frame[1] == 0),
        raw=bytes(frame),
        extra={
            "flag_stop": frame[1],
            "accel": (ax, ay, az),      # 固件未换算单位，只看趋势
            "gyro": (gx, gy, gz),
        },
    )


# ---------------- 插件 ----------------

class WheeltecR550(car_base.CarDriver):
    """本款车的驱动。决策一律不在这里做。"""

    MODE = MODE
    head = HEAD
    rx_len = RX_LEN
    CAPS = CAPS
    boot_ignore_seconds = BOOT_IGNORE_SECONDS
    max_wheel_speed = MAX_WHEEL_SPEED

    def __init__(self, config=None, log=None):
        self.config = config or {}
        self.log = log

    def encode_velocity(self, vx, vy, wz):
        return encode_frame(vx, vy, wz)

    def encode_idle(self):
        return encode_zero()

    def decode_telemetry(self, frame):
        return decode_frame(frame)

    def on_open(self):
        """这款车不需要额外的解锁序列：发一帧 mode=0 就足以夺回控制权。"""
        return None

    def on_close(self):
        return None


def create(config=None, log=None):
    """``driver.car_base.load_car_driver`` 的工厂入口。"""
    return WheeltecR550(config, log)
