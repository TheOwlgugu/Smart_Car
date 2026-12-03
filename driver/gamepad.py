# -*- coding: utf-8 -*-
"""Linux 手柄（``/dev/input/js*``）读取。零依赖，不需要 pygame。

只用内核的 joystick 接口：每个事件 8 字节::

    struct js_event {
        __u32 time;      // 毫秒
        __s16 value;     // 轴：-32767..32767；按键：0/1
        __u8  type;      // 1=按键 2=轴（0x80 表示开机时的初始快照）
        __u8  number;    // 轴号/键号
    };

映射按 **Xbox 兼容手柄（xpad 驱动）**：

    轴   0=左摇杆X  1=左摇杆Y  2=LT  3=右摇杆X  4=右摇杆Y  5=RT  6=十字X  7=十字Y
    键   0=A 1=B 2=X 3=Y 4=LB 5=RB 6=Back 7=Start 8=Guide 9=LS 10=RS

注意摇杆 Y 轴**向上是负值**，所以前进要取反。
"""
import logging
import struct
import threading
import time
from collections import namedtuple

logger = logging.getLogger("nano.gamepad")

JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80

#: 一个事件的字节数
EVENT_SIZE = 8

_EVENT = struct.Struct("IhBB")

#: js 接口的轴取值上限
AXIS_MAX = 32767.0

#: Xbox 兼容手柄的**默认**编号。第三方手柄经常不一样（实测有一款：
#: 右摇杆 X = 2、RB = 11 号键、扳机在 15 号轴上），所以这些只是默认值，
#: 真实映射由 config 的 teleop.axes / --axes 覆盖。
AXIS_LX, AXIS_LY, AXIS_LT, AXIS_RX, AXIS_RY, AXIS_RT = 0, 1, 2, 3, 4, 5
BUTTON_A, BUTTON_B, BUTTON_X, BUTTON_Y = 0, 1, 2, 3
BUTTON_LB, BUTTON_RB = 4, 5

#: 默认轴映射：(LX, LY, RX, RY)。Xbox 标准是 0,1,3,4
DEFAULT_AXES = (AXIS_LX, AXIS_LY, AXIS_RX, AXIS_RY)

#: 默认死人开关：右肩键
DEFAULT_DEADMAN = BUTTON_RB

#: 摇杆归一化后的快照
Sticks = namedtuple("Sticks", "lx ly rx ry lt rt")


class GamepadUnavailable(RuntimeError):
    """手柄打不开（设备不存在、没权限、不是 js 设备）。"""


class GamepadState(object):
    """轴与按键的当前状态。线程里写，外面读快照。"""

    #: 轴/按键表的大小。给足余量：第三方手柄的编号可能到 15 以上，
    #: 表太小会把事件**静默丢弃**（按了等于没按），这是最难查的坑。
    AXES = 24
    BUTTONS = 24

    def __init__(self):
        self._axes = [0] * self.AXES
        self._buttons = [0] * self.BUTTONS

    def apply(self, event):
        kind, number, value = event
        if kind == JS_EVENT_AXIS:
            if 0 <= number < self.AXES:
                self._axes[number] = value
        elif kind == JS_EVENT_BUTTON:
            if 0 <= number < self.BUTTONS:
                self._buttons[number] = 1 if value else 0

    def axis(self, number):
        if 0 <= number < self.AXES:
            return self._axes[number]
        return 0

    def pressed(self, number):
        if 0 <= number < self.BUTTONS:
            return self._buttons[number] != 0
        return False

    def sticks(self, axes=DEFAULT_AXES):
        """归一化到 -1.0 … 1.0。

        ``axes`` 是 ``(LX, LY, RX, RY)`` 的轴号。第三方手柄经常不是 0,1,3,4，
        传进来的映射由 config / 命令行决定（见 tools/teleop.py --axes）。
        """
        lx, ly, rx, ry = axes
        return Sticks(
            lx=self.axis(lx) / AXIS_MAX,
            ly=self.axis(ly) / AXIS_MAX,
            rx=self.axis(rx) / AXIS_MAX,
            ry=self.axis(ry) / AXIS_MAX,
            lt=self.axis(AXIS_LT) / AXIS_MAX,
            rt=self.axis(AXIS_RT) / AXIS_MAX,
        )


def parse_events(chunk):
    """把一段字节切成 (type, number, value) 列表。半截事件留在调用方处理。"""
    events = []
    offset = 0
    while offset + EVENT_SIZE <= len(chunk):
        _time, value, kind, number = _EVENT.unpack_from(chunk, offset)
        events.append((kind & ~JS_EVENT_INIT, number, value))
        offset += EVENT_SIZE
    return events, chunk[offset:]


class Gamepad(object):
    """后台线程读事件，对外暴露不可变快照。"""

    def __init__(self, device="/dev/input/js0", log=None, opener=None,
                 axes=DEFAULT_AXES):
        self.device = device
        self._log = log or logger
        self._opener = opener
        self._axes = tuple(axes) if axes else DEFAULT_AXES

        self._state = GamepadState()
        self._lock = threading.Lock()
        self._handle = None
        self._thread = None
        self._running = False
        self._fatal = None
        self._last_event = 0.0
        self._events = 0

    # ---------------- 生命周期 ----------------

    def start(self):
        if self._running:
            return self
        self._handle = self._open()
        self._running = True
        self._fatal = None
        self._last_event = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="gamepad")
        self._thread.daemon = True
        self._thread.start()
        self._log.info("手柄已连接 %s", self.device)
        return self

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
            self._handle = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False

    # ---------------- 只读 ----------------

    @property
    def fatal(self):
        return self._fatal

    @property
    def alive(self):
        return self._running and self._fatal is None

    @property
    def events(self):
        return self._events

    def sticks(self):
        """当前摇杆快照。"""
        with self._lock:
            return self._state.sticks(self._axes)

    def pressed(self, button):
        with self._lock:
            return self._state.pressed(button)

    # ---------------- 线程 ----------------

    def _run(self):
        buffer = b""
        try:
            while self._running:
                chunk = self._handle.read(64)
                if not chunk:
                    # 阻塞读返回空 = EOF：手柄被拔了。
                    # 必须当致命错误处理，否则状态会永远停在最后一帧，
                    # 死人开关看起来还"按着"，车会一直跑。
                    raise IOError("手柄返回 EOF（被拔掉了？）")
                buffer += chunk
                events, buffer = parse_events(buffer)
                if events:
                    with self._lock:
                        for event in events:
                            self._state.apply(event)
                    self._last_event = time.monotonic()
                    self._events += len(events)
        except Exception as exc:
            if self._running:
                self._fatal = str(exc)
                self._log.error("手柄线程异常退出：%s", exc)

    # ---------------- 设备 ----------------

    def _open(self):
        if self._opener is not None:
            return self._opener(self.device)
        try:
            handle = open(self.device, "rb", buffering=0)
        except (IOError, OSError) as exc:
            raise GamepadUnavailable(
                "打不开手柄 %s：%s\n"
                "  检查：手柄插好没（ls /dev/input/js*）、是不是被别的程序占用、"
                "有没有权限（dialout 或 input 组）" % (self.device, exc))
        return handle


def sticks_to_twist(sticks, max_speed, max_yaw_rate, deadzone=0.15):
    """摇杆 -> (vx, wz)。纯函数，便于单测。

    vx 用左摇杆 Y（向上是负值，所以取反）；wz 用右摇杆 X（向右是正值 = 顺时针，
    所以也取反，得到"逆时针为正"）。
    """
    ly = _apply_deadzone(-sticks.ly, deadzone)
    rx = _apply_deadzone(-sticks.rx, deadzone)
    return ly * max_speed, rx * max_yaw_rate


def _apply_deadzone(value, deadzone):
    """死区内的值归零；死区外重新映射到 0..1，避免起手一顿一顿的。"""
    deadzone = max(0.0, min(abs(float(deadzone or 0.0)), 0.95))
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = (magnitude - deadzone) / (1.0 - deadzone)
    return scaled if value > 0 else -scaled
