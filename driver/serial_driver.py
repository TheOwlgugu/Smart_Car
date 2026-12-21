# -*- coding: utf-8 -*-
"""串口字节管道：打开设备、按固定频率发"当前帧"、把收到的字节转给回调。

**这一层不认识任何协议。** 它只知道"要发一串字节"和"收到了一串字节"：

- 发什么帧由车驱动插件（``asset/*.py``）决定，这里只负责按 20 Hz 重复发同一帧；
- 收到什么由调用方解析（见 ``driver/car_base.py`` 的 ``ChassisLink``）；
- 唯一的"自主行为"是**看门狗**：超过 ``watchdog`` 秒没有新帧，就改发 ``idle_frame``。

为什么必须要有看门狗：STM32 固件**没有指令超时**（Nanodocs/Nano/car-motion.md §6），
上位机断线或卡死时，底盘会保持最后一帧的速度一直跑。软件侧唯一能做的就是
持续发帧、并在没人喂帧时主动发停车帧。

线程模型：独立线程（不是 asyncio 的 run_in_executor）。理由见
Nanodocs/Nano/car-motion.md §6 —— 20 Hz 发送对调度抖动敏感，看门狗也不能依赖事件循环
还活着。

已知边界：进程被 SIGKILL、或者 USB-TTL 被拔掉时，本层无法把停车帧送到车上，
车会保持最后速度。**物理兜底只有 EN 拨码开关**，详见 Nanodocs/Nano/car-motion.md §10。
"""
import logging
import threading
import time

#: 串口参数；具体车以插件/配置为准，这里只给默认值
DEFAULT_BAUDRATE = 115200

#: 下发频率。底盘一般 10 ms 控制一次，20 Hz 足够
DEFAULT_RATE_HZ = 20.0

#: 看门狗：超过这么久没有新帧就发停车帧
DEFAULT_WATCHDOG = 0.30

#: 关串口前补发几帧停车帧（20 Hz 下约 250 ms，足够底盘收到至少一帧）
IDLE_FRAMES_ON_CLOSE = 5

#: 一次读多少字节
READ_SIZE = 64

#: 读超时，也是主循环的调度粒度：下发抖动上限就是它
READ_TIMEOUT = 0.01

logger = logging.getLogger("nano.serial")


class SerialUnavailable(RuntimeError):
    """串口打不开（没装 pyserial、设备不存在、被占用、权限不足）。"""


class SerialDriver(object):
    """一个实例持有一个端口。start 创建收发线程，stop 等待线程退出并关闭端口。

    控制循环通过 set_frame / set_idle 更新下一帧，串口线程按自身时钟发送。
    watchdog 按最后一次更新的时间判断控制是否失联。fatal 记录线程异常，
    由运行层轮询；此时请求停车不等于底盘一定收到停车帧。
    """

    def __init__(self, port, baudrate=DEFAULT_BAUDRATE, rate_hz=DEFAULT_RATE_HZ,
                 watchdog=DEFAULT_WATCHDOG, idle_frame=b"", on_chunk=None,
                 log=None, serial_factory=None):
        self.port = port
        self.baudrate = int(baudrate)
        self.watchdog = float(watchdog)
        self.idle_frame = bytes(idle_frame or b"")
        self._period = 1.0 / float(rate_hz)
        self._log = log or logger
        self._factory = serial_factory
        self._on_chunk = on_chunk

        self._serial = None
        self._thread = None
        self._lock = threading.Lock()

        # 当前要发的帧：还没人喂过时就是停车帧，所以一上来是静止状态
        self._frame = self.idle_frame
        self._updated_at = 0.0
        self._commanded = False
        self._watchdog_fired = False

        self._closing = False
        self._started = False
        self._fatal = None      # 非 None 表示线程因 I/O 错误退出
        self._tx_frames = 0

    # ---------------- 生命周期 ----------------

    def start(self):
        """打开串口并起线程。失败抛 SerialUnavailable。"""
        if self._started:
            return self

        self._serial = self._open()
        self._closing = False
        self._fatal = None
        self._started = True
        self._thread = threading.Thread(target=self._run, name="serial-driver")
        self._thread.daemon = True
        self._thread.start()
        self._log.info("串口已连接 %s @%d，下发 %.0f Hz，看门狗 %.0f ms",
                       self.port, self.baudrate, 1.0 / self._period,
                       self.watchdog * 1000)
        if not self.idle_frame:
            self._log.warning("没有停车帧：看门狗触发时只能停发，不能主动停车")
        return self

    def stop(self):
        """停线程、补发几帧停车帧、关串口。可重复调用。"""
        if not self._started:
            return
        self._started = False
        self._closing = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._close()
        self._log.info("串口已关闭（累计下发 %d 帧）", self._tx_frames)

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False

    # ---------------- 帧 ----------------

    def set_frame(self, frame):
        """设置当前要重复发送的帧，非阻塞，可随意频率调用。"""
        if self._fatal is not None:
            return
        with self._lock:
            self._frame = bytes(frame)
            self._updated_at = time.monotonic()
            self._commanded = True

    def set_idle(self):
        """立刻要求停车（持续发停车帧，直到下一次 set_frame）。"""
        self.set_frame(self.idle_frame)

    # ---------------- 只读状态 ----------------

    @property
    def fatal(self):
        """非 None 表示串口已经不可用，调用方应当退出并提示手动停车。"""
        return self._fatal

    @property
    def running(self):
        return self._started and self._fatal is None

    @property
    def tx_frames(self):
        return self._tx_frames

    def stats(self):
        return {"tx": self._tx_frames}

    # ---------------- 线程内部 ----------------

    def _run(self):
        next_tx = time.monotonic()
        try:
            while not self._closing:
                now = time.monotonic()

                if now >= next_tx:
                    self._transmit(now)
                    next_tx += self._period
                    if next_tx < now:           # 落后太多（休眠/卡顿）就重新对齐
                        next_tx = now + self._period

                self._receive()

                idle = next_tx - time.monotonic()
                if idle > 0.001:
                    time.sleep(min(idle, READ_TIMEOUT))
        except Exception as exc:                # 串口异常/拔线：不许静默死掉
            self._fatal = str(exc)
            self._log.error("串口线程异常退出：%s", exc)
            self._log.error("车可能还在按最后速度行驶，请立刻拨 EN 开关停车")
        finally:
            if self._closing:
                self._flush_idle()

    def _transmit(self, now):
        with self._lock:
            frame = self._frame
            updated_at = self._updated_at
            commanded = self._commanded

        if not commanded or now - updated_at > self.watchdog:
            frame = self.idle_frame
            # 从没收到过帧时不告警：开机后本来就该是静止的
            if commanded and not self._watchdog_fired:
                self._watchdog_fired = True
                self._log.warning("看门狗触发（%.0f ms 没有新指令），发停车帧",
                                  self.watchdog * 1000)
        elif self._watchdog_fired:
            self._watchdog_fired = False
            self._log.info("收到新指令，退出看门狗")

        if not frame:
            return
        self._write(frame)

    def _receive(self):
        try:
            chunk = self._serial.read(READ_SIZE)
        except Exception as exc:
            raise RuntimeError("读串口失败：%s" % (exc,))

        if chunk and self._on_chunk is not None:
            try:
                self._on_chunk(chunk)
            except Exception as exc:            # 解析出错不许把 I/O 线程带走
                self._log.error("解析上行数据出错：%s", exc)

    def _write(self, frame):
        try:
            self._serial.write(frame)
        except Exception as exc:
            raise RuntimeError("写串口失败：%s" % (exc,))
        self._tx_frames += 1

    def _flush_idle(self):
        """关串口前补发几帧停车帧。写不进去也不许抛，否则 stop() 会半路中断。"""
        if not self.idle_frame:
            return
        for _ in range(IDLE_FRAMES_ON_CLOSE):
            try:
                self._serial.write(self.idle_frame)
                self._tx_frames += 1
            except Exception:
                return
            time.sleep(self._period)

    # ---------------- 串口 ----------------

    def _open(self):
        if self._factory is not None:       # 测试注入
            return self._factory(self.port, self.baudrate)

        try:
            import serial
        except ImportError:
            raise SerialUnavailable(
                "没有 pyserial：pip3 install pyserial（Nano 上通常在 yolo_env 里）")

        try:
            handle = serial.Serial(port=self.port, baudrate=self.baudrate,
                                   timeout=READ_TIMEOUT, write_timeout=0.2)
        except Exception as exc:
            raise SerialUnavailable("打不开 %s：%s" % (self.port, exc))

        if hasattr(handle, "reset_input_buffer"):
            try:
                handle.reset_input_buffer()
            except Exception:
                pass
        return handle

    def _close(self):
        if self._serial is None:
            return
        try:
            self._serial.close()
        except Exception:
            pass
        self._serial = None
