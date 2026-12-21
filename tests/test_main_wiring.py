# -*- coding: utf-8 -*-
"""user/main.py（S3a）的接线单测：假网络 + 假串口，不碰硬件、不依赖 websockets。

分两层：
    1. 命令胶水（`make_on_frame` / `may_drive`）—— 直接调，不用事件循环
    2. 整条装配（`main()`）—— 假 client / 假 serial，验退出码和"真的下发过速度"

帧格式本身在 tests/test_wheeltec_r550.py，串口线程行为在 tests/test_serial_driver.py。
"""
import asyncio
import logging
import struct
import unittest

from app.session import Session
from asset import wheeltec_r550 as car
from driver.serial_driver import SerialUnavailable
from debug.bench_drive import BenchDrive
from runtime.drive_output import DriveOutput, may_drive
from runtime.commands import make_on_frame
from user import main as app

MAP_FRAME = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
META_FRAME = ('{"cmd":"meta","Version":"1.0","Points":['
              '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1}]}')
ZERO = car.encode_zero()

CONFIG = {
    "current_target": "test",
    "car_id": "car01",
    "servers": {"test": {"ip": "127.0.0.1", "port": "9"}},
    "motion": {
        "car_mode": "wheeltec_r550",
        "port": "/dev/fake",
        "baudrate": 115200,
        "cell_size": 1.0,
        "max_speed": 0.5,
        "max_yaw_rate": 1.0,
        "watchdog": 0.3,
    },
}


def decode_tx(frame):
    """下行帧 → (vx, vy, wz)，m/s、rad/s。"""
    vx, vy, wz = struct.unpack(">hhh", frame[3:9])
    return vx / 1000.0, vy / 1000.0, wz / 1000.0


class _SilentLog(object):
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def critical(self, *args, **kwargs):
        pass


class FakeSerial(object):
    """替代 SerialDriver：只记录下发的字节。"""

    instances = []
    #: 下发这么多帧之后置 fatal，用来模拟"串口半路挂了"
    fatal_after = None

    def __init__(self, port, baud, watchdog=0.3, idle_frame=b"", on_chunk=None,
                 log=None, **kwargs):
        self.port = port
        self.baud = baud
        self.watchdog = watchdog
        self.idle_frame = bytes(idle_frame or b"")
        self.on_chunk = on_chunk
        self.frames = []
        self.started = False
        self.stopped = False
        self.fatal = None
        type(self).instances.append(self)

    # --- SerialDriver 的接口 ---
    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def set_frame(self, frame):
        self.frames.append(bytes(frame))
        if FakeSerial.fatal_after is not None and len(self.frames) >= FakeSerial.fatal_after:
            self.fatal = "模拟串口异常"

    def set_idle(self):
        self.set_frame(self.idle_frame)

    @property
    def tx_frames(self):
        return len(self.frames)

    def stats(self):
        return {"tx": len(self.frames)}

    # --- 测试辅助 ---
    def commanded(self):
        """去掉停车帧之后剩下的"真的在走"的帧。"""
        return [decode_tx(f) for f in self.frames if f != self.idle_frame]


class FakeSerialUnavailable(FakeSerial):
    instances = []

    def start(self):
        raise SerialUnavailable("设备不存在（测试）")


class FakeClient(object):
    """替代 NetworkClient：按 script 顺序"收到"帧，中间可以用 ("sleep", 秒) 让出循环。"""

    instances = []
    run_seconds = 0.12
    #: 下一次 main() 要播放的脚本
    script_queue = []

    def __init__(self, uri, on_connect=None, on_frame=None, on_disconnect=None,
                 **kwargs):
        self.uri = uri
        self.on_connect = on_connect
        self.on_frame = on_frame
        self.on_disconnect = on_disconnect
        self.sent = []
        self.connects = 0
        self.stopped = False
        self.script = list(FakeClient.script_queue)
        FakeClient.instances.append(self)

    async def run(self):
        self.connects += 1
        self._emit(self.on_connect)
        for item in self.script:
            if isinstance(item, tuple):
                await asyncio.sleep(item[1])
            else:
                self._emit_text(item)
        if self.on_disconnect is not None:
            self.on_disconnect()

    async def send(self, frame):
        self.sent.append(frame)
        return True

    def stop(self):
        self.stopped = True

    def _emit(self, callback):
        if callback is None:
            return
        for frame in callback() or []:
            self.sent.append(frame)

    def _emit_text(self, text):
        if self.on_frame is None:
            return
        for frame in self.on_frame(text) or []:
            self.sent.append(frame)


class FakeStorage(object):
    """不落盘：会话层的落盘钩子只记个流水。"""

    def __init__(self):
        self.calls = []

    def ensure(self):
        return True

    def cleanup(self):
        return 0

    def describe(self):
        return "fake"

    def on_map(self, grid, raw_frame):
        self.calls.append("map")

    def on_meta(self, grid, version, points):
        self.calls.append("meta")

    def on_tmap(self, grid):
        self.calls.append("tmap")


def run_main(argv=None, script=None, serial_cls=FakeSerial, fatal_after=None):
    """跑一次 main()：重置假对象、注入脚本、返回 (退出码, client, serial)。"""
    FakeSerial.instances = []
    FakeSerial.fatal_after = fatal_after
    FakeSerialUnavailable.instances = []
    FakeClient.instances = []
    FakeClient.script_queue = list(script or [])
    code = app.main(["--uri", "ws://127.0.0.1:9"] + list(argv or []),
                    config=CONFIG, client_factory=FakeClient,
                    serial_factory=serial_cls, storage=FakeStorage())
    client = FakeClient.instances[-1] if FakeClient.instances else None
    serial = (serial_cls.instances[-1] if serial_cls.instances else None)
    return code, client, serial


def ready_script():
    """Send → Start，然后让事件循环转几拍。"""
    return [MAP_FRAME, META_FRAME, "Start", ("sleep", FakeClient.run_seconds)]


def setUpModule():
    """这些用例会经过真 Session 的 logger，把日志全关掉，别污染测试输出。"""
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


class TestCommandGlue(unittest.TestCase):
    """命令 → 底盘许可状态；不跑事件循环。"""

    def setUp(self):
        self.serial = FakeSerial("/dev/fake", 115200,
                                 idle_frame=car.encode_zero())
        self.bench = BenchDrive(0.15, max_speed=0.5)
        self.drive = DriveOutput(car.create(), self.serial, self.bench,
                                     log=_SilentLog())
        self.session = Session("car01")
        self.on_frame = make_on_frame(self.session, self.drive, _SilentLog())
        self.on_frame(MAP_FRAME)
        self.on_frame(META_FRAME)

    def feed(self, command):
        return self.on_frame(command)

    def test_start_arms_speed_source(self):
        self.feed("Start")
        self.assertTrue(self.bench.armed)
        self.assertTrue(may_drive(self.session))

    def test_tick_after_start_writes_velocity(self):
        self.feed("Start")
        self.drive.tick(0.0, may_drive(self.session))
        self.assertEqual(decode_tx(self.serial.frames[-1]), (0.15, 0.0, 0.0))

    def test_pause_sends_zero_before_session(self):
        self.feed("Start")
        self.drive.tick(0.0, True)
        self.feed("P")
        self.assertEqual(self.serial.frames[-1], ZERO, "P 必须立刻发 0")
        self.assertFalse(self.bench.armed)
        self.drive.tick(1.0, may_drive(self.session))
        self.assertEqual(self.serial.frames[-1], ZERO, "暂停后不许再出速度")

    def test_resume_drives_again(self):
        self.feed("Start")
        self.feed("P")
        self.feed("R")
        self.assertTrue(self.bench.armed)
        self.drive.tick(2.0, may_drive(self.session))
        self.assertEqual(decode_tx(self.serial.frames[-1]), (0.15, 0.0, 0.0))

    def test_end_sends_zero_then_disarms(self):
        self.feed("Start")
        self.drive.tick(0.0, True)
        self.feed("End")
        self.assertEqual(self.serial.frames[-1], ZERO, "End 必须立刻发 0")
        self.assertFalse(self.bench.armed)
        self.assertFalse(may_drive(self.session))
        self.drive.tick(1.0, may_drive(self.session))
        self.assertEqual(self.serial.frames[-1], ZERO)

    def test_start_without_map_is_degraded(self):
        session = Session("car01")
        drive = DriveOutput(car.create(), self.serial, self.bench,
                                log=_SilentLog())
        on_frame = make_on_frame(session, drive, _SilentLog())
        on_frame("Start")
        self.assertTrue(self.bench.armed, "Start 仍然要 arm")
        self.assertFalse(may_drive(session), "没有 map/meta 时不许动")
        drive.tick(0.0, may_drive(session))
        self.assertEqual(self.serial.frames[-1], ZERO)

    def test_junk_frame_does_not_touch_drive(self):
        self.feed("Start")
        self.drive.tick(0.0, True)
        before = len(self.serial.frames)
        self.on_frame("不是命令")
        self.on_frame("{坏 JSON")
        self.assertEqual(len(self.serial.frames), before, "坏帧不该下发任何东西")

    def test_bench_disabled_never_moves(self):
        bench = BenchDrive(0.0)
        drive = DriveOutput(car.create(), self.serial, bench,
                                log=_SilentLog())
        session = Session("car01")
        on_frame = make_on_frame(session, drive, _SilentLog())
        on_frame(MAP_FRAME)
        on_frame(META_FRAME)
        on_frame("Start")
        drive.tick(0.0, may_drive(session))
        self.assertEqual(self.serial.commanded(), [], "没开 --bench-speed 就不该有速度")


class OrderSpy(object):
    """记下 Session 被调用那一刻串口里已经有多少帧。"""

    def __init__(self):
        self.frames_at_call = []

    def on_text(self, text, now):
        self.frames_at_call.append(len(self._serial.frames))
        return []

    def bind(self, serial):
        self._serial = serial


class TestEndOrder(unittest.TestCase):
    """C3：`End` 必须先发 0，再进 Session 清路径。"""

    def test_idle_frame_is_written_before_session_sees_end(self):
        serial = FakeSerial("/dev/fake", 115200, idle_frame=car.encode_zero())
        bench = BenchDrive(0.15)
        drive = DriveOutput(car.create(), serial, bench, log=_SilentLog())
        spy = OrderSpy()
        spy.bind(serial)
        on_frame = make_on_frame(spy, drive, _SilentLog())

        on_frame("End")

        self.assertEqual(serial.frames, [ZERO], "进 Session 之前就该有停车帧")
        self.assertEqual(spy.frames_at_call, [1], "Session 看到 End 时串口已有 1 帧")


class TestWiring(unittest.TestCase):
    """整条 main()：装配、退出码、断线停车。"""

    def test_hello_is_first_frame(self):
        code, client, serial = run_main([], script=[("sleep", 0.01)])
        self.assertEqual(code, 0)
        self.assertEqual(client.sent[0], '{"cmd":"hello","carId":"car01"}')
        self.assertTrue(serial.started)
        self.assertTrue(serial.stopped, "退出时必须关串口")

    def test_bench_speed_reaches_serial(self):
        code, client, serial = run_main(["--bench-speed", "0.2"], script=ready_script())
        self.assertEqual(code, 0)
        self.assertIn((0.2, 0.0, 0.0), serial.commanded(), "Start 之后必须真的下发速度")

    def test_without_bench_speed_serial_only_gets_idle(self):
        code, client, serial = run_main([], script=ready_script())
        self.assertEqual(code, 0)
        self.assertEqual(serial.commanded(), [])

    def test_disconnect_parks(self):
        code, client, serial = run_main(["--bench-speed", "0.2"], script=ready_script())
        self.assertEqual(code, 0)
        self.assertTrue(serial.commanded(), "断线前应该动过")
        self.assertEqual(serial.frames[-1], ZERO, "断线必须发 0 收尾")

    def test_bench_speed_clamped_to_config(self):
        code, client, serial = run_main(["--bench-speed", "5"], script=ready_script())
        self.assertEqual(code, 0)
        speeds = [v for v, _, _ in serial.commanded()]
        self.assertTrue(speeds)
        self.assertLessEqual(max(speeds), 0.5 + 1e-9, "不许超过 motion.max_speed")

    def test_serial_fatal_exits_3(self):
        code, client, serial = run_main(["--bench-speed", "0.2"],
                                        script=ready_script(), fatal_after=2)
        self.assertEqual(code, 3)
        self.assertTrue(client.stopped, "串口挂了必须停网络循环")
        self.assertTrue(serial.stopped)

    def test_serial_unavailable_with_bench_exits_2(self):
        code, client, serial = run_main(["--bench-speed", "0.2"],
                                        script=ready_script(),
                                        serial_cls=FakeSerialUnavailable)
        self.assertEqual(code, 2)
        self.assertIsNone(client, "串口不可用时不该起网络")

    def test_serial_unavailable_without_bench_runs_network(self):
        code, client, serial = run_main([], script=ready_script(),
                                        serial_cls=FakeSerialUnavailable)
        self.assertEqual(code, 0, "只跑网络不该失败")
        self.assertEqual(client.sent[0], '{"cmd":"hello","carId":"car01"}')


if __name__ == "__main__":
    unittest.main()
