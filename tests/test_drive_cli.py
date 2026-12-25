# -*- coding: utf-8 -*-
"""tools/drive_cli.py 的端到端单测：用假串口跑完整流程，不碰硬件。

验证的是"胶水"：参数合并、里程计推进、结束后一定发停车帧。
帧格式在 tests/test_wheeltec_r550.py，串口行为在 tests/test_serial_driver.py。
"""
import io
import struct
import time
import unittest
from contextlib import redirect_stdout

from asset import wheeltec_r550 as car
from tools import drive_cli

#: 假底盘把指令速度放大这么多倍回报，这样 2 米的测试不用等 10 秒
FAKE_GAIN = 20.0


def telemetry_frame(vx, vy=0.0, wz=0.0, voltage=12.3):
    """按固件的上行格式造一帧遥测（测试脚手架）。"""
    body = bytes((car.HEAD, 0))
    body += struct.pack(">hhh", _mm(vx), _mm(vy), _mm(wz))
    body += struct.pack(">hhh", 0, 0, 0)        # 加速度
    body += struct.pack(">hhh", 0, 0, 0)        # 陀螺
    body += struct.pack(">h", int(round(voltage * 1000)))
    return body + bytes((car.checksum(body), car.TAIL))


def _mm(value):
    return max(-32768, min(32767, int(round(value * 1000))))


def decode_tx(frame):
    """下行帧 -> (vx, vy, wz)，单位 m/s、rad/s。"""
    vx, vy, wz = struct.unpack(">hhh", frame[3:9])
    return vx / 1000.0, vy / 1000.0, wz / 1000.0


class FakeSerialDriver(object):
    """替代 SerialDriver：收到帧就回一帧遥测，模拟"底盘跟着动"。"""

    instances = []

    def __init__(self, port, baud, watchdog=0.3, idle_frame=b"", on_chunk=None,
                 log=None, **kwargs):
        self.port = port
        self.baud = baud
        self.idle_frame = bytes(idle_frame or b"")
        self.on_chunk = on_chunk
        self.frames = []
        self.fatal = None
        self.stopped = False
        FakeSerialDriver.instances.append(self)

    # --- SerialDriver 的接口 ---
    def start(self):
        return self

    def stop(self):
        self.stopped = True

    def set_frame(self, frame):
        frame = bytes(frame)
        self.frames.append(frame)
        if self.on_chunk is not None and len(frame) >= 9:
            vx, vy, wz = decode_tx(frame)
            self.on_chunk(telemetry_frame(vx * FAKE_GAIN, vy * FAKE_GAIN,
                                          wz * FAKE_GAIN))

    def set_idle(self):
        self.frames.append(self.idle_frame)

    def stats(self):
        return {"tx": len(self.frames)}

    # --- 测试辅助 ---
    def commanded(self):
        """只返回"真的在下发速度"的帧（去掉停车帧）。"""
        zero = car.encode_zero()
        return [decode_tx(f) for f in self.frames if f != zero]


def run_cli(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = drive_cli.main(argv)
    return code, buf.getvalue()


class DriveCliCase(unittest.TestCase):
    def setUp(self):
        FakeSerialDriver.instances = []
        self._real = drive_cli.SerialDriver
        drive_cli.SerialDriver = FakeSerialDriver

    def tearDown(self):
        drive_cli.SerialDriver = self._real

    def last_driver(self):
        self.assertTrue(FakeSerialDriver.instances, "没有构造驱动")
        return FakeSerialDriver.instances[-1]

    def assert_ends_parked(self, driver):
        self.assertTrue(driver.stopped)
        self.assertEqual(driver.frames[-1], car.encode_zero(), "收尾必须是停车帧")


class TestCells(DriveCliCase):
    def test_drives_cells_and_stops(self):
        code, output = run_cli(["--port", "/dev/fake", "--cells", "2",
                                "--speed", "0.2", "--skip-wait"])
        driver = self.last_driver()

        self.assertEqual(code, 0, output)
        self.assert_ends_parked(driver)
        # config: steer_trim=0.2 → wz_trim = 0.2 * vx = 0.04
        self.assertIn((0.2, 0.0, 0.04), driver.commanded(), "必须真的下发过速度")
        self.assertIn("直行完成", output)

    def test_cell_size_override(self):
        code, output = run_cli(["--port", "/dev/fake", "--cells", "2",
                                "--speed", "0.2", "--skip-wait",
                                "--cell-size", "0.5"])
        self.assertEqual(code, 0, output)
        self.assertIn("1 格 = 0.50 m", output)


class TestStraight(DriveCliCase):
    def test_straight_then_park(self):
        code, output = run_cli(["--port", "/dev/fake", "--straight", "1.0",
                                "--speed", "0.2", "--skip-wait"])
        self.assertEqual(code, 0, output)
        self.assert_ends_parked(self.last_driver())

    def test_negative_distance_drives_backwards(self):
        code, output = run_cli(["--port", "/dev/fake", "--straight", "-1.0",
                                "--speed", "0.2", "--skip-wait"])
        self.assertEqual(code, 0, output)
        # 倒车：trim 随 vx 反号。
        self.assertIn((-0.2, 0.0, -0.04), self.last_driver().commanded())


class TestArc(DriveCliCase):
    def test_arc_sets_yaw_rate_and_parks(self):
        code, output = run_cli(["--port", "/dev/fake", "--arc", "0.5", "90",
                                "--speed", "0.2", "--skip-wait"])
        self.assertEqual(code, 0, output)
        driver = self.last_driver()
        self.assert_ends_parked(driver)
        # 半径 0.5 m、速度 0.2 m/s -> 0.4 rad/s，再加 steer_trim 0.2*0.2=0.04
        self.assertIn((0.2, 0.0, 0.44), driver.commanded())

    def test_steer_trim_can_be_overridden_to_zero(self):
        code, output = run_cli(["--port", "/dev/fake", "--cells", "2",
                                "--speed", "0.2", "--steer-trim", "0",
                                "--skip-wait"])
        self.assertEqual(code, 0, output)
        self.assertIn((0.2, 0.0, 0.0), self.last_driver().commanded())

    def test_arc_below_min_radius_warns(self):
        code, output = run_cli(["--port", "/dev/fake", "--arc", "0.2", "45",
                                "--speed", "0.1", "--skip-wait"])
        self.assertEqual(code, 0, output)
        self.assertIn("最小转弯半径", output)


class TestMonitor(DriveCliCase):
    def test_monitor_does_not_drive(self):
        code, output = run_cli(["--port", "/dev/fake", "--monitor",
                                "--monitor-sec", "0.2", "--skip-wait"])
        self.assertEqual(code, 0, output)
        driver = self.last_driver()
        self.assertEqual(driver.commanded(), [], "只读模式不许下发速度")


class TestRaw(DriveCliCase):
    def test_raw_holds_velocity(self):
        code, output = run_cli(["--port", "/dev/fake", "--raw", "0.15", "0.3",
                                "--sec", "0.2", "--skip-wait"])
        self.assertEqual(code, 0, output)
        driver = self.last_driver()
        self.assertIn((0.15, 0.0, 0.3), driver.commanded())
        self.assert_ends_parked(driver)


class TestCarMode(DriveCliCase):
    def test_unknown_car_mode_exits_2(self):
        code, output = run_cli(["--port", "/dev/fake", "--car-mode", "no_such_car",
                                "--monitor", "--monitor-sec", "0.1", "--skip-wait"])
        self.assertEqual(code, 2)
        self.assertIn("车驱动加载失败", output)
        self.assertEqual(FakeSerialDriver.instances, [], "不该先开串口")


if __name__ == "__main__":
    unittest.main()
