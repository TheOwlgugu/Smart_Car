# -*- coding: utf-8 -*-
"""driver/car_base.py 的单测：通用解析器、链路封装、插件加载。"""
import sys
import types
import unittest

from driver import car_base


class FakeDriver(car_base.CarDriver):
    """最小实现：4 字节帧，0xAA 开头，末字节必须是 0xFF。"""

    MODE = "fake_car"
    head = 0xAA
    rx_len = 4
    CAPS = car_base.Capabilities(True, True, 0.0, 1.0, 2.0)

    def encode_velocity(self, vx, vy, wz):
        return bytes((0xAA, 0x00, 0x00, 0xFF))

    def encode_idle(self):
        return bytes((0xAA, 0x00, 0x00, 0xFF))

    def decode_telemetry(self, frame):
        if len(frame) != 4 or frame[0] != 0xAA or frame[3] != 0xFF:
            raise car_base.FrameError("bad frame")
        return car_base.Telemetry(vx=frame[1], vy=0.0, wz=frame[2] / 10.0,
                                  voltage=0.0, enabled=True, raw=frame, extra=None)


def frame(vx=1, wz=5):
    return bytes((0xAA, vx, wz, 0xFF))


class TestParser(unittest.TestCase):
    def test_parses_good_frame(self):
        parser = car_base.TelemetryParser(FakeDriver())
        out = parser.feed(frame(3, 7))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].vx, 3)
        self.assertAlmostEqual(out[0].wz, 0.7)

    def test_resyncs_after_bad_frame(self):
        parser = car_base.TelemetryParser(FakeDriver())
        out = parser.feed(bytes((0xAA, 1, 2, 0x00)) + frame(9, 1))
        self.assertEqual(len(out), 1, "坏帧之后必须能恢复")
        self.assertEqual(out[0].vx, 9)

    def test_drops_garbage_without_head(self):
        parser = car_base.TelemetryParser(FakeDriver())
        self.assertEqual(parser.feed(b"\x01\x02\x03"), [])
        self.assertEqual(parser.dropped, 3)

    def test_partial_frame_waits(self):
        parser = car_base.TelemetryParser(FakeDriver())
        self.assertEqual(parser.feed(frame()[:2]), [])
        self.assertEqual(len(parser.feed(frame()[2:])), 1)

    def test_empty_chunk(self):
        self.assertEqual(car_base.TelemetryParser(FakeDriver()).feed(b""), [])

    def test_driver_without_rx_len_is_inert(self):
        class Broken(car_base.CarDriver):
            pass

        self.assertEqual(car_base.TelemetryParser(Broken()).feed(b"\x00" * 8), [])


class TestChassisLink(unittest.TestCase):
    def test_keeps_latest_telemetry(self):
        clock = [100.0]
        link = car_base.ChassisLink(FakeDriver(), clock=lambda: clock[0])
        self.assertIsNone(link.telemetry)
        self.assertIsNone(link.telemetry_age)

        link.feed(frame(1, 1))
        self.assertEqual(link.telemetry.vx, 1)
        self.assertEqual(link.telemetry_age, 0.0)

        clock[0] = 100.5
        self.assertAlmostEqual(link.telemetry_age, 0.5)

        link.feed(frame(2, 2))
        self.assertEqual(link.telemetry.vx, 2)
        self.assertEqual(link.telemetry_age, 0.0)

    def test_stats(self):
        link = car_base.ChassisLink(FakeDriver())
        link.feed(frame() + b"\x00")
        stats = link.stats()
        self.assertEqual(stats["rx"], 1)
        self.assertGreaterEqual(stats["dropped"], 0)


class LoaderCase(unittest.TestCase):
    def setUp(self):
        self._installed = []

    def tearDown(self):
        for name in self._installed:
            sys.modules.pop(name, None)

    def install(self, name, module):
        sys.modules["asset." + name] = module
        self._installed.append("asset." + name)
        return module

    def make_module(self, mode="fake_car", factory=None):
        module = types.ModuleType("asset." + mode)
        module.MODE = mode
        module.create = factory or (lambda config, log: FakeDriver())
        return module


class TestLoader(LoaderCase):
    def test_loads_wheeltec_plugin(self):
        driver = car_base.load_car_driver("wheeltec_r550", {})
        self.assertEqual(driver.MODE, "wheeltec_r550")
        self.assertEqual(driver.rx_len, 24)

    def test_loads_injected_module(self):
        mode = "fake_car"
        self.install(mode, self.make_module(mode))
        self.assertEqual(car_base.load_car_driver(mode, {}).MODE, mode)

    def test_rejects_path_traversal(self):
        for bad in ("../etc/passwd", "a/b", "A", "", None, "a-b", "asset.x"):
            with self.assertRaises(car_base.CarDriverError, msg=repr(bad)):
                car_base.load_car_driver(bad, {})

    def test_missing_module(self):
        with self.assertRaises(car_base.CarDriverError):
            car_base.load_car_driver("no_such_car_xyz", {})

    def test_module_without_create(self):
        mode = "no_create"
        module = types.ModuleType("asset." + mode)
        module.MODE = mode
        self.install(mode, module)
        with self.assertRaises(car_base.CarDriverError):
            car_base.load_car_driver(mode, {})

    def test_mode_mismatch(self):
        mode = "mismatch"
        module = self.make_module("other_name")
        self.install(mode, module)
        with self.assertRaises(car_base.CarDriverError):
            car_base.load_car_driver(mode, {})

    def test_driver_without_rx_len(self):
        mode = "no_rx_len"

        class NoRx(object):
            MODE = mode

        module = types.ModuleType("asset." + mode)
        module.MODE = mode
        module.create = lambda config, log: NoRx()
        self.install(mode, module)
        with self.assertRaises(car_base.CarDriverError):
            car_base.load_car_driver(mode, {})


if __name__ == "__main__":
    unittest.main()
