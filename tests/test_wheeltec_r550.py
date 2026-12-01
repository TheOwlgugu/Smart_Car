# -*- coding: utf-8 -*-
"""asset/wheeltec_r550.py 的单测：真实字节、边界值、重同步。"""
import unittest

from asset import wheeltec_r550 as car
from driver import car_base

#: 0.3 m/s 前进 —— 与固件 USART3_IRQHandler 的解包逻辑逐字节核对过
TX_FORWARD_0_3 = bytes.fromhex("7b0000012c00000000567d")
#: 停车
TX_ZERO = bytes.fromhex("7b00000000000000007b7d")
#: 0.2 m/s + 0.4 rad/s（阿克曼：半径 0.5 m 的圆弧）
TX_ARC = bytes.fromhex("7b000000c800000190227d")

#: vx=0.3 vy=-0.2 wz=0.5，加速度 (1,2,3)、陀螺 (4,5,6)、电压 12.3 V
RX_GOLDEN = bytes.fromhex(
    "7b00 012c ff38 01f4 0001 0002 0003 0004 0005 0006 300c 5f7d".replace(" ", ""))


def new_parser():
    return car_base.TelemetryParser(car.create())


class TestEncode(unittest.TestCase):
    def test_forward_matches_golden(self):
        self.assertEqual(car.encode_frame(0.3, 0.0, 0.0), TX_FORWARD_0_3)

    def test_zero_matches_golden(self):
        self.assertEqual(car.encode_frame(0.0, 0.0, 0.0), TX_ZERO)
        self.assertEqual(car.encode_zero(), TX_ZERO)

    def test_arc_matches_golden(self):
        self.assertEqual(car.encode_frame(0.2, 0.0, 0.4), TX_ARC)

    def test_length_and_frame_delimiters(self):
        frame = car.encode_frame(-0.15, 0.0, -0.6)
        self.assertEqual(len(frame), car.TX_LEN)
        self.assertEqual(frame[0], car.HEAD)
        self.assertEqual(frame[-1], car.TAIL)

    def test_checksum_covers_first_nine_bytes(self):
        frame = car.encode_frame(0.1, -0.2, 0.3)
        self.assertEqual(car.checksum(frame[:9]), frame[9])

    def test_mode_byte_is_second(self):
        frame = car.encode_frame(0.0, 0.0, 0.0, mode=car.MODE_RECHARGE_NAV)
        self.assertEqual(frame[1], 1)
        self.assertEqual(frame[9], car.checksum(frame[:9]))
        self.assertEqual(frame[10], car.TAIL)

    def test_reserved_byte_is_zero(self):
        self.assertEqual(car.encode_frame(0.0, 0.0, 0.0)[2], 0x00)

    def test_negative_values_are_twos_complement(self):
        frame = car.encode_frame(-0.5, 0.0, 0.0)
        self.assertEqual(frame[3:5], b"\xfe\x0c")       # -500 = 0xFE0C

    def test_saturates_instead_of_raising(self):
        frame = car.encode_frame(40.0, -40.0, 0.0)
        self.assertEqual(frame[3:5], b"\x7f\xff")       # +32767
        self.assertEqual(frame[5:7], b"\x80\x00")       # -32768
        self.assertEqual(frame[10], car.TAIL)

    def test_nonsense_value_degrades_to_zero(self):
        frame = car.encode_frame(None, "x", 0.0)
        self.assertEqual(frame[3:5], b"\x00\x00")
        self.assertEqual(frame[5:7], b"\x00\x00")


class TestDecode(unittest.TestCase):
    def test_golden_telemetry(self):
        telemetry = car.decode_frame(RX_GOLDEN)
        self.assertTrue(telemetry.enabled)
        self.assertAlmostEqual(telemetry.vx, 0.3)
        self.assertAlmostEqual(telemetry.vy, -0.2)
        self.assertAlmostEqual(telemetry.wz, 0.5)
        self.assertAlmostEqual(telemetry.voltage, 12.3)
        self.assertEqual(telemetry.extra["accel"], (1, 2, 3))
        self.assertEqual(telemetry.extra["gyro"], (4, 5, 6))
        self.assertEqual(telemetry.raw, RX_GOLDEN)

    def test_flag_stop_becomes_enabled_false(self):
        frame = bytearray(RX_GOLDEN)
        frame[1] = 1
        frame[22] = car.checksum(frame[:22])
        telemetry = car.decode_frame(bytes(frame))
        self.assertFalse(telemetry.enabled)
        self.assertEqual(telemetry.extra["flag_stop"], 1)

    def test_rejects_short_frame(self):
        with self.assertRaises(car_base.FrameError):
            car.decode_frame(RX_GOLDEN[:10])

    def test_rejects_bad_head(self):
        frame = bytearray(RX_GOLDEN)
        frame[0] = 0x7C
        with self.assertRaises(car_base.FrameError):
            car.decode_frame(bytes(frame))

    def test_rejects_bad_tail(self):
        frame = bytearray(RX_GOLDEN)
        frame[23] = 0x00
        with self.assertRaises(car_base.FrameError):
            car.decode_frame(bytes(frame))

    def test_rejects_bad_checksum(self):
        frame = bytearray(RX_GOLDEN)
        frame[22] ^= 0xFF
        with self.assertRaises(car_base.FrameError):
            car.decode_frame(bytes(frame))

    def test_rejects_non_bytes(self):
        with self.assertRaises(car_base.FrameError):
            car.decode_frame("7b00000000000")


class TestParser(unittest.TestCase):
    def test_single_frame(self):
        parser = new_parser()
        out = parser.feed(RX_GOLDEN)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0].vx, 0.3)
        self.assertEqual(parser.frames, 1)
        self.assertEqual(parser.dropped, 0)

    def test_two_frames_in_one_chunk(self):
        parser = new_parser()
        self.assertEqual(len(parser.feed(RX_GOLDEN + RX_GOLDEN)), 2)

    def test_split_across_chunks(self):
        for cut in (1, 5, 23):
            parser = new_parser()
            self.assertEqual(parser.feed(RX_GOLDEN[:cut]), [])
            self.assertEqual(len(parser.feed(RX_GOLDEN[cut:])), 1, "cut=%d" % cut)

    def test_byte_by_byte(self):
        parser = new_parser()
        out = []
        for index in range(len(RX_GOLDEN)):
            out.extend(parser.feed(RX_GOLDEN[index:index + 1]))
        self.assertEqual(len(out), 1)

    def test_leading_garbage_is_dropped(self):
        parser = new_parser()
        self.assertEqual(len(parser.feed(b"\x01\x02\x03\x04" + RX_GOLDEN)), 1)
        self.assertEqual(parser.dropped, 4)

    def test_garbage_with_head_byte_still_recovers(self):
        parser = new_parser()
        self.assertEqual(len(parser.feed(b"\x7b\x11" + RX_GOLDEN)), 1)

    def test_corrupt_frame_then_good_frame_resyncs(self):
        bad = bytearray(RX_GOLDEN)
        bad[5] ^= 0xFF                      # 破坏数据位，校验必然不过
        parser = new_parser()
        out = parser.feed(bytes(bad) + RX_GOLDEN)
        self.assertEqual(len(out), 1, "坏帧之后必须能恢复")
        self.assertAlmostEqual(out[0].vx, 0.3)
        self.assertEqual(parser.dropped, car.RX_LEN)

    def test_idle_stream_without_head_is_discarded(self):
        parser = new_parser()
        self.assertEqual(parser.feed(b"\x00" * 100), [])
        self.assertEqual(parser.dropped, 100)
        self.assertEqual(parser.feed(RX_GOLDEN)[0].vx, 0.3)

    def test_reset_clears_partial_frame(self):
        parser = new_parser()
        parser.feed(RX_GOLDEN[:10])
        parser.reset()
        self.assertEqual(parser.feed(RX_GOLDEN[10:]), [])   # 剩下的半帧不该拼起来


class TestPlugin(unittest.TestCase):
    def test_capabilities_declare_ackermann(self):
        driver = car.create()
        self.assertFalse(driver.CAPS.holonomic)
        self.assertFalse(driver.CAPS.can_rotate_in_place)
        self.assertGreater(driver.CAPS.min_turn_radius, 0.0)

    def test_interface_methods(self):
        driver = car.create()
        self.assertEqual(driver.encode_idle(), TX_ZERO)
        self.assertEqual(driver.encode_velocity(0.3, 0.0, 0.0), TX_FORWARD_0_3)
        self.assertAlmostEqual(driver.decode_telemetry(RX_GOLDEN).vx, 0.3)
        self.assertEqual(driver.rx_len, car.RX_LEN)
        self.assertEqual(driver.head, car.HEAD)

    def test_boot_ignore_is_ten_seconds(self):
        self.assertAlmostEqual(car.create().boot_ignore_seconds, 10.0)


if __name__ == "__main__":
    unittest.main()
