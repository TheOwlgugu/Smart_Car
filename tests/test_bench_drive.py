# -*- coding: utf-8 -*-
"""user/bench_drive.py 的单测：只有"该不该动、动多快"，没有 I/O。

这些用例是 S3a 的安全底线：不 arm 不许动、暂停必须立刻回 0、
速度一定被上限夹住。S3b 换 app/motion.Motion 时，这个文件里的断言应当整体作废重写。
"""
import unittest

from user.bench_drive import ZERO, BenchDrive


class TestDefaults(unittest.TestCase):
    def test_speed_zero_is_disabled(self):
        drive = BenchDrive()
        drive.arm(0.0)
        self.assertFalse(drive.enabled)
        self.assertEqual(drive.tick(0.0), ZERO)

    def test_speed_zero_ignores_arm(self):
        drive = BenchDrive(0.0)
        drive.arm(1.0)
        drive.resume(2.0)
        self.assertEqual(drive.tick(3.0), ZERO)


class TestArmed(unittest.TestCase):
    def test_arm_starts_moving(self):
        drive = BenchDrive(0.15)
        drive.arm(0.0)
        self.assertEqual(drive.tick(0.1), (0.15, 0.0, 0.0))

    def test_not_armed_stays_still(self):
        drive = BenchDrive(0.15)
        self.assertEqual(drive.tick(0.0), ZERO)

    def test_pause_then_resume(self):
        drive = BenchDrive(0.15)
        drive.arm(0.0)
        drive.pause(1.0)
        self.assertEqual(drive.tick(1.1), ZERO)
        self.assertFalse(drive.armed)
        drive.resume(2.0)
        self.assertEqual(drive.tick(2.1), (0.15, 0.0, 0.0))

    def test_stop_is_not_resumed_by_tick(self):
        drive = BenchDrive(0.15)
        drive.arm(0.0)
        drive.stop(1.0)
        for now in (1.1, 5.0, 60.0):
            self.assertEqual(drive.tick(now), ZERO)

    def test_commands_are_idempotent(self):
        drive = BenchDrive(0.15)
        drive.arm(0.0)
        drive.arm(0.0)
        self.assertEqual(drive.tick(0.1), (0.15, 0.0, 0.0))
        drive.pause(1.0)
        drive.pause(1.0)
        self.assertEqual(drive.tick(1.1), ZERO)


class TestLimits(unittest.TestCase):
    def test_clamped_to_max_speed(self):
        drive = BenchDrive(2.0, max_speed=0.5)
        self.assertTrue(drive.clamped)
        self.assertAlmostEqual(drive.speed, 0.5)
        drive.arm(0.0)
        self.assertEqual(drive.tick(0.0), (0.5, 0.0, 0.0))

    def test_negative_speed_drives_backwards(self):
        drive = BenchDrive(-0.2)
        drive.arm(0.0)
        self.assertEqual(drive.tick(0.0), (-0.2, 0.0, 0.0))

    def test_negative_clamped_on_both_sides(self):
        drive = BenchDrive(-2.0, max_speed=0.3)
        self.assertAlmostEqual(drive.speed, -0.3)

    def test_no_limit_keeps_value(self):
        drive = BenchDrive(1.2, max_speed=None)
        self.assertFalse(drive.clamped)
        self.assertAlmostEqual(drive.speed, 1.2)

    def test_never_emits_vy_or_wz(self):
        drive = BenchDrive(0.15, max_speed=0.5)
        drive.arm(0.0)
        vx, vy, wz = drive.tick(0.0)
        self.assertEqual((vy, wz), (0.0, 0.0))
        self.assertGreater(vx, 0.0)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_mentions_speed_and_arm(self):
        drive = BenchDrive(0.15)
        text = drive.snapshot()
        self.assertIn("0.15", text)
        self.assertIn("armed=False", text)
        drive.arm(0.0)
        self.assertIn("armed=True", drive.snapshot())


if __name__ == "__main__":
    unittest.main()
