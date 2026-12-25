# -*- coding: utf-8 -*-
"""S2 app/motion.py 的单测：假遥测积分 + 纯追踪闭环 + P/R。

所有「车」都在测试的纯运动学里：把 tick 返回的 vx/wz 当作遥测原样喂回去。
没有硬件、没有时钟，时间只是手工递增的 now。
"""
import math
import unittest
from collections import namedtuple

from app.motion import Motion, ZERO, Velocity

Telemetry = namedtuple("Telemetry", "vx vy wz")


def drive(points, dt=0.05, limit=5000, pause_at=None, pause_for=0.0,
          max_speed=0.5, max_yaw_rate=1.0, cell_size=1.0,
          steer_trim=0.0, initial_pose=None, bias=0.0):
    """理想执行器：命令 vx/wz 下一帧就变成遥测；返回 (motion, trace)。"""
    n = sum(abs(b[0] - a[0]) + abs(b[1] - a[1])
            for a, b in zip(points, points[1:]))
    # 展开后逐格统计（传进来可以是压缩拐点，上面这种算法对直线/折线都成立）
    motion = Motion(points, cell_size=cell_size, max_speed=max_speed,
                    max_yaw_rate=max_yaw_rate, steer_trim=steer_trim)
    if initial_pose is not None:
        motion._pose = type(motion.pose)(*initial_pose)
    t = 0.0
    motion.observe(Telemetry(0.0, 0.0, 0.0), t)
    motion.arm(t)
    trace = []
    paused_once = False
    resume_at = None
    for _ in range(limit):
        if (pause_at is not None and not paused_once and t >= pause_at):
            motion.pause(t)
            resume_at = t + pause_for
            paused_once = True
        if paused_once and resume_at is not None and t >= resume_at:
            motion.resume(t)
            resume_at = None
        v = motion.tick(t)
        trace.append((t, motion.pose, v, motion._s))
        t += dt
        # bias = 底盘实际多出来的恒定偏航率（模拟机械右偏）。
        motion.observe(Telemetry(v.vx, v.vy, v.wz + bias), t)
        if motion.done:
            break
    return motion, trace


def goal_error(motion, goal_cell):
    gx, gy = motion._points[-1]
    return math.hypot(gx - motion.pose.x, gy - motion.pose.y)


class OdometryTests(unittest.TestCase):
    def test_initial_pose_is_start_cell_center_and_first_direction(self):
        m = Motion([(0, 0), (1, 0), (1, 1)])
        self.assertEqual((m.pose.x, m.pose.y), (0.5, 0.5))
        self.assertAlmostEqual(m.pose.yaw, 0.0)
        m2 = Motion([(0, 0), (0, 1)])
        self.assertAlmostEqual(m2.pose.yaw, math.pi / 2.0)
        self.assertEqual(m2.pose.x, 0.5)

    def test_cell_size_scales_world(self):
        m = Motion([(0, 0), (1, 0)], cell_size=2.0)
        self.assertEqual((m.pose.x, m.pose.y), (1.0, 1.0))
        self.assertAlmostEqual(m._total, 2.0)

    def test_compressed_points_are_expanded_to_cells(self):
        m = Motion([(0, 0), (2, 0)])
        self.assertEqual(len(m._cells), 3)
        self.assertEqual(m._total, 2.0)

    def test_observe_integrates_vx_wz(self):
        m = Motion([(0, 0), (1, 0), (2, 0)])
        m.observe(Telemetry(0.0, 0.0, 0.0), 0.0)   # 时间基线
        m.observe(Telemetry(1.0, 0.0, 0.5), 0.1)
        self.assertAlmostEqual(m.pose.x, 0.5 + 0.1)
        self.assertAlmostEqual(m.pose.y, 0.5)
        self.assertAlmostEqual(m.pose.yaw, 0.05)
        # 第二帧用新的 yaw
        m.observe(Telemetry(1.0, 0.0, 0.0), 0.2)
        self.assertAlmostEqual(m.pose.x, 0.5 + 0.1 + 0.1 * math.cos(0.05), places=9)
        self.assertAlmostEqual(m.pose.y, 0.5 + 0.1 * math.sin(0.05), places=9)

    def test_duplicate_or_older_ts_ignored(self):
        m = Motion([(0, 0), (1, 0)])
        m.observe(Telemetry(0.0, 0.0, 0.0), 0.0)
        m.observe(Telemetry(1.0, 0.0, 0.0), 0.1)
        pose = m.pose
        m.observe(Telemetry(9.0, 0.0, 9.0), 0.1)
        m.observe(Telemetry(9.0, 0.0, 9.0), 0.05)
        self.assertEqual(m.pose, pose)

    def test_telemetry_gap_marks_timeout_and_stops(self):
        m = Motion([(0, 0), (2, 0)])
        m.observe(Telemetry(0.0, 0.0, 0.0), 0.0)
        m.arm(0.0)
        self.assertNotEqual(m.tick(0.0), ZERO)
        m.observe(Telemetry(0.2, 0.0, 0.0), 1.5)  # 间隔 1.5s > 1s
        self.assertTrue(m.timed_out)
        self.assertEqual(m.tick(1.5), ZERO)
        # 新的一帧恢复（先重置时间基线）
        m.observe(Telemetry(0.2, 0.0, 0.0), 1.55)
        self.assertFalse(m.timed_out)
        self.assertNotEqual(m.tick(1.55), ZERO)

    def test_tick_waits_for_telemetry_before_moving(self):
        m = Motion([(0, 0), (2, 0)])
        m.arm(0.0)
        self.assertEqual(m.tick(0.0), ZERO)
        m.observe(Telemetry(0, 0, 0), 0.0)
        self.assertNotEqual(m.tick(0.0), ZERO)


class TrackingTests(unittest.TestCase):
    def test_three_cell_straight_path_is_completed(self):
        m, _ = drive([(0, 0), (1, 0), (2, 0)])
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (2, 0)), 0.2)
        self.assertEqual(m.tick(100.0), ZERO)

    def test_three_cell_l_polyline_is_completed(self):
        m, _ = drive([(0, 0), (1, 0), (1, 1)])
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 1)), 0.2)

    def test_longer_polyline_and_uturn(self):
        m, _ = drive([(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)])
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (2, 2)), 0.2)
        m, _ = drive([(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (0, 1)), 0.2)

    def test_single_cell_path_finishes_immediately(self):
        m = Motion([(3, 3)])
        m.arm(0.0)
        m.observe(Telemetry(0, 0, 0), 0.0)
        self.assertEqual(m.tick(0.0), ZERO)
        self.assertTrue(m.done)

    def test_speed_and_yaw_rate_stay_within_limits(self):
        m, trace = drive([(0, 0), (1, 0), (1, 1)], max_speed=0.37,
                         max_yaw_rate=0.6)
        self.assertTrue(m.done)
        for _, _, v, _ in trace:
            self.assertLessEqual(abs(v.vx), 0.37 + 1e-9)
            self.assertLessEqual(abs(v.wz), 0.6 + 1e-9)
            self.assertEqual(v.vy, 0.0)

    def test_corner_slows_below_max_speed(self):
        m, trace = drive([(0, 0), (1, 0), (1, 1)])
        self.assertTrue(m.done)
        self.assertTrue(any(0.0 < v.vx < 0.5 for _, _, v, _ in trace),
                        "弯道中应出现低于 max_speed 的速度")

    def test_steer_trim_adds_proportional_left_yaw(self):
        m = Motion([(0, 0), (1, 0)], steer_trim=0.2)
        m.observe(Telemetry(0, 0, 0), 0.0)
        m.arm(0.0)
        v = m.tick(0.0)
        self.assertAlmostEqual(v.wz, 0.2 * v.vx, places=9)
        self.assertGreater(v.wz, 0.0)

    def test_steer_trim_defaults_to_zero(self):
        m = Motion([(0, 0), (1, 0)])
        m.observe(Telemetry(0, 0, 0), 0.0)
        m.arm(0.0)
        self.assertEqual(m.tick(0.0).wz, 0.0)


class CellSizeThreeTests(unittest.TestCase):
    """格=3 m：Ld/到点阈值都按格缩放；有扰动时靠反馈走小 S 纠回来。"""

    def test_one_cell_hop_at_three_metres(self):
        m, _ = drive([(0, 0), (1, 0)], cell_size=3.0)
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 0)), 0.2 * 3.0)
        self.assertAlmostEqual(m._lookahead, 2.4)
        self.assertAlmostEqual(m._arrive, 0.45)

    def test_feedback_corrects_lateral_offset(self):
        # 起点格中心 (1.5,1.5) 向 y 左偏 0.5 m
        m, _ = drive([(0, 0), (1, 0)], cell_size=3.0,
                     initial_pose=(1.5, 2.0, 0.0))
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 0)), 0.6)

    def test_feedback_corrects_initial_yaw_error(self):
        m, _ = drive([(0, 0), (1, 0)], cell_size=3.0,
                     initial_pose=(1.5, 1.5, math.radians(10.0)))
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 0)), 0.6)

    def test_feedback_corrects_constant_right_yaw_bias(self):
        # 不加 trim，模拟机械右偏 -0.025 rad/s；纯追踪应靠反馈纠回到 0.2 格内。
        m, _ = drive([(0, 0), (1, 0)], cell_size=3.0, bias=-0.025)
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 0)), 0.6)

    def test_velocity_is_tuple_compatible(self):
        m = Motion([(0, 0), (1, 0)])
        m.observe(Telemetry(0, 0, 0), 0.0)
        m.arm(0.0)
        v = m.tick(0.0)
        self.assertIsInstance(v, Velocity)
        vx, vy, wz = v
        self.assertEqual(vx, v.vx)
        self.assertEqual(vy, 0.0)

    def test_disarmed_tick_is_zero(self):
        m = Motion([(0, 0), (1, 0)])
        m.observe(Telemetry(0, 0, 0), 0.0)
        self.assertEqual(m.tick(0.0), ZERO)
        m.arm(0.0)
        self.assertNotEqual(m.tick(0.0), ZERO)
        m.pause(0.0)
        self.assertEqual(m.tick(0.0), ZERO)
        m.stop(0.0)
        self.assertEqual(m.tick(0.0), ZERO)


class PauseResumeTests(unittest.TestCase):
    def test_pause_stops_without_losing_pose_or_progress(self):
        m, trace = drive([(0, 0), (1, 0), (1, 1)], pause_at=2.0, pause_for=0.4)
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 1)), 0.2)
        # 暂停拍 tick 必须为 0；暂停前后位姿一致（没有动）。
        paused = [(t, pose) for t, pose, v, _ in trace if v == ZERO and 2.0 <= t < 2.4]
        self.assertTrue(paused)
        before = paused[0][1]
        for _, pose in paused:
            self.assertEqual(pose, before)

    def test_resume_reanchors_from_current_pose(self):
        m = Motion([(0, 0), (1, 0), (1, 1)])
        t = 0.0
        m.observe(Telemetry(0, 0, 0), t)
        m.arm(t)
        # 正常走到路径中段
        for _ in range(80):
            v = m.tick(t)
            t += 0.05
            m.observe(Telemetry(v.vx, 0, v.wz), t)
        self.assertGreater(m._s, 0.2)
        m.pause(t)
        s_before = m._s
        self.assertEqual(m.tick(t), ZERO)
        # 暂停期间车被挪了一点（并非旧进度）：向前 0.06 m
        pose_before = m.pose
        m.observe(Telemetry(0.6, 0, 0), t + 0.1)
        self.assertNotEqual(m.pose, pose_before)
        m.resume(t + 0.1)
        self.assertGreater(m._s, s_before, "R 应把进度重新锚到当前位姿，而非沿用旧进度")
        # 继续跑完
        for _ in range(5000):
            v = m.tick(t + 0.1)
            t += 0.05
            m.observe(Telemetry(v.vx, 0, v.wz), t + 0.1)
            if m.done:
                break
        self.assertTrue(m.done)
        self.assertLessEqual(goal_error(m, (1, 1)), 0.2)

    def test_resume_after_backward_displacement_reanchors_back(self):
        m = Motion([(0, 0), (2, 0)])   # 直线，s 好算
        t = 0.0
        m.observe(Telemetry(0, 0, 0), t)
        m.arm(t)
        for _ in range(40):
            v = m.tick(t)
            t += 0.05
            m.observe(Telemetry(v.vx, 0, v.wz), t)
        m.tick(t)                 # 用当前位姿刷新进度（否则 _s 滞后一帧）
        old_s = m._s
        self.assertGreater(old_s, 0.3)
        m.pause(t)
        # 暂停时被往后推 0.1 m（负速度 0.2 for .5 s）
        m.observe(Telemetry(-0.2, 0, 0), t + 0.5)
        m.resume(t + 0.5)
        self.assertLess(m._s, old_s - 0.05)
        self.assertAlmostEqual(m._s, old_s - 0.1, places=2)


if __name__ == "__main__":
    unittest.main()
