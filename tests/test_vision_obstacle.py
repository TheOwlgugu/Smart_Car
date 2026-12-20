# -*- coding: utf-8 -*-
"""M3b 障碍门控纯逻辑：门限、位姿投影、同格去重、回合重置、限频/过期。"""
import math
import unittest

from vision.contract import Detection, Pose
from vision.obstacle import ObstaclePolicy

T0 = 100.0
POSE = Pose(0.5, 0.5, 0.0)


def det(x=1.0, y=0.0, conf=0.9, ts=T0):
    return Detection(x, y, conf, ts)


def make_policy(**kwargs):
    return ObstaclePolicy(cell_size=kwargs.pop("cell_size", 1.0), **kwargs)


class TestThresholds(unittest.TestCase):
    def setUp(self):
        self.policy = make_policy()
        self.policy.sync(1, "map-a")

    def test_happy_path_emits_cell(self):
        self.assertTrue(self.policy.ingest(det(), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 0)])
        self.assertEqual(self.policy.pending_count, 0)
        self.assertEqual(self.policy.stats["reported"], 1)

    def test_confidence_below_threshold_dropped(self):
        self.assertFalse(self.policy.ingest(det(conf=0.49), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [])
        self.assertEqual(self.policy.stats["low_conf"], 1)

    def test_confidence_equal_threshold_accepted(self):
        self.assertTrue(self.policy.ingest(det(conf=0.5), POSE, T0 + 0.1, 5, 5))

    def test_result_too_old_dropped(self):
        self.assertFalse(self.policy.ingest(det(ts=T0), POSE, T0 + 1.01, 5, 5))
        self.assertEqual(self.policy.stats["stale"], 1)

    def test_fresh_result_accepted(self):
        self.assertTrue(self.policy.ingest(det(ts=T0), POSE, T0 + 0.99, 5, 5))

    def test_slightly_future_timestamp_is_not_stale(self):
        # 父进程先取 now、子进程随后写 ts 时可能负龄；同一单调时钟上按新鲜处理。
        self.assertTrue(self.policy.ingest(det(ts=T0 + 0.01), POSE, T0, 5, 5))

    def test_too_far_dropped(self):
        policy = make_policy(max_distance_m=3.0)
        policy.sync(1, "m")
        self.assertFalse(policy.ingest(det(x=3.01, y=0.0), POSE, T0 + 0.1, 10, 10))
        self.assertEqual(policy.stats["far"], 1)

    def test_distance_at_limit_accepted(self):
        policy = make_policy(max_distance_m=3.0)
        policy.sync(1, "m")
        self.assertTrue(policy.ingest(det(x=3.0, y=0.0), POSE, T0 + 0.1, 10, 10))

    def test_non_forward_point_dropped(self):
        self.assertFalse(self.policy.ingest(det(x=0.05, y=0.0), POSE, T0 + 0.1, 5, 5))
        self.assertFalse(self.policy.ingest(det(x=-1.0, y=0.0), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.stats["far"], 2)

    def test_forward_just_above_min_accepted(self):
        self.assertTrue(self.policy.ingest(det(x=0.06, y=0.0), POSE, T0 + 0.1, 5, 5))

    def test_invalid_numeric_detection_dropped(self):
        bad_values = [
            (float("nan"), 0.0, 0.9, T0),
            (1.0, float("inf"), 0.9, T0),
            (1.0, 0.0, True, T0),
            (1.0, 0.0, "0.9", T0),
            (1.0, 0.0, 0.9, T0, 123),
        ]
        for item in bad_values:
            with self.subTest(item=item):
                self.assertFalse(self.policy.ingest(item, POSE, T0 + 0.1, 5, 5))
        self.assertGreater(self.policy.stats["invalid"], 0)

    def test_bad_now_is_invalid(self):
        self.assertFalse(self.policy.ingest(det(), POSE, float("nan"), 5, 5))

    def test_missing_or_bad_pose_dropped(self):
        for pose in (None, (float("nan"), 0.0, 0.0), (0.0, 0.0), "bad"):
            with self.subTest(pose=pose):
                self.assertFalse(self.policy.ingest(det(), pose, T0 + 0.1, 5, 5))
        self.assertGreaterEqual(self.policy.stats["pose"], 4)


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.policy = make_policy(max_distance_m=10.0)
        self.policy.sync(1, "map-a")

    def test_yaw_zero_maps_forward_and_left(self):
        # 车在 (0.5,0.5) 朝东；前 1m、左 0.6m -> 世界 (1.5,1.1) -> 格 (1,1)。
        self.assertTrue(self.policy.ingest(det(x=1.0, y=0.6), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 1)])

    def test_yaw_ninety_degrees_points_north(self):
        pose = Pose(0.5, 0.5, math.pi / 2.0)
        self.assertTrue(self.policy.ingest(det(x=1.0, y=0.0), pose, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(0, 1)])

    def test_yaw_one_hundred_eighty_points_west(self):
        pose = Pose(2.5, 2.5, math.pi)
        self.assertTrue(self.policy.ingest(det(x=1.1, y=0.0), pose, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 2)])

    def test_cell_size_used_for_floor(self):
        policy = make_policy(cell_size=0.5, max_distance_m=10.0)
        policy.sync(1, "m")
        # 世界 (1.1,0.5) / 0.5 -> 格 (2,1)
        self.assertTrue(policy.ingest(det(x=0.6, y=0.0), POSE, T0 + 0.1, 10, 10))
        self.assertEqual(policy.drain(T0 + 0.1), [(2, 1)])

    def test_outside_map_dropped(self):
        # 世界 x=1.5 落在 1x1 图外。
        self.assertFalse(self.policy.ingest(det(x=1.0, y=0.0), POSE, T0 + 0.1, 1, 1))
        self.assertEqual(self.policy.stats["outside"], 1)

    def test_negative_world_outside(self):
        policy = make_policy(max_distance_m=10.0)
        policy.sync(1, "m")
        self.assertFalse(policy.ingest(det(x=0.6, y=-0.6), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(policy.stats["outside"], 1)


class TestDedupAndReset(unittest.TestCase):
    def setUp(self):
        self.policy = make_policy()
        self.policy.sync(1, "map-a")

    def test_same_cell_dedup_in_pending(self):
        self.assertTrue(self.policy.ingest(det(x=1.0, y=0.0), POSE, T0 + 0.1, 5, 5))
        self.assertFalse(self.policy.ingest(det(x=1.01, y=0.01), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.stats["duplicate"], 1)
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 0)])

    def test_same_cell_dedup_after_report(self):
        self.assertTrue(self.policy.ingest(det(), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 0)])
        self.assertFalse(self.policy.ingest(det(ts=T0 + 0.2), POSE, T0 + 0.3, 5, 5))
        self.assertEqual(self.policy.stats["duplicate"], 1)

    def test_different_cells_both_accepted(self):
        self.assertTrue(self.policy.ingest(det(x=0.6, y=0.0), POSE, T0 + 0.1, 5, 5))
        self.assertTrue(self.policy.ingest(det(x=1.6, y=0.0), POSE, T0 + 0.1, 5, 5))
        self.assertEqual(self.policy.drain(T0 + 0.1), [(1, 0)])
        self.assertEqual(self.policy.drain(T0 + 0.7), [(2, 0)])

    def test_sync_same_round_and_map_keeps_dedup(self):
        self.policy.ingest(det(), POSE, T0 + 0.1, 5, 5)
        self.policy.drain(T0 + 0.1)
        self.policy.sync(1, "map-a")
        self.assertFalse(self.policy.ingest(det(ts=T0 + 0.2), POSE, T0 + 0.3, 5, 5))

    def test_new_round_resets_dedup(self):
        self.policy.ingest(det(), POSE, T0 + 0.1, 5, 5)
        self.policy.drain(T0 + 0.1)
        self.policy.sync(2, "map-a")
        self.assertTrue(self.policy.ingest(det(ts=T0 + 0.2), POSE, T0 + 0.3, 5, 5))

    def test_new_map_resets_dedup(self):
        self.policy.ingest(det(), POSE, T0 + 0.1, 5, 5)
        self.policy.drain(T0 + 0.1)
        self.policy.sync(1, "map-b")
        self.assertTrue(self.policy.ingest(det(ts=T0 + 0.2), POSE, T0 + 0.3, 5, 5))


class TestRateAndPending(unittest.TestCase):
    def test_rate_limit_spaces_new_cells(self):
        policy = make_policy(max_result_age_s=10.0, max_reports_per_second=2.0)
        policy.sync(1, "m")
        for ground_x in (0.6, 1.6, 2.6):
            self.assertTrue(policy.ingest(det(x=ground_x, ts=T0), POSE, T0, 10, 10))
        self.assertEqual(policy.drain(T0), [(1, 0)])
        self.assertEqual(policy.drain(T0 + 0.49), [])
        self.assertEqual(policy.drain(T0 + 0.50), [(2, 0)])
        self.assertEqual(policy.drain(T0 + 0.51), [])
        self.assertEqual(policy.drain(T0 + 1.00), [(3, 0)])
        self.assertEqual(policy.stats["reported"], 3)

    def test_pending_overflow_drops_newest(self):
        policy = make_policy(max_result_age_s=10.0, max_reports_per_second=0.1, max_pending=2)
        policy.sync(1, "m")
        self.assertTrue(policy.ingest(det(x=0.6, ts=T0), POSE, T0, 10, 10))
        self.assertTrue(policy.ingest(det(x=1.6, ts=T0), POSE, T0, 10, 10))
        self.assertFalse(policy.ingest(det(x=2.6, ts=T0), POSE, T0, 10, 10))
        self.assertEqual(policy.stats["overflow"], 1)
        self.assertEqual(policy.pending_count, 2)

    def test_expired_pending_is_dropped_and_seen_cleared(self):
        policy = make_policy(max_result_age_s=1.0, max_reports_per_second=0.5)
        policy.sync(1, "m")
        self.assertTrue(policy.ingest(det(x=0.6, ts=T0), POSE, T0, 10, 10))
        self.assertTrue(policy.ingest(det(x=1.6, ts=T0), POSE, T0, 10, 10))
        self.assertEqual(policy.drain(T0), [(1, 0)])
        self.assertEqual(policy.drain(T0 + 1.01), [])
        self.assertEqual(policy.stats["expired"], 1)
        # 过期未报的格不再占着去重集合，后来重新看见可再次入队。
        self.assertTrue(policy.ingest(det(x=1.6, ts=T0 + 1.2), POSE, T0 + 1.2, 10, 10))

    def test_new_round_clears_pending_and_rate(self):
        policy = make_policy(max_result_age_s=10.0, max_reports_per_second=0.1)
        policy.sync(1, "m")
        self.assertTrue(policy.ingest(det(x=0.6, ts=T0), POSE, T0, 10, 10))
        self.assertTrue(policy.ingest(det(x=1.6, ts=T0), POSE, T0, 10, 10))
        self.assertEqual(policy.drain(T0), [(1, 0)])
        policy.sync(2, "m")
        self.assertEqual(policy.pending_count, 0)
        self.assertTrue(policy.ingest(det(x=1.6, ts=T0 + 0.1), POSE, T0 + 0.1, 10, 10))
        self.assertEqual(policy.drain(T0 + 0.1), [(2, 0)])

    def test_drain_ignores_non_numeric_now(self):
        self.assertEqual(make_policy().drain(float("nan")), [])


class TestValidationAndSnapshot(unittest.TestCase):
    def test_bad_constructor_values_rejected(self):
        cases = [
            {"cell_size": 0}, {"min_confidence": -0.1},
            {"min_confidence": 1.1}, {"max_distance_m": 0},
            {"min_forward_m": -0.1}, {"max_result_age_s": 0},
            {"max_reports_per_second": 0}, {"max_pending": 0},
            {"max_pending": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    make_policy(**kwargs)

    def test_snapshot_mentions_counts(self):
        policy = make_policy()
        policy.sync(1, "m")
        policy.ingest(det(), POSE, T0 + 0.1, 5, 5)
        policy.drain(T0 + 0.1)
        text = policy.snapshot()
        self.assertIn("reports=1", text)
        self.assertIn("pending=0", text)


if __name__ == "__main__":
    unittest.main()
