# -*- coding: utf-8 -*-
"""父进程 VisionBridge：只在可申领时上报、静态位姿链、待报跨 tick 弹出、回合重置。"""
import logging
import math
import unittest

from app.session import Session
from vision.bridge import VisionBridge, make_pose_provider
from vision.contract import Detection, Pose

MAP_FRAME = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
META_FRAME = ('{"cmd":"meta","Version":"1.0","Points":['
              '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1}]}')
T = 500.0
POSE = Pose(0.5, 0.5, 0.0)


class _Log(object):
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


class FakeSupervisor(object):
    instances = []

    def __init__(self, config, project_root, log=None):
        self.config = config
        self.project_root = project_root
        self.queue = []
        self.started = False
        self.stopped = False
        self.poll_count = 0
        self.poll_now = []
        FakeSupervisor.instances.append(self)

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def poll(self, now):
        self.poll_count += 1
        self.poll_now.append(now)
        items = self.queue
        self.queue = []
        return items

    def snapshot(self):
        return "fake-worker"


def make_session(started=True):
    session = Session("car01")
    session.on_text(MAP_FRAME, T)
    session.on_text(META_FRAME, T)
    if started:
        session.on_text("Start", T)
    return session


def make_bridge(config=None, pose_provider=lambda: POSE):
    cfg = {"max_result_age_s": 10.0}
    if config:
        cfg.update(config)
    return VisionBridge(cfg, "/tmp/project", cell_size=1.0, log=_Log(),
                        supervisor_factory=FakeSupervisor,
                        pose_provider=pose_provider, clock=lambda: T)


class Base(unittest.TestCase):
    def setUp(self):
        FakeSupervisor.instances = []


class TestPoseProvider(unittest.TestCase):
    def test_static_pose(self):
        provider = make_pose_provider({"x": 1, "y": 2, "yaw": 0.5})
        self.assertEqual(provider(), Pose(1.0, 2.0, 0.5))

    def test_no_pose_returns_none(self):
        self.assertIsNone(make_pose_provider(None)())

    def test_bad_pose_rejected(self):
        for value in ("bad", {"x": 1, "y": 2}, {"x": float("nan"), "y": 0, "yaw": 0}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    make_pose_provider(value)


class TestLifecycle(Base):
    def test_start_stop_delegate(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        self.assertIs(bridge.start(), bridge)
        bridge.start()
        self.assertTrue(sup.started)
        self.assertIn("fake-worker", bridge.snapshot())
        bridge.stop()
        bridge.stop()
        self.assertTrue(sup.stopped)

    def test_invalid_cell_size_rejected(self):
        with self.assertRaises(ValueError):
            VisionBridge({}, "/tmp", cell_size=0, log=_Log(),
                         supervisor_factory=FakeSupervisor,
                         pose_provider=lambda: POSE)


class TestGating(Base):
    def test_idle_detection_is_drained_discarded_and_not_later_reported(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=False)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.01), [])
        self.assertEqual(sup.poll_count, 1)
        self.assertEqual(sup.queue, [])
        self.assertEqual(bridge.policy.stats["accepted"], 0)

        session.on_text("Start", T + 0.1)
        self.assertEqual(bridge.tick(session, T + 0.2), [])
        self.assertEqual(bridge.policy.stats["accepted"], 0)

    def test_running_emits_cell_using_pose(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [(1, 0)])
        self.assertEqual(sup.poll_now, [T + 0.1])
        self.assertEqual(bridge.policy.stats["reported"], 1)

    def test_missing_pose_blocks_report(self):
        bridge = make_bridge(pose_provider=lambda: None)
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [])
        self.assertEqual(bridge.policy.stats["pose"], 1)

    def test_yaw_rotates_ground_point_to_world_cell(self):
        bridge = make_bridge(pose_provider=lambda: Pose(0.5, 0.5, math.pi / 2))
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [(0, 1)])

    def test_pending_cell_drains_on_later_empty_ticks(self):
        bridge = make_bridge({"max_reports_per_second": 1.0})
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.extend([
            Detection(0.6, 0.0, 0.9, T),
            Detection(1.6, 0.0, 0.9, T),
        ])
        self.assertEqual(bridge.tick(session, T), [(1, 0)])
        self.assertEqual(sup.queue, [])
        self.assertEqual(bridge.tick(session, T + 0.2), [])
        self.assertEqual(bridge.policy.pending_count, 1)
        self.assertEqual(bridge.tick(session, T + 1.0), [(2, 0)])
        self.assertEqual(bridge.policy.pending_count, 0)

    def test_new_round_resets_dedup(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [(1, 0)])

        sup.queue.append(Detection(0.6, 0.0, 0.9, T + 0.2))
        self.assertEqual(bridge.tick(session, T + 0.3), [])
        self.assertEqual(bridge.policy.stats["duplicate"], 1)

        session.on_text("End", T + 0.4)
        session.on_text("Start", T + 0.5)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T + 0.6))
        self.assertEqual(bridge.tick(session, T + 0.7), [(1, 0)])

    def test_start_from_paused_resets_dedup_even_round_index_keeps(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [(1, 0)])
        session.add_obstacle(1, 0, T + 0.15)
        self.assertEqual(session.grid.local_obstacles, frozenset([(1, 0)]))

        session.on_text("P", T + 0.2)
        self.assertEqual(bridge.tick(session, T + 0.25), [])
        round_before = session.round_state.round_index
        session.on_text("Start", T + 0.3)        # RoundState: Paused → Running 不加轮次
        self.assertEqual(session.round_state.round_index, round_before)
        self.assertEqual(session.grid.local_obstacles, frozenset())
        sup.queue.append(Detection(0.6, 0.0, 0.9, T + 0.4))
        self.assertEqual(bridge.tick(session, T + 0.5), [(1, 0)])

    def test_repeated_start_while_running_resets_dedup(self):
        bridge = make_bridge()
        sup = FakeSupervisor.instances[-1]
        session = make_session(started=True)
        sup.queue.append(Detection(0.6, 0.0, 0.9, T))
        self.assertEqual(bridge.tick(session, T + 0.1), [(1, 0)])
        session.add_obstacle(1, 0, T + 0.15)
        self.assertEqual(session.grid.local_obstacles, frozenset([(1, 0)]))

        round_before = session.round_state.round_index
        session.on_text("Start", T + 0.2)        # 幂等命令，但 Session 仍清本地障碍
        self.assertEqual(session.round_state.round_index, round_before)
        self.assertEqual(session.grid.local_obstacles, frozenset())
        sup.queue.append(Detection(0.6, 0.0, 0.9, T + 0.3))
        self.assertEqual(bridge.tick(session, T + 0.4), [(1, 0)])


if __name__ == "__main__":
    unittest.main()
