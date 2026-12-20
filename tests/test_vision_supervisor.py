# -*- coding: utf-8 -*-
"""父进程视觉看护：启动参数、非阻塞 poll、坏消息/退出处理、stop 回收。"""
import logging
import unittest
from collections import deque
from queue import Empty

from vision.contract import Detection
from vision.supervisor import VisionSupervisor


class FakeQueue(object):
    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self.items = deque()
        self.closed = False
        self.cancelled = False

    def put_nowait(self, item):
        self.items.append(item)

    def get_nowait(self):
        if not self.items:
            raise Empty
        return self.items.popleft()

    def close(self):
        self.closed = True

    def cancel_join_thread(self):
        self.cancelled = True


class FakeEvent(object):
    def __init__(self):
        self.set_called = False

    def set(self):
        self.set_called = True


class FakeProcess(object):
    def __init__(self, target=None, args=None):
        self.target = target
        self.args = args
        self.daemon = False
        self.pid = 4321
        self.exitcode = None
        self.alive = False
        self.started = False
        self.terminated = False
        self.joined = []
        self.finish_on_join = False

    def start(self):
        self.started = True
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joined.append(timeout)
        if self.finish_on_join:
            self.alive = False
            self.exitcode = 0

    def terminate(self):
        self.terminated = True
        self.alive = False
        self.exitcode = -15


class _Log(object):
    def __init__(self):
        self.errors = []
        self.warnings = []

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        self.warnings.append(args[0] % args[1:] if len(args) > 1 else args[0])

    def error(self, *args, **kwargs):
        self.errors.append(args[0] % args[1:] if len(args) > 1 else args[0])


def make_supervisor(items=(), queue_size=7, log=None, clock=None):
    queue = FakeQueue(queue_size)
    event = FakeEvent()
    created = []

    def process_factory(target=None, args=None):
        process = FakeProcess(target=target, args=args)
        created.append(process)
        return process

    supervisor = VisionSupervisor(
        {"queue_size": queue_size, "config_marker": 9}, "/tmp/root",
        log=log or _Log(), queue_factory=lambda size: queue,
        process_factory=process_factory, event_factory=lambda: event,
        target="fake-target", clock=clock or (lambda: 1000.0),
    )
    supervisor.start()
    queue.items.extend(list(items))
    return supervisor, queue, event, created[0]


class TestLifecycle(unittest.TestCase):
    def test_start_passes_config_queue_event_and_sets_daemon(self):
        supervisor, queue, event, process = make_supervisor(queue_size=11)
        self.assertTrue(process.started)
        self.assertTrue(process.daemon)
        self.assertEqual(queue.maxsize, 11)
        self.assertEqual(process.target, "fake-target")
        cfg, q, ev, root = process.args
        self.assertEqual(cfg["config_marker"], 9)
        self.assertIs(q, queue)
        self.assertIs(ev, event)
        self.assertEqual(root, "/tmp/root")
        self.assertTrue(supervisor.alive)

    def test_start_is_idempotent(self):
        supervisor, queue, event, process = make_supervisor()
        created = []
        supervisor._process_factory = lambda **kwargs: created.append(kwargs)
        self.assertIs(supervisor.start(), supervisor)
        self.assertEqual(created, [])

    def test_bad_queue_size_rejected_before_start(self):
        for value in (0, -1, "x"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    VisionSupervisor({"queue_size": value}, "/tmp/root", log=_Log())

    def test_graceful_stop_sets_event_joins_and_closes_queue(self):
        supervisor, queue, event, process = make_supervisor()
        process.finish_on_join = True
        supervisor.stop(timeout=1.25)
        self.assertTrue(event.set_called)
        self.assertEqual(process.joined, [1.25])
        self.assertFalse(process.terminated)
        self.assertTrue(queue.closed)
        self.assertTrue(queue.cancelled)
        self.assertFalse(supervisor.alive)
        supervisor.stop()
        self.assertEqual(process.joined, [1.25], "重复 stop 不应重复操作")

    def test_wedged_child_is_terminated(self):
        supervisor, queue, event, process = make_supervisor()
        supervisor.stop(timeout=0.01)
        self.assertTrue(event.set_called)
        self.assertEqual(process.joined, [0.01, 0.5])
        self.assertTrue(process.terminated)
        self.assertFalse(supervisor.alive)

    def test_stop_before_start_is_noop(self):
        supervisor = VisionSupervisor({}, "/tmp/root", log=_Log())
        supervisor.stop()
        self.assertFalse(supervisor.alive)


class TestPoll(unittest.TestCase):
    def test_poll_returns_valid_detections_nonblocking(self):
        supervisor, queue, event, process = make_supervisor(
            [(1, 2.5, 0.9, 10.0), [3, 4, 0.8, 11]])
        result = supervisor.poll(12.0)
        self.assertEqual(result, [Detection(1.0, 2.5, 0.9, 10.0),
                                  Detection(3.0, 4.0, 0.8, 11.0)])
        self.assertEqual(queue.items, deque(), "应把当前积压读空")
        self.assertEqual(supervisor.stats["received"], 2)
        self.assertEqual(supervisor.stats["invalid"], 0)

    def test_malformed_messages_are_dropped_and_counted(self):
        bad = [(float("nan"), 0, 0.5, 1), (1, 0, 0.5),
               ("x", 0, 0.5, 1), (1, 0, True, 1), None]
        supervisor, queue, event, process = make_supervisor(bad + [(1, 2, 0.9, 5)])
        result = supervisor.poll(6.0)
        self.assertEqual(result, [Detection(1.0, 2.0, 0.9, 5.0)])
        self.assertEqual(supervisor.stats["received"], 6)
        self.assertEqual(supervisor.stats["invalid"], 5)

    def test_dead_child_logged_once_and_poll_still_drains(self):
        log = _Log()
        supervisor, queue, event, process = make_supervisor(log=log)
        queue.items.append((1, 2, 0.9, 5))
        process.alive = False
        process.exitcode = 1
        self.assertEqual(supervisor.poll(6.0), [Detection(1.0, 2.0, 0.9, 5.0)])
        self.assertEqual(len(log.errors), 1)
        self.assertIn("exitcode=1", str(log.errors[0]))
        self.assertEqual(supervisor.poll(7.0), [])
        self.assertEqual(len(log.errors), 1, "死亡只报一次，不刷屏")
        self.assertFalse(supervisor.alive)

    def test_snapshot_has_alive_and_counts(self):
        now = [100.0]
        supervisor, queue, event, process = make_supervisor(
            [(1, 2, 0.9, 5)], clock=lambda: now[0])
        supervisor.poll(100.0)
        now[0] = 102.5
        text = supervisor.snapshot()
        self.assertIn("alive=True", text)
        self.assertIn("recv=1", text)
        self.assertIn("last=2.5s", text)


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
