# -*- coding: utf-8 -*-
"""M3b 接入 user/main.py：视觉返回的格子走 Session.add_obstacle → req；失败不阻断主循环。"""
import copy
import logging
import unittest

from tests import test_main_wiring as harness
from user import main as app


class _Factory(object):
    instances = []

    def __init__(self, config, project_root, cell_size=None, log=None):
        self.config = config
        self.project_root = project_root
        self.cell_size = cell_size
        self.started = False
        self.stopped = False
        self.ticks = 0
        self.emitted = False
        self.session = None
        type(self).instances.append(self)

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def tick(self, session, now):
        self.ticks += 1
        if session.round_state.can_claim and not self.emitted:
            self.emitted = True
            self.session = session
            return [(1, 1)]
        return []

    def snapshot(self):
        return "fake-vision"


def configure(enabled):
    config = copy.deepcopy(harness.CONFIG)
    if enabled:
        config["vision"] = {"enabled": True}
    return config


def run_main(config, vision_factory, script=None):
    harness.FakeSerial.instances = []
    harness.FakeSerial.fatal_after = None
    harness.FakeClient.instances = []
    harness.FakeClient.script_queue = list(
        script or [harness.MAP_FRAME, harness.META_FRAME, "Start", ("sleep", 0.3)])
    code = app.main(["--uri", "ws://127.0.0.1:9"], config=config,
                    client_factory=harness.FakeClient,
                    serial_factory=harness.FakeSerial,
                    storage=harness.FakeStorage(),
                    vision_factory=vision_factory)
    return code, harness.FakeClient.instances[-1], harness.FakeSerial.instances[-1]


class TestVisionWiring(unittest.TestCase):
    def setUp(self):
        _Factory.instances = []

    def test_disabled_does_not_even_call_factory(self):
        def bomb(*args, **kwargs):
            raise AssertionError("enabled=false 时不应构造视觉")

        code, client, serial = run_main(configure(False), bomb,
                                        script=[("sleep", 0.02)])
        self.assertEqual(code, 0)
        self.assertTrue(serial.started)
        self.assertTrue(serial.stopped)

    def test_emitted_cell_reaches_session_and_triggers_req(self):
        code, client, serial = run_main(configure(True), _Factory)
        self.assertEqual(code, 0)
        self.assertEqual(len(_Factory.instances), 1)
        vision = _Factory.instances[0]
        self.assertTrue(vision.started)
        self.assertTrue(vision.stopped)
        self.assertTrue(vision.emitted)
        self.assertGreater(vision.ticks, 0)
        self.assertEqual(vision.cell_size, 1.0)
        self.assertEqual(vision.session.grid.local_obstacles, frozenset([(1, 1)]))
        self.assertIn('{"cmd":"req","x":1,"n":1}', client.sent,
                      "视觉格必须经 Session 触发原有申领帧")

    def test_vision_constructor_failure_does_not_stop_main(self):
        def bad_factory(*args, **kwargs):
            raise ValueError("bad vision config")

        code, client, serial = run_main(configure(True), bad_factory,
                                        script=[("sleep", 0.05)])
        self.assertEqual(code, 0)
        self.assertTrue(serial.started)
        self.assertTrue(serial.stopped)
        self.assertTrue(client.sent and client.sent[0].startswith('{"cmd":"hello"'))

    def test_vision_tick_exception_is_contained(self):
        class Broken(_Factory):
            def tick(self, session, now):
                self.ticks += 1
                raise RuntimeError("visual bridge boom")

        code, client, serial = run_main(configure(True), Broken)
        self.assertEqual(code, 0)
        vision = Broken.instances[0]
        self.assertGreater(vision.ticks, 0)
        self.assertTrue(vision.stopped)
        self.assertTrue(serial.started)


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
