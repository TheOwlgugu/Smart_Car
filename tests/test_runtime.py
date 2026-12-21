# -*- coding: utf-8 -*-
"""运行边界回归：没有串口、网络或相机也能重现阻塞与装配失败。"""
import asyncio
import logging
import unittest
from unittest.mock import patch

from app.session import Session
from debug.bench_drive import BenchDrive
from debug.obstacle_injector import ObstacleInjector, parse_injects
from runtime.commands import make_on_frame, on_disconnect
from runtime.drive_output import DriveOutput, may_drive
from tests import test_main_wiring as fake
from user.bootstrap import obstacle_sources
from user.main import main


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        fake.FakeSerial.instances = []
        fake.FakeSerial.fatal_after = None
        fake.FakeClient.instances = []
        fake.FakeClient.script_queue = []
        self.addCleanup(setattr, fake.FakeSerial, "fatal_after", None)

    def launch(self, client, **kwargs):
        return main(["--uri", "ws://127.0.0.1:9"], config=fake.CONFIG,
                    client_factory=client, serial_factory=fake.FakeSerial,
                    storage=fake.FakeStorage(), **kwargs)

    def test_client_construction_failure_closes_open_serial(self):
        def fail(*args, **kwargs):
            raise RuntimeError("client init failed")

        with self.assertRaisesRegex(RuntimeError, "client init"):
            self.launch(fail)
        serial = fake.FakeSerial.instances[-1]
        self.assertTrue(serial.stopped)
        self.assertEqual(serial.frames[-1], fake.ZERO)

    def test_fatal_interrupts_silent_connection(self):
        class Silent(fake.FakeClient):
            async def run(self):
                try:
                    # stop() 只改标志，正等待收帧的协程不会自行醒来。
                    await asyncio.sleep(0.5)
                    raise AssertionError("串口 fatal 后仍在等下一帧")
                finally:
                    self.released = True

        fake.FakeSerial.fatal_after = 1
        self.assertEqual(self.launch(Silent), 3)
        client = fake.FakeClient.instances[-1]
        self.assertTrue(client.stopped and client.released)
        self.assertTrue(fake.FakeSerial.instances[-1].stopped)

    def test_pending_tasks_drained_before_loop_close(self):
        observed = []

        class Client(fake.FakeClient):
            async def run(self):
                current = getattr(asyncio, "current_task", None) or asyncio.Task.current_task
                tasks = getattr(asyncio, "all_tasks", None) or asyncio.Task.all_tasks
                observed.extend(t for t in tasks() if t is not current())

        self.assertEqual(self.launch(Client), 0)
        self.assertTrue(observed)
        self.assertTrue(all(t.done() for t in observed))

    def test_tick_failure_stops_client_and_serial(self):
        class Waiting(fake.FakeClient):
            async def run(self):
                await asyncio.sleep(0.5)

        with patch.object(Session, "tick", side_effect=RuntimeError("tick failed")):
            with self.assertRaisesRegex(RuntimeError, "tick failed"):
                self.launch(Waiting)
        self.assertTrue(fake.FakeClient.instances[-1].stopped)
        self.assertTrue(fake.FakeSerial.instances[-1].stopped)
        self.assertEqual(fake.FakeSerial.instances[-1].frames[-1], fake.ZERO)

    def test_missing_config_exits_before_opening_serial(self):
        with patch("user.main.load_config", side_effect=FileNotFoundError("missing")):
            self.assertEqual(main([]), 2)
        self.assertFalse(fake.FakeSerial.instances)


class TestCommands(unittest.TestCase):
    def setUp(self):
        self.log = logging.getLogger("test")
        self.session = Session("car")
        self.serial = fake.FakeSerial("test", 115200, idle_frame=fake.ZERO)
        self.drive = DriveOutput(fake.car.create(), self.serial, BenchDrive(0.1))
        self.feed = make_on_frame(self.session, self.drive, self.log)
        self.feed(fake.MAP_FRAME)
        self.feed(fake.META_FRAME)
        self.feed("Start")

    def test_reconnect_requires_explicit_resume(self):
        self.drive.tick(0, may_drive(self.session))
        self.assertNotEqual(self.serial.frames[-1], fake.ZERO)
        on_disconnect(self.session, self.drive, self.log)
        self.assertEqual(self.serial.frames[-1], fake.ZERO)
        self.session.on_connected(1)
        self.feed(fake.MAP_FRAME)
        self.feed(fake.META_FRAME)
        self.assertTrue(may_drive(self.session))
        self.drive.tick(2, may_drive(self.session))
        self.assertEqual(self.serial.frames[-1], fake.ZERO)
        self.feed(" r ")
        self.drive.tick(3, may_drive(self.session))
        self.assertNotEqual(self.serial.frames[-1], fake.ZERO)

    def test_pause_sets_idle_before_session(self):
        seen = []
        self.session.on_text = lambda text, now: seen.append(self.serial.frames[-1])
        self.drive.tick(0, True)
        self.feed(" p ")
        self.assertEqual(seen, [fake.ZERO])
        self.assertFalse(self.drive.source.armed)

    def test_inject_only_once_even_after_new_start(self):
        points = parse_injects(["2;1", "bad", "a,b", "1,1"], self.log)
        self.assertEqual(points, [(2, 1), (1, 1)])
        source = ObstacleInjector(points, self.log)
        self.assertEqual(source.tick(self.session, 0), [])
        self.assertEqual(source.tick(self.session, 1.99), [])
        self.feed("P")
        self.assertEqual(source.tick(self.session, 3), [])
        self.feed("R")
        self.assertEqual(source.tick(self.session, 4), points)
        self.feed("End")
        self.feed("Start")
        self.assertEqual(source.tick(self.session, 10), [])

    def test_injection_disabled_by_default_and_follows_vision(self):
        self.assertEqual(obstacle_sources(None, [], self.log), [])
        vision = object()
        sources = obstacle_sources(vision, ["1,1"], self.log)
        self.assertIs(sources[0][1], vision)
        self.assertIsInstance(sources[1][1], ObstacleInjector)
