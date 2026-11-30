# -*- coding: utf-8 -*-
"""app/session.py 的单测：帧 → 状态机 → 待发帧。"""
import json
import unittest

from app.session import Session

MAP_FRAME = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
META_FRAME = ('{"cmd":"meta","Version":"1.0","Points":['
              '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1}]}')


class FakeStorage(object):
    def __init__(self):
        self.calls = []

    def on_map(self, grid, raw_frame):
        self.calls.append(("map", grid.map_id(), len(raw_frame or "")))
        return True

    def on_meta(self, grid, version, points):
        self.calls.append(("meta", version, len(points)))
        return True

    def on_tmap(self, grid):
        self.calls.append(("tmap", grid.map_id()))
        return True

    def kinds(self):
        return [call[0] for call in self.calls]


class _SilentLog(object):
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def new_session():
    store = FakeStorage()
    return Session("car01", storage=store, log=_SilentLog()), store


def ready_session():
    """地图 + 点都到齐、正在跑的会话。"""
    session, store = new_session()
    session.on_text(MAP_FRAME, 0.0)
    session.on_text(META_FRAME, 0.0)
    session.on_text("Start", 0.0)
    return session, store


class TestConnection(unittest.TestCase):
    def test_hello_on_connect(self):
        session, _ = new_session()
        frames = session.on_connected(0.0)
        self.assertEqual(frames, ['{"cmd":"hello","carId":"car01"}'])

    def test_hello_uses_car_id(self):
        session = Session("car07", storage=FakeStorage(), log=_SilentLog())
        self.assertIn('"carId":"car07"', session.on_connected(0.0)[0])

    def test_disconnect_resets_snapshot(self):
        session, _ = ready_session()
        self.assertTrue(session.round_state.has_snapshot)
        self.assertEqual(session.on_disconnected(1.0), [])
        self.assertFalse(session.round_state.has_snapshot)

    def test_reconnect_sends_hello_again(self):
        session, _ = new_session()
        session.on_connected(0.0)
        session.on_disconnected(1.0)
        self.assertEqual(session.on_connected(2.0), ['{"cmd":"hello","carId":"car01"}'])


class TestIncoming(unittest.TestCase):
    def test_map_frame(self):
        session, store = new_session()
        self.assertEqual(session.on_text(MAP_FRAME, 0.0), [])
        self.assertTrue(session.grid.ready)
        self.assertEqual(session.grid.map_id()[:4], "3x3-")
        self.assertTrue(session.round_state.map_ready)
        self.assertIn("map", store.kinds())

    def test_meta_frame(self):
        session, store = new_session()
        session.on_text(MAP_FRAME, 0.0)
        self.assertEqual(session.on_text(META_FRAME, 0.0), [])
        self.assertEqual(session.grid.start, (0, 0))
        self.assertEqual(session.grid.goal, (2, 2))
        self.assertTrue(session.round_state.meta_ready)
        self.assertIn("meta", store.kinds())

    def test_meta_before_map_is_tolerated(self):
        session, _ = new_session()
        self.assertEqual(session.on_text(META_FRAME, 0.0), [])
        self.assertIsNone(session.grid.start, "没有地图时点全部越界丢弃")

    def test_bad_json_dropped(self):
        session, _ = new_session()
        self.assertEqual(session.on_text('{"cmd":', 0.0), [])

    def test_unknown_command_dropped(self):
        session, _ = new_session()
        self.assertEqual(session.on_text("Stop", 0.0), [])

    def test_unknown_json_cmd_dropped(self):
        session, _ = new_session()
        self.assertEqual(session.on_text('{"cmd":"hello"}', 0.0), [])

    def test_invalid_map_rejected(self):
        session, store = new_session()
        bad = '{"cmd":"map","Width":3,"Height":3,"Cells":[1,2,3]}'
        self.assertEqual(session.on_text(bad, 0.0), [])
        self.assertFalse(session.grid.ready)
        self.assertNotIn("map", store.kinds())


class TestRoundCommands(unittest.TestCase):
    def test_start(self):
        session, _ = new_session()
        session.on_text("Start", 0.0)
        self.assertTrue(session.round_state.running)
        self.assertEqual(session.round_state.round_index, 1)

    def test_start_without_data_is_degraded(self):
        session, _ = new_session()
        session.on_text("Start", 0.0)
        self.assertTrue(session.round_state.degraded)

    def test_pause_resume(self):
        session, _ = ready_session()
        session.on_text("P", 1.0)
        self.assertTrue(session.round_state.paused)
        session.on_text("R", 2.0)
        self.assertTrue(session.round_state.running)

    def test_end_clears_local_obstacles(self):
        session, store = ready_session()
        session.add_obstacle(1, 1, 0.0)
        self.assertTrue(session.grid.local_obstacles)

        session.on_text("End", 1.0)
        self.assertTrue(session.round_state.idle)
        self.assertEqual(session.grid.local_obstacles, frozenset())
        self.assertIn("tmap", store.kinds())

    def test_start_clears_previous_round_obstacles(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.on_text("End", 1.0)
        session.on_text("Start", 2.0)
        self.assertEqual(session.grid.local_obstacles, frozenset())


class TestOutgoing(unittest.TestCase):
    def test_no_claim_before_start(self):
        session, _ = new_session()
        session.on_text(MAP_FRAME, 0.0)
        session.on_text(META_FRAME, 0.0)
        session.add_obstacle(1, 1, 0.0)
        self.assertEqual(session.tick(0.1), [], "没在跑的时候不该申领")

    def test_no_claim_when_paused(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.on_text("P", 0.0)
        self.assertEqual(session.tick(0.1), [])

    def test_no_claim_when_clean(self):
        session, _ = ready_session()
        self.assertEqual(session.tick(0.1), [], "没有未同步障碍就不该申领")

    def test_claim_when_dirty(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        frames = session.tick(0.1)
        self.assertEqual(frames, ['{"cmd":"req","x":1,"n":1}'])

    def test_ack_pushes_everything(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.tick(0.1)

        frames = session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)
        self.assertEqual(len(frames), 1)
        payload = json.loads(frames[0])
        self.assertEqual(payload["cmd"], "push")
        self.assertEqual(payload["Points"], [{"X": 1, "Y": 1, "type": 2}])

    def test_ack_pushes_even_with_no_points(self):
        """无条件 push：空也要发，否则这个申领要占满 5 秒。"""
        session, _ = ready_session()
        session.tick(0.1)
        frames = session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)
        self.assertEqual(frames, ['{"cmd":"push","Points":[]}'])

    def test_no_pushes_immediately_after_ack(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.tick(0.1)
        session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)
        self.assertEqual(session.tick(0.3), [],
                         "刚 push 完要等广播，不能立刻再抢号")

    def test_retries_after_grace_without_meta(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.tick(0.1)
        session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)

        self.assertEqual(session.tick(2.1), [], "还在宽限期内")
        frames = session.tick(2.3)
        self.assertEqual(frames, ['{"cmd":"req","x":1,"n":2}'],
                         "宽限期过了还没等到广播，应当重试")

    def test_meta_stops_retrying(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.tick(0.1)
        session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)
        session.on_text('{"cmd":"meta","Version":"2.0","Points":['
                        '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1},'
                        '{"X":1,"Y":1,"type":2}]}', 0.5)

        self.assertFalse(session.grid.dirty, "障碍已被服务器确认")
        self.assertEqual(session.tick(3.0), [])

    def test_no_frame_updates_claim(self):
        session, _ = ready_session()
        session.add_obstacle(1, 1, 0.0)
        session.tick(0.1)
        session.on_text('{"cmd":"no","x":1,"n":1}', 0.2)

        self.assertEqual(session.claim.srv_n, 1)
        self.assertEqual(session.tick(0.25), [], "退避期内不发")
        frames = session.tick(1.0)
        self.assertEqual(frames, ['{"cmd":"req","x":1,"n":2}'])

    def test_version_regression_on_no(self):
        session, _ = ready_session()
        session.on_text('{"cmd":"meta","Version":"8.0","Points":[]}', 0.0)
        self.assertEqual(session.claim.x, 8)

        session.add_obstacle(1, 1, 0.0)
        session.on_text('{"cmd":"no","x":1,"n":0}', 0.1)
        self.assertEqual(session.claim.x, 1, "服务器回退时必须跟到 1")


class TestObstacles(unittest.TestCase):
    def test_add_obstacle_persists_tmap(self):
        session, store = new_session()
        session.on_text(MAP_FRAME, 0.0)
        before = len(store.calls)
        self.assertEqual(session.add_obstacle(1, 1, 0.0), [])
        self.assertEqual(len(store.calls), before + 1)
        self.assertEqual(store.calls[-1][0], "tmap")

    def test_duplicate_obstacle_ignored(self):
        session, _ = new_session()
        session.on_text(MAP_FRAME, 0.0)
        session.add_obstacle(1, 1, 0.0)
        before = len(session.grid.local_obstacles)
        session.add_obstacle(1, 1, 0.0)
        self.assertEqual(len(session.grid.local_obstacles), before)

    def test_obstacle_before_map_is_ignored(self):
        session, _ = new_session()
        self.assertEqual(session.add_obstacle(1, 1, 0.0), [])
        self.assertEqual(session.grid.local_obstacles, frozenset())


class TestFullFlow(unittest.TestCase):
    def test_map_to_broadcast(self):
        session, store = ready_session()
        session.add_obstacle(1, 1, 0.0)

        self.assertEqual(session.tick(0.1), ['{"cmd":"req","x":1,"n":1}'])
        push = session.on_text('{"cmd":"ack","x":1,"n":1}', 0.2)
        self.assertEqual(json.loads(push[0])["cmd"], "push")

        session.on_text('{"cmd":"meta","Version":"2.0","Points":['
                        '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1},'
                        '{"X":1,"Y":1,"type":2}]}', 0.3)

        self.assertEqual(session.claim.x, 2)
        self.assertEqual(session.claim.srv_n, 0)
        self.assertFalse(session.grid.dirty)
        self.assertEqual(session.stats["push"], 1)

    def test_snapshot_is_loggable(self):
        session, _ = ready_session()
        text = session.snapshot()
        self.assertIn("state=running", text)
        self.assertIn("3x3-", text)


if __name__ == "__main__":
    unittest.main()
