# -*- coding: utf-8 -*-
"""app/claim.py 的单测。

前半段是状态机的逐条行为，后半段（TestAgainstArbiter）用一份 VersionArbiter
规则的 Python 复刻来对跑 —— 相当于把 Unity 的 ProtocolCheck 从"服务器视角"
翻成"客户端视角"验一遍。
"""
import random
import unittest

from app.claim import ClaimMachine


class TestBasic(unittest.TestCase):
    def test_initial_state(self):
        machine = ClaimMachine(version=1)
        self.assertEqual((machine.x, machine.srv_n, machine.pending), (1, 0, False))
        self.assertEqual(machine.next_n(), 1)

    def test_version_below_1_is_clamped(self):
        self.assertEqual(ClaimMachine(version=0).x, 1)
        self.assertEqual(ClaimMachine(version=-5).x, 1)

    def test_no_claim_without_interest(self):
        machine = ClaimMachine()
        self.assertIsNone(machine.tick(now=0.0, want_claim=False))
        self.assertFalse(machine.pending)

    def test_first_claim_uses_n_1(self):
        machine = ClaimMachine()
        self.assertEqual(machine.tick(now=0.0, want_claim=True), 1)
        self.assertTrue(machine.pending)
        self.assertEqual(machine.pending_n, 1)

    def test_only_one_claim_in_flight(self):
        machine = ClaimMachine()
        machine.tick(now=0.0, want_claim=True)
        self.assertIsNone(machine.tick(now=0.1, want_claim=True))
        self.assertIsNone(machine.tick(now=1.0, want_claim=True))

    def test_pending_timeout_allows_retry(self):
        machine = ClaimMachine(pending_timeout=4.0)
        machine.tick(now=0.0, want_claim=True)
        self.assertIsNone(machine.tick(now=3.9, want_claim=True))
        # 4 秒之后认为丢了：不必等服务器那 5 秒的 claimTimeout
        self.assertEqual(machine.tick(now=4.0, want_claim=True), 1)

    def test_retry_at_gates_claims(self):
        machine = ClaimMachine(backoff=(1.0,), jitter=0.0)
        machine.tick(now=0.0, want_claim=True)
        machine.on_no(x=1, n=0, now=0.0)
        self.assertIsNone(machine.tick(now=0.5, want_claim=True))
        self.assertEqual(machine.tick(now=1.0, want_claim=True), 1)


class TestAck(unittest.TestCase):
    def test_ack_accepts_number(self):
        machine = ClaimMachine()
        machine.tick(now=0.0, want_claim=True)
        self.assertTrue(machine.on_ack(x=1, n=1, now=0.1))
        self.assertEqual((machine.srv_n, machine.pending, machine.attempt), (1, False, 0))

    def test_ack_advances_next_n(self):
        machine = ClaimMachine()
        machine.on_ack(x=1, n=3, now=0.0)
        self.assertEqual(machine.next_n(), 4)

    def test_ack_adopts_foreign_version(self):
        # 能收到 ack 说明服务器已接受这个申领，x 照常采信
        machine = ClaimMachine(version=5)
        machine.on_ack(x=2, n=1, now=0.0)
        self.assertEqual(machine.x, 2)

    def test_ack_clears_attempt(self):
        machine = ClaimMachine(backoff=(1.0,), jitter=0.0)
        machine.on_no(x=1, n=2, now=0.0)
        self.assertEqual(machine.attempt, 1)
        machine.on_ack(x=1, n=3, now=1.0)
        self.assertEqual(machine.attempt, 0)


class TestNo(unittest.TestCase):
    def test_no_adopts_occupied_number(self):
        machine = ClaimMachine()
        machine.tick(now=0.0, want_claim=True)
        machine.on_no(x=1, n=3, now=0.0)
        self.assertEqual(machine.srv_n, 3)
        self.assertFalse(machine.pending)
        self.assertEqual(machine.attempt, 1)

    def test_retry_uses_no_n_plus_1(self):
        # no.n = 本批已分配的最大号 → 下一个有效号就是 no.n + 1
        machine = ClaimMachine(backoff=(0.2,), jitter=0.0)
        machine.tick(now=0.0, want_claim=True)
        machine.on_no(x=1, n=3, now=0.0)
        self.assertEqual(machine.tick(now=0.2, want_claim=True), 4)

    def test_version_regression_is_adopted(self):
        """★ 关键：服务器版本回退时不能丢 no.x，否则永远停在旧大版本。"""
        machine = ClaimMachine(version=5, backoff=(0.2,), jitter=0.0)
        machine.tick(now=0.0, want_claim=True)          # 发出 req 5.1
        machine.on_no(x=1, n=0, now=0.0)                # 服务器已经回到 1
        self.assertEqual(machine.x, 1)
        self.assertEqual(machine.next_n(), 1)
        self.assertEqual(machine.tick(now=0.2, want_claim=True), 1)

    def test_version_advance_is_adopted(self):
        machine = ClaimMachine(version=1)
        machine.on_no(x=7, n=2, now=0.0)
        self.assertEqual((machine.x, machine.srv_n), (7, 2))

    def test_backoff_grows_then_caps(self):
        machine = ClaimMachine(backoff=(1.0, 2.0, 4.0), jitter=0.0)
        delays = []
        now = 0.0
        for _ in range(5):
            machine.on_no(x=1, n=0, now=now)
            delays.append(round(machine.retry_at - now, 6))
        self.assertEqual(delays, [1.0, 2.0, 4.0, 4.0, 4.0])

    def test_backoff_never_below_floor(self):
        machine = ClaimMachine(backoff=(0.0,), jitter=0.0)
        machine.on_no(x=1, n=0, now=10.0)
        self.assertGreaterEqual(machine.retry_at - 10.0, 0.05)

    def test_jitter_stays_within_bounds(self):
        machine = ClaimMachine(backoff=(1.0,), jitter=0.2, rng=random.Random(1234))
        machine.on_no(x=1, n=0, now=0.0)
        self.assertTrue(0.8 <= machine.retry_at <= 1.2, machine.retry_at)

    def test_negative_values_are_clamped(self):
        machine = ClaimMachine()
        machine.on_no(x=-3, n=-9, now=0.0)
        self.assertEqual((machine.x, machine.srv_n), (1, 0))


class TestMeta(unittest.TestCase):
    def test_meta_resets_batch(self):
        machine = ClaimMachine()
        machine.on_no(x=1, n=5, now=0.0)
        self.assertEqual(machine.attempt, 1)
        changed = machine.on_meta(version_major=2, now=1.0)
        self.assertTrue(changed)
        self.assertEqual((machine.x, machine.srv_n, machine.next_n()), (2, 0, 1))
        self.assertEqual((machine.attempt, machine.pending, machine.retry_at), (0, False, 1.0))

    def test_meta_clears_pending(self):
        machine = ClaimMachine()
        machine.tick(now=0.0, want_claim=True)
        self.assertTrue(machine.pending)
        machine.on_meta(version_major=2, now=0.1)
        self.assertFalse(machine.pending)

    def test_meta_same_version_reports_unchanged(self):
        machine = ClaimMachine(version=3)
        self.assertFalse(machine.on_meta(version_major=3, now=0.0))
        self.assertEqual(machine.x, 3)

    def test_meta_version_regression_is_adopted(self):
        """★ 换图 / 重进 USE 会让版本回退，不能按"只增不减"过滤。"""
        machine = ClaimMachine(version=5)
        self.assertTrue(machine.on_meta(version_major=1, now=0.0))
        self.assertEqual(machine.x, 1)


class TestLifecycle(unittest.TestCase):
    def test_reset_for_round_keeps_version(self):
        machine = ClaimMachine(version=4)
        machine.on_ack(x=4, n=2, now=0.0)
        machine.on_no(x=4, n=3, now=1.0)
        machine.reset_for_round(now=2.0)
        self.assertEqual((machine.x, machine.srv_n, machine.next_n()), (4, 0, 1))
        self.assertEqual((machine.pending, machine.attempt), (False, 0))

    def test_on_end_drops_pending(self):
        machine = ClaimMachine()
        machine.tick(now=0.0, want_claim=True)
        machine.on_end(now=0.1)
        self.assertFalse(machine.pending)

    def test_snapshot_is_human_readable(self):
        text = ClaimMachine().snapshot()
        self.assertIn("x=1", text)
        self.assertIn("next=1", text)


# ---------------- 与服务器规则对跑 ----------------

class FakeArbiter(object):
    """VersionArbiter.cs 的 Python 复刻（只保留客户端需要验证的部分）。

    规则来源：Script/Net/VersionArbiter.cs
      - x != VersionX → no(VersionX, NextN-1)
      - n != NextN / 超过批量上限 / 同一辆车已持有 → no(VersionX, NextN-1)
      - claims 清空 → 本批有新增则 VersionX+1 并广播，否则版本不动
    """

    MAX_CLAIMS = 8
    CLAIM_TIMEOUT = 5.0

    def __init__(self, version_x=1):
        self.version_x = version_x
        self.next_n = 1
        self.batch_open = False
        self.merged = 0
        self.claims = {}          # carId -> (n, deadline)
        self.broadcasts = []
        self.push_count = 0

    def tick(self, now):
        expired = [cid for cid, (_, deadline) in self.claims.items() if now >= deadline]
        for cid in expired:
            del self.claims[cid]
        if expired:
            self._try_close()

    def request(self, car_id, x, n, now):
        """返回 ('ack', x, n) 或 ('no', x, n)。"""
        if x != self.version_x:
            return ("no", self.version_x, self.next_n - 1)

        if not self.batch_open:
            self.batch_open = True
            self.next_n = 1
            self.merged = 0

        if n != self.next_n or len(self.claims) >= self.MAX_CLAIMS or car_id in self.claims:
            return ("no", self.version_x, self.next_n - 1)

        self.claims[car_id] = (n, now + self.CLAIM_TIMEOUT)
        self.next_n = n + 1
        return ("ack", self.version_x, n)

    def push(self, car_id, points, now):
        if car_id not in self.claims:
            return False
        del self.claims[car_id]
        self.push_count += 1
        self.merged += len(points)
        self._try_close()
        return True

    def _try_close(self):
        if not self.batch_open or self.claims:
            return
        self.batch_open = False
        if self.merged <= 0:
            self.next_n = 1
            return
        self.version_x += 1
        self.next_n = 1
        self.merged = 0
        self.broadcasts.append(self.version_x)


def _drive(machines, arbiter, dirty, pushed, steps=3000, step=0.05, tag=None):
    """跑一次多车仿真。请求、回应、push 都在同一帧内按"同一批"顺序处理。"""
    now = 0.0
    for _ in range(steps):
        now += step
        arbiter.tick(now)

        # 1) 各车决定要不要申领（同一帧内，互相不知道对方发了什么）
        pending = []
        for index, machine in enumerate(machines):
            n = machine.tick(now, want_claim=dirty[index])
            if n is not None:
                pending.append((index, machine, n))

        # 2) 请求一起到达服务器，ack/no 立刻回来
        to_push = []
        for index, machine, n in pending:
            car_id = tag(index)
            kind, x, value = arbiter.request(car_id, machine.x, n, now)
            if kind == "ack":
                machine.on_ack(x, value, now)
                to_push.append((index, machine, car_id))
            else:
                machine.on_no(x, value, now)

        # 3) 拿到 ack 的车立刻 push（push 都在回应之后）
        for index, machine, car_id in to_push:
            arbiter.push(car_id, [(index, index)], now)
            pushed[index] += 1
            dirty[index] = False

        # 4) 广播送达所有人
        while arbiter.broadcasts:
            version_x = arbiter.broadcasts.pop(0)
            for machine in machines:
                machine.on_meta(version_x, now)

    return now


class TestAgainstArbiter(unittest.TestCase):
    def test_three_cars_all_push_once(self):
        arbiter = FakeArbiter(version_x=1)
        machines = [ClaimMachine(version=1, rng=random.Random(seed)) for seed in (1, 2, 3)]
        dirty = [True, True, True]
        pushed = [0, 0, 0]

        _drive(machines, arbiter, dirty, pushed, tag=lambda i: "car%02d" % (i + 1))

        self.assertEqual(pushed, [1, 1, 1], "三台车都应当完成恰好一次 ack → push")
        self.assertEqual(arbiter.push_count, 3)
        for machine in machines:
            self.assertEqual(machine.x, arbiter.version_x, "车端大版本应当追上服务器")
            self.assertEqual(machine.srv_n, 0)
            self.assertFalse(machine.pending)
            self.assertEqual(machine.attempt, 0)

    def test_stale_version_self_heals(self):
        """车端 x 比服务器新（版本回退场景）：必须靠 no.x 自愈，不能死锁。"""
        arbiter = FakeArbiter(version_x=1)
        machine = ClaimMachine(version=9, backoff=(0.2,), jitter=0.0)
        dirty = [True]
        pushed = [0]

        _drive([machine], arbiter, dirty, pushed, tag=lambda i: "car01")

        self.assertEqual(pushed, [1])
        self.assertEqual(arbiter.push_count, 1)
        self.assertEqual(machine.x, arbiter.version_x)

    def test_claim_timeout_does_not_block_others(self):
        """一台车拿了 ack 却不 push：5 秒后服务器作废它，其他车还能继续。"""
        arbiter = FakeArbiter(version_x=1)
        machine = ClaimMachine(version=1, backoff=(0.2,), jitter=0.0)

        # 先让一台"哑巴车"占住 1.1
        kind, x, n = arbiter.request("dumb", 1, 1, 0.0)
        self.assertEqual(kind, "ack")

        dirty = [True]
        pushed = [0]
        _drive([machine], arbiter, dirty, pushed, steps=400, tag=lambda i: "car01")

        self.assertEqual(pushed, [1], "别人超时之后，这台车应当补上")
        self.assertEqual(machine.x, arbiter.version_x)


if __name__ == "__main__":
    unittest.main()
