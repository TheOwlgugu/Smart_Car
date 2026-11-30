# -*- coding: utf-8 -*-
"""app/round_state.py 的单测。"""
import unittest

from app import round_state as rs


class TestInitial(unittest.TestCase):
    def test_starts_idle_without_snapshot(self):
        state = rs.RoundState()
        self.assertTrue(state.idle)
        self.assertFalse(state.has_snapshot)
        self.assertFalse(state.degraded)
        self.assertFalse(state.can_claim)
        self.assertEqual(state.round_index, 0)


class TestCommands(unittest.TestCase):
    def test_start_then_pause_then_resume_then_end(self):
        state = rs.RoundState()
        self.assertTrue(state.on_command("Start"))
        self.assertTrue(state.running)
        self.assertTrue(state.on_command("P"))
        self.assertTrue(state.paused)
        self.assertTrue(state.on_command("R"))
        self.assertTrue(state.running)
        self.assertTrue(state.on_command("End"))
        self.assertTrue(state.idle)

    def test_start_is_idempotent(self):
        state = rs.RoundState()
        self.assertTrue(state.on_start())
        self.assertFalse(state.on_start())
        self.assertEqual(state.round_index, 1)

    def test_pause_is_idempotent(self):
        state = rs.RoundState()
        state.on_start()
        self.assertTrue(state.on_pause())
        self.assertFalse(state.on_pause())
        self.assertTrue(state.paused)

    def test_resume_is_idempotent(self):
        state = rs.RoundState()
        state.on_start()
        self.assertFalse(state.on_resume())   # 已经在跑
        self.assertTrue(state.running)

    def test_end_is_idempotent(self):
        state = rs.RoundState()
        self.assertFalse(state.on_end())      # 本来就 idle
        state.on_start()
        self.assertTrue(state.on_end())

    def test_pause_from_idle_is_ignored(self):
        state = rs.RoundState()
        self.assertFalse(state.on_pause())
        self.assertTrue(state.idle)

    def test_resume_from_idle_is_ignored(self):
        state = rs.RoundState()
        self.assertFalse(state.on_resume())
        self.assertTrue(state.idle)

    def test_unknown_command_ignored(self):
        state = rs.RoundState()
        self.assertFalse(state.on_command("Hello"))
        self.assertTrue(state.idle)

    def test_round_counter_increments_per_round(self):
        state = rs.RoundState()
        state.on_start()
        state.on_end()
        state.on_start()
        self.assertEqual(state.round_index, 2)

    def test_start_from_paused_keeps_round(self):
        state = rs.RoundState()
        state.on_start()
        state.on_pause()
        state.on_start()          # 直接 Start 也能回到 Running
        self.assertTrue(state.running)
        self.assertEqual(state.round_index, 1)


class TestSnapshot(unittest.TestCase):
    def test_degraded_when_running_without_map(self):
        state = rs.RoundState()
        state.on_start()
        self.assertTrue(state.degraded)
        self.assertFalse(state.can_claim)

    def test_degraded_until_meta_arrives(self):
        state = rs.RoundState()
        state.on_start()
        state.mark_map_ready(terrain_changed=True)
        self.assertTrue(state.degraded, "只有图没有点，仍然不能跑")
        state.mark_meta_ready()
        self.assertFalse(state.degraded)
        self.assertTrue(state.can_claim)

    def test_paused_is_not_degraded(self):
        state = rs.RoundState()
        state.on_start()
        state.on_pause()
        self.assertFalse(state.degraded)
        self.assertFalse(state.can_claim)

    def test_map_change_invalidates_meta(self):
        state = rs.RoundState()
        state.mark_map_ready(terrain_changed=True)
        state.mark_meta_ready()
        self.assertTrue(state.has_snapshot)
        state.mark_map_ready(terrain_changed=True)   # 换图
        self.assertFalse(state.has_snapshot, "换图后必须等新的 meta")

    def test_map_resend_keeps_meta(self):
        state = rs.RoundState()
        state.mark_map_ready(terrain_changed=True)
        state.mark_meta_ready()
        state.mark_map_ready(terrain_changed=False)  # 重发/重连补发
        self.assertTrue(state.has_snapshot)

    def test_reset_snapshot_after_disconnect(self):
        state = rs.RoundState()
        state.mark_map_ready(terrain_changed=True)
        state.mark_meta_ready()
        state.reset_snapshot()
        self.assertFalse(state.has_snapshot)

    def test_can_claim_requires_running(self):
        state = rs.RoundState()
        state.mark_map_ready(terrain_changed=True)
        state.mark_meta_ready()
        self.assertFalse(state.can_claim, "idle 时不该申领")
        state.on_start()
        self.assertTrue(state.can_claim)

    def test_snapshot_text(self):
        state = rs.RoundState()
        state.on_start()
        self.assertIn("state=running", state.snapshot())


if __name__ == "__main__":
    unittest.main()
