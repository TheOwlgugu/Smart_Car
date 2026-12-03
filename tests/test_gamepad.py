# -*- coding: utf-8 -*-
"""driver/gamepad.py 与 teleop 的摇杆映射：纯逻辑，不需要插手柄。"""
import struct
import unittest

from driver import car_base
from driver import gamepad as gp
from tools import teleop
from tools.teleop import command_from

CAPS_MEC = car_base.Capabilities(True, True, 0.0, 1.0, 2.0)
CAPS_AKM = car_base.Capabilities(False, False, 0.35, 0.5, 1.0)


def sticks(lx=0.0, ly=0.0, rx=0.0, ry=0.0):
    return gp.Sticks(lx=lx, ly=ly, rx=rx, ry=ry, lt=0.0, rt=0.0)


def event(kind, number, value):
    return struct.pack("IhBB", 0, value, kind, number)


class TestParseEvents(unittest.TestCase):
    def test_single_axis(self):
        events, rest = gp.parse_events(event(gp.JS_EVENT_AXIS, 1, -32767))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0], (gp.JS_EVENT_AXIS, 1, -32767))
        self.assertEqual(rest, b"")

    def test_two_events_in_one_chunk(self):
        chunk = event(gp.JS_EVENT_AXIS, 0, 100) + event(gp.JS_EVENT_BUTTON, 5, 1)
        events, rest = gp.parse_events(chunk)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1], (gp.JS_EVENT_BUTTON, 5, 1))
        self.assertEqual(rest, b"")

    def test_half_event_is_kept(self):
        chunk = event(gp.JS_EVENT_AXIS, 0, 7)
        events, rest = gp.parse_events(chunk[:5])
        self.assertEqual(events, [])
        self.assertEqual(rest, chunk[:5])

    def test_init_flag_is_stripped(self):
        events, _ = gp.parse_events(event(gp.JS_EVENT_AXIS | gp.JS_EVENT_INIT, 2, 5))
        self.assertEqual(events[0][0], gp.JS_EVENT_AXIS)


class TestState(unittest.TestCase):
    def test_axes_and_buttons(self):
        state = gp.GamepadState()
        state.apply((gp.JS_EVENT_AXIS, gp.AXIS_LY, -32767))
        state.apply((gp.JS_EVENT_BUTTON, gp.BUTTON_RB, 1))
        self.assertAlmostEqual(state.sticks().ly, -1.0)
        self.assertTrue(state.pressed(gp.BUTTON_RB))
        self.assertFalse(state.pressed(gp.BUTTON_LB))

    def test_custom_axis_map(self):
        # 第三方手柄：右摇杆 X 在 2 号轴，不是标准的 3
        state = gp.GamepadState()
        state.apply((gp.JS_EVENT_AXIS, 2, 32767))
        self.assertAlmostEqual(state.sticks((0, 1, 2, 3)).rx, 1.0)
        self.assertAlmostEqual(state.sticks((0, 1, 3, 4)).rx, 0.0)

    def test_button_beyond_legacy_table(self):
        # 实测一款手柄的 RB 是 11 号键；老的表只有 0..10，会把事件丢掉
        state = gp.GamepadState()
        state.apply((gp.JS_EVENT_BUTTON, 11, 1))
        self.assertTrue(state.pressed(11))

    def test_button_release(self):
        state = gp.GamepadState()
        state.apply((gp.JS_EVENT_BUTTON, gp.BUTTON_RB, 1))
        state.apply((gp.JS_EVENT_BUTTON, gp.BUTTON_RB, 0))
        self.assertFalse(state.pressed(gp.BUTTON_RB))

    def test_out_of_range_index_is_ignored(self):
        state = gp.GamepadState()
        state.apply((gp.JS_EVENT_AXIS, 999, 100))
        state.apply((gp.JS_EVENT_BUTTON, 999, 1))
        self.assertFalse(state.pressed(999))
        self.assertEqual(state.axis(999), 0)


class TestSticksToTwist(unittest.TestCase):
    def test_forward_when_stick_up(self):
        # 摇杆 Y 向上是负值
        vx, wz = gp.sticks_to_twist(sticks(ly=-1.0), 0.5, 1.0)
        self.assertAlmostEqual(vx, 0.5)
        self.assertAlmostEqual(wz, 0.0)

    def test_reverse_when_stick_down(self):
        vx, _ = gp.sticks_to_twist(sticks(ly=1.0), 0.5, 1.0)
        self.assertAlmostEqual(vx, -0.5)

    def test_right_stick_right_is_clockwise(self):
        # 右摇杆向右 = 顺时针 = 负的 yaw rate
        _, wz = gp.sticks_to_twist(sticks(rx=1.0), 0.5, 1.0)
        self.assertAlmostEqual(wz, -1.0)

    def test_deadzone_drops_small_values(self):
        vx, wz = gp.sticks_to_twist(sticks(ly=-0.1, rx=0.1), 0.5, 1.0, deadzone=0.15)
        self.assertEqual((vx, wz), (0.0, 0.0))

    def test_deadzone_rescales_outside(self):
        # 刚好在死区边缘之上只给一点点速度，不是直接跳到 0.15*max
        vx, _ = gp.sticks_to_twist(sticks(ly=-0.16), 1.0, 1.0, deadzone=0.15)
        self.assertGreater(vx, 0.0)
        self.assertLess(vx, 0.05)


class TestParseAxes(unittest.TestCase):
    def test_none_gives_default(self):
        self.assertEqual(teleop.parse_axes(None), gp.DEFAULT_AXES)

    def test_comma_string(self):
        self.assertEqual(teleop.parse_axes("0,1,2,3"), (0, 1, 2, 3))

    def test_list_from_config(self):
        self.assertEqual(teleop.parse_axes([0, 1, 2, 3]), (0, 1, 2, 3))

    def test_spaces_are_tolerated(self):
        self.assertEqual(teleop.parse_axes(" 0, 1, 2 ,3 "), (0, 1, 2, 3))

    def test_bad_input_falls_back(self):
        for bad in ("0,1,2", "a,b,c,d", "", [0, 1], None):
            self.assertEqual(teleop.parse_axes(bad), gp.DEFAULT_AXES, repr(bad))


class TestCommandFrom(unittest.TestCase):
    def test_deadman_released_means_stop(self):
        got = command_from(sticks(ly=-1.0, rx=1.0), False, False,
                           0.5, 1.0, 0.15, CAPS_AKM)
        self.assertEqual(got, (0.0, 0.0, 0.0))

    def test_deadman_held_passes_through(self):
        vx, vy, wz = command_from(sticks(ly=-1.0, rx=1.0), True, False,
                                  0.5, 1.0, 0.15, CAPS_AKM)
        self.assertAlmostEqual(vx, 0.5)
        self.assertAlmostEqual(wz, -1.0)
        self.assertEqual(vy, 0.0, "阿克曼不许横移")

    def test_slow_button_halves_speed(self):
        vx, _, wz = command_from(sticks(ly=-1.0, rx=1.0), True, True,
                                 0.5, 1.0, 0.15, CAPS_AKM)
        self.assertAlmostEqual(vx, 0.25)
        self.assertAlmostEqual(wz, -0.5)

    def test_holonomic_car_gets_lateral(self):
        vx, vy, wz = command_from(sticks(lx=1.0), True, False,
                                  0.5, 1.0, 0.15, CAPS_MEC)
        self.assertAlmostEqual(vy, 0.5)
        self.assertEqual(vx, 0.0)

    def test_slow_factor_is_configurable(self):
        vx, _, _ = command_from(sticks(ly=-1.0), True, True,
                                1.0, 1.0, 0.15, CAPS_AKM, slow_factor=0.2)
        self.assertAlmostEqual(vx, 0.2)


if __name__ == "__main__":
    unittest.main()
