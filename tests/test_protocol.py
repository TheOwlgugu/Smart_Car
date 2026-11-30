# -*- coding: utf-8 -*-
"""driver/protocol.py 的单测。零依赖，python -m unittest 直接跑。

黄金帧来自 Unity 的 Assets/Editor/MapSchemaCheck.cs 实际输出
（工程根目录的 MapSchemaCheck.frames.jsonl），保证两端逐字节对得上。
"""
import unittest

from driver import protocol


# Unity 端实际写出的三帧（MapSchemaCheck.frames.jsonl 原文）
GOLDEN_MAP = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
GOLDEN_META = ('{"cmd":"meta","Version":"1.0","Points":['
               '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1},{"X":1,"Y":1,"type":2}]}')
GOLDEN_META_UNSET = ('{"cmd":"meta","Version":"1.0","Points":['
                     '{"X":-1,"Y":-1,"type":0},{"X":3,"Y":3,"type":1}]}')


class TestDecodeFrame(unittest.TestCase):
    def test_empty(self):
        for text in ("", None):
            self.assertEqual(protocol.decode_frame(text).kind, protocol.KIND_EMPTY)

    def test_command_start(self):
        frame = protocol.decode_frame("Start")
        self.assertEqual(frame.kind, protocol.KIND_CMD)
        self.assertEqual(frame.cmd, "Start")

    def test_command_p_r_end(self):
        self.assertEqual(protocol.decode_frame("P").cmd, "P")
        self.assertEqual(protocol.decode_frame("R").cmd, "R")
        self.assertEqual(protocol.decode_frame("End").cmd, "End")

    def test_command_case_insensitive(self):
        for text in ("start", "START", "Start", " start ", "sTaRt"):
            self.assertEqual(protocol.decode_frame(text).cmd, "Start", text)

    def test_unknown_command(self):
        frame = protocol.decode_frame("Stop")
        self.assertEqual(frame.kind, protocol.KIND_BAD)
        self.assertIn("unknown command", frame.detail)

    def test_json_map(self):
        frame = protocol.decode_frame(GOLDEN_MAP)
        self.assertEqual(frame.kind, protocol.KIND_JSON)
        self.assertEqual(frame.cmd, "map")
        self.assertEqual(frame.data["Width"], 3)

    def test_json_meta(self):
        frame = protocol.decode_frame(GOLDEN_META)
        self.assertEqual(frame.kind, protocol.KIND_JSON)
        self.assertEqual(frame.cmd, "meta")

    def test_ack_no_are_json(self):
        ack = protocol.decode_frame('{"cmd":"ack","x":1,"n":1}')
        self.assertEqual((ack.kind, ack.cmd), (protocol.KIND_JSON, "ack"))
        no = protocol.decode_frame('{"cmd":"no","x":1,"n":3}')
        self.assertEqual((no.kind, no.cmd), (protocol.KIND_JSON, "no"))

    def test_bad_json(self):
        frame = protocol.decode_frame('{"cmd":')
        self.assertEqual(frame.kind, protocol.KIND_BAD)
        self.assertIn("bad json", frame.detail)

    def test_json_array_is_bad(self):
        self.assertEqual(protocol.decode_frame("[1,2,3]").kind, protocol.KIND_BAD)

    def test_missing_cmd(self):
        self.assertEqual(protocol.decode_frame('{"x":1}').kind, protocol.KIND_BAD)

    def test_non_string_input(self):
        self.assertEqual(protocol.decode_frame(123).kind, protocol.KIND_EMPTY)

    def test_never_raises(self):
        # 任何垃圾输入都不应该抛异常，最差只是 KIND_BAD
        for text in ("{", "}", "{{}", "null", '"str"', "{}", "{\"cmd\":null}", "\x00"):
            protocol.decode_frame(text)


class TestEncode(unittest.TestCase):
    def test_hello(self):
        self.assertEqual(protocol.encode_hello("car01"),
                         '{"cmd":"hello","carId":"car01"}')

    def test_req(self):
        self.assertEqual(protocol.encode_req(2, 3), '{"cmd":"req","x":2,"n":3}')

    def test_push_forces_type2(self):
        text = protocol.encode_push([(1, 2)])
        self.assertEqual(text, '{"cmd":"push","Points":[{"X":1,"Y":2,"type":2}]}')

    def test_push_accepts_dicts(self):
        text = protocol.encode_push([{"X": 4, "Y": 5}])
        self.assertEqual(text, '{"cmd":"push","Points":[{"X":4,"Y":5,"type":2}]}')

    def test_push_empty(self):
        self.assertEqual(protocol.encode_push([]), '{"cmd":"push","Points":[]}')

    def test_encoded_frames_round_trip(self):
        for text in (protocol.encode_hello("car07"),
                     protocol.encode_req(1, 1),
                     protocol.encode_push([(0, 0)])):
            self.assertEqual(protocol.decode_frame(text).kind, protocol.KIND_JSON)


class TestVersion(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(protocol.parse_version("3.7"), (3, 7))
        self.assertEqual(protocol.parse_version("1.0"), (1, 0))

    def test_no_minor(self):
        self.assertEqual(protocol.parse_version("12"), (12, 0))

    def test_garbage_falls_back_to_1_0(self):
        for text in ("", "abc", None, "x.y", ".", "-1.0"):
            self.assertEqual(protocol.parse_version(text), (1, 0), text)

    def test_large_major(self):
        # "1.10" 必须 > "1.9"，所以不能按字符串比
        self.assertEqual(protocol.parse_version("1.10"), (1, 10))
        self.assertGreater(protocol.parse_version("12.3")[0],
                           protocol.parse_version("9.9")[0])

    def test_format(self):
        self.assertEqual(protocol.format_version(3, 0), "3.0")


class TestParseMap(unittest.TestCase):
    def test_golden(self):
        width, height, cells = protocol.parse_map(protocol.decode_frame(GOLDEN_MAP).data)
        self.assertEqual((width, height), (3, 3))
        self.assertEqual(cells, [19, 27, 25, 23, 31, 29, 22, 30, 28])
        self.assertTrue(all(protocol.is_road(c) for c in cells))

    def test_corner_direction_bits(self):
        _, _, cells = protocol.parse_map(protocol.decode_frame(GOLDEN_MAP).data)
        sw = cells[0]            # (0,0) 西南角：N+E+R = 19
        self.assertEqual(sw, 16 + 1 + 2)
        self.assertFalse(protocol.has_direction(sw, 4))   # S
        self.assertFalse(protocol.has_direction(sw, 8))   # W

    def test_wrong_length_rejected(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 3, "Height": 3, "Cells": [19, 27, 25]})

    def test_missing_fields(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Height": 3, "Cells": []})
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 3, "Height": 3})

    def test_size_out_of_range(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 0, "Height": 3, "Cells": []})
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 201, "Height": 3, "Cells": []})

    def test_non_int_cell(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 1, "Height": 1, "Cells": ["19"]})
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 1, "Height": 1, "Cells": [True]})
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 1, "Height": 1, "Cells": [None]})

    def test_negative_cell(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_map({"Width": 1, "Height": 1, "Cells": [-1]})

    def test_unknown_high_bits_are_masked(self):
        _, _, cells = protocol.parse_map({"Width": 1, "Height": 1, "Cells": [19 | 512]})
        self.assertEqual(cells, [19])

    def test_float_that_is_int_is_accepted(self):
        _, _, cells = protocol.parse_map({"Width": 1, "Height": 1, "Cells": [19.0]})
        self.assertEqual(cells, [19])


class TestParseMeta(unittest.TestCase):
    def test_golden(self):
        version, points = protocol.parse_meta(protocol.decode_frame(GOLDEN_META).data)
        self.assertEqual(version, "1.0")
        self.assertEqual(points, [(0, 0, 0), (2, 2, 1), (1, 1, 2)])

    def test_placeholder_coords_are_kept(self):
        # 图外占位坐标不能被这里吃掉，上层要靠它判断"未设置"
        version, points = protocol.parse_meta(
            protocol.decode_frame(GOLDEN_META_UNSET).data)
        self.assertEqual(points, [(-1, -1, 0), (3, 3, 1)])

    def test_unknown_type_dropped(self):
        data = {"Version": "2.0", "Points": [
            {"X": 1, "Y": 1, "type": 9},
            {"X": 2, "Y": 2, "type": 2},
        ]}
        version, points = protocol.parse_meta(data)
        self.assertEqual(version, "2.0")
        self.assertEqual(points, [(2, 2, 2)])

    def test_malformed_point_dropped(self):
        data = {"Version": "1.0", "Points": [
            {"X": "1", "Y": 1, "type": 2},   # 字符串坐标
            {"X": 1, "type": 2},             # 缺 Y
            "junk",                          # 不是 dict
            None,
            {"X": 3, "Y": 4, "type": 2},
        ]}
        _, points = protocol.parse_meta(data)
        self.assertEqual(points, [(3, 4, 2)])

    def test_missing_points_rejected(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_meta({"Version": "1.0"})

    def test_missing_version_defaults(self):
        version, points = protocol.parse_meta({"Points": []})
        self.assertEqual(version, "1.0")
        self.assertEqual(points, [])

    def test_empty_points_ok(self):
        version, points = protocol.parse_meta({"Version": "5.0", "Points": []})
        self.assertEqual((version, points), ("5.0", []))


class TestParseClaim(unittest.TestCase):
    def test_ack(self):
        self.assertEqual(protocol.parse_claim({"cmd": "ack", "x": 2, "n": 3}), (2, 3))

    def test_no(self):
        self.assertEqual(protocol.parse_claim({"cmd": "no", "x": 1, "n": 0}), (1, 0))

    def test_missing_fields(self):
        with self.assertRaises(protocol.FrameError):
            protocol.parse_claim({"cmd": "ack", "x": 1})


if __name__ == "__main__":
    unittest.main()
