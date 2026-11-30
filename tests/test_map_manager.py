# -*- coding: utf-8 -*-
"""app/map_manager.py 的单测。

3×3 全道路的黄金数据来自 map-schema-v1.md §2.2 / §3，
和 Unity 的 demo.json 与 MapSchemaCheck 用的是同一份。
"""
import unittest

from app.map_manager import MapGrid
from driver import protocol

# map-schema §3 的黄金掩码
GOLDEN_CELLS = [19, 27, 25, 23, 31, 29, 22, 30, 28]

# map-schema §2.2 的 demo.json 原文（Cells 部分）
GOLDEN_READABLE = [
    {"X": 0, "Y": 0, "N": True, "E": True, "S": False, "W": False, "R": True},
    {"X": 1, "Y": 0, "N": True, "E": True, "S": False, "W": True, "R": True},
    {"X": 2, "Y": 0, "N": True, "E": False, "S": False, "W": True, "R": True},
    {"X": 0, "Y": 1, "N": True, "E": True, "S": True, "W": False, "R": True},
    {"X": 1, "Y": 1, "N": True, "E": True, "S": True, "W": True, "R": True},
    {"X": 2, "Y": 1, "N": True, "E": False, "S": True, "W": True, "R": True},
    {"X": 0, "Y": 2, "N": False, "E": True, "S": True, "W": False, "R": True},
    {"X": 1, "Y": 2, "N": False, "E": True, "S": True, "W": True, "R": True},
    {"X": 2, "Y": 2, "N": False, "E": False, "S": True, "W": True, "R": True},
]

# 3×3 但中间一格是墙
HOLE_CELLS = [19, 27, 25, 23, 0, 29, 22, 30, 28]


def build(cells=GOLDEN_CELLS, width=3, height=3):
    grid = MapGrid()
    grid.load_map(width, height, cells)
    return grid


class TestTerrain(unittest.TestCase):
    def test_fresh_grid(self):
        grid = MapGrid()
        self.assertFalse(grid.ready)
        self.assertEqual(grid.map_id(), "")
        self.assertFalse(grid.passable(0, 0))

    def test_load_golden(self):
        grid = build()
        self.assertTrue(grid.ready)
        self.assertEqual((grid.width, grid.height), (3, 3))
        self.assertTrue(grid.is_road(0, 0))
        self.assertTrue(grid.is_road(2, 2))

    def test_out_of_bounds_is_not_passable(self):
        grid = build()
        for point in ((-1, 0), (0, -1), (3, 0), (0, 3)):
            self.assertFalse(grid.passable(*point), point)
            self.assertEqual(grid.state(*point), 0)

    def test_wall_cell(self):
        grid = build(HOLE_CELLS)
        self.assertFalse(grid.is_road(1, 1))
        self.assertFalse(grid.passable(1, 1))
        self.assertEqual(grid.state(1, 1), 0)

    def test_map_id_is_stable_and_sized(self):
        first = build().map_id()
        second = build().map_id()
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("3x3-"))
        self.assertEqual(len(first), len("3x3-") + 8)

    def test_map_id_differs_when_terrain_differs(self):
        self.assertNotEqual(build().map_id(), build(HOLE_CELLS).map_id())

    def test_reload_same_map_keeps_points(self):
        grid = build()
        grid.add_obstacle(1, 0)
        self.assertFalse(grid.load_map(3, 3, GOLDEN_CELLS), "同一张图不应报告 changed")
        self.assertEqual(grid.local_obstacles, frozenset([(1, 0)]))

    def test_reload_different_map_clears_points(self):
        grid = build()
        grid.add_obstacle(1, 0)
        grid.apply_points("2.0", [(0, 0, 0), (2, 2, 1), (2, 0, 2)])
        self.assertTrue(grid.load_map(3, 3, HOLE_CELLS), "换了地形应当报告 changed")
        self.assertEqual(grid.local_obstacles, frozenset())
        self.assertEqual(grid.server_obstacles, frozenset())
        self.assertIsNone(grid.start)
        self.assertIsNone(grid.goal)
        self.assertEqual(grid.version, "1.0")


class TestReadableExport(unittest.TestCase):
    def test_cells_match_unity_demo(self):
        grid = build()
        cells = grid.to_terrain_dict()["Cells"]
        self.assertEqual(cells, GOLDEN_READABLE)

    def test_header(self):
        data = build().to_terrain_dict()
        self.assertEqual(data["Width"], 3)
        self.assertEqual(data["Height"], 3)
        self.assertTrue(data["MapId"].startswith("3x3-"))
        self.assertEqual(len(data["Cells"]), 9)

    def test_wall_cell_has_no_directions(self):
        grid = build(HOLE_CELLS)
        center = grid.to_terrain_dict()["Cells"][4]
        self.assertEqual(center, {"X": 1, "Y": 1, "N": False, "E": False,
                                  "S": False, "W": False, "R": False})


class TestPoints(unittest.TestCase):
    def test_apply_points_sets_header_fields(self):
        grid = build()
        added, start_changed, goal_changed = grid.apply_points(
            "2.0", [(0, 0, 0), (2, 2, 1), (1, 1, 2)])
        self.assertEqual(grid.version, "2.0")
        self.assertEqual(grid.start, (0, 0))
        self.assertEqual(grid.goal, (2, 2))
        self.assertEqual(grid.server_obstacles, frozenset([(1, 1)]))
        self.assertEqual(added, 1)
        self.assertTrue(start_changed)
        self.assertTrue(goal_changed)

    def test_placeholder_start_goal_mean_unset(self):
        grid = build()
        grid.apply_points("1.0", [(-1, -1, 0), (3, 3, 1)])
        self.assertIsNone(grid.start)
        self.assertIsNone(grid.goal)

    def test_out_of_bounds_obstacle_dropped(self):
        grid = build()
        grid.apply_points("1.0", [(9, 9, 2), (1, 1, 2)])
        self.assertEqual(grid.server_obstacles, frozenset([(1, 1)]))

    def test_points_are_replaced_not_merged(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2)])
        grid.apply_points("2.0", [(0, 1, 2)])
        self.assertEqual(grid.server_obstacles, frozenset([(0, 1)]),
                         "meta 是权威快照，应当整体替换")

    def test_duplicate_points_collapse(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2), (1, 1, 2)])
        self.assertEqual(grid.server_obstacles, frozenset([(1, 1)]))

    def test_start_is_first_in_bounds(self):
        grid = build()
        grid.apply_points("1.0", [(-1, -1, 0), (2, 1, 0)])
        self.assertEqual(grid.start, (2, 1))

    def test_add_obstacle(self):
        grid = build()
        self.assertTrue(grid.add_obstacle(1, 0))
        self.assertFalse(grid.add_obstacle(1, 0), "重复登记应当返回 False")
        self.assertEqual(grid.local_obstacles, frozenset([(1, 0)]))

    def test_add_obstacle_out_of_bounds(self):
        grid = build()
        self.assertFalse(grid.add_obstacle(3, 0))
        self.assertFalse(grid.add_obstacle(-1, 0))

    def test_add_obstacle_dedupes_against_server(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2)])
        self.assertFalse(grid.add_obstacle(1, 1))
        self.assertEqual(grid.local_obstacles, frozenset())

    def test_dirty_tracks_unsynced_points(self):
        grid = build()
        self.assertFalse(grid.dirty)
        grid.add_obstacle(1, 0)
        self.assertTrue(grid.dirty)
        self.assertEqual(grid.unsynced, frozenset([(1, 0)]))

        # 服务器广播里出现了这个点 → 已同步
        grid.apply_points("2.0", [(1, 0, 2)])
        self.assertFalse(grid.dirty)
        self.assertEqual(grid.unsynced, frozenset())

    def test_dirty_stays_true_when_push_was_dropped(self):
        """push 被服务器静默丢弃时，本地障碍必须还欠着 —— 下一轮自动重试。"""
        grid = build()
        grid.add_obstacle(1, 0)
        # 服务器广播里没有我的点（说明没并进去）
        grid.apply_points("2.0", [])
        self.assertTrue(grid.dirty)

    def test_clear_round_keeps_server_points(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2)])
        grid.add_obstacle(0, 0)
        grid.clear_round()
        self.assertEqual(grid.local_obstacles, frozenset())
        self.assertEqual(grid.server_obstacles, frozenset([(1, 1)]))

    def test_union_of_server_and_local(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2)])
        grid.add_obstacle(0, 2)
        self.assertEqual(grid.obstacles(), [(1, 1), (0, 2)])


class TestState(unittest.TestCase):
    def test_state_codes(self):
        grid = build(HOLE_CELLS)
        self.assertEqual(grid.state(0, 0), 1)
        self.assertEqual(grid.state(1, 1), 0)

    def test_obstacle_overrides_road(self):
        grid = build()
        grid.add_obstacle(1, 1)
        self.assertEqual(grid.state(1, 1), 2)
        self.assertFalse(grid.passable(1, 1))

    def test_obstacle_over_wall_still_reports_obstacle(self):
        grid = build(HOLE_CELLS)
        grid.add_obstacle(1, 1)          # 本来就是个墙
        self.assertEqual(grid.state(1, 1), 2)
        self.assertFalse(grid.passable(1, 1))


class TestTmap(unittest.TestCase):
    def test_same_shape_as_terrain(self):
        grid = build()
        tmap = grid.to_tmap_dict()
        terrain = grid.to_terrain_dict()
        self.assertEqual(sorted(tmap.keys()), sorted(terrain.keys()))
        self.assertEqual(tmap["MapId"], grid.map_id())
        self.assertEqual((tmap["Width"], tmap["Height"]), (3, 3))
        self.assertEqual(len(tmap["Cells"]), 9)
        self.assertEqual(sorted(tmap["Cells"][0].keys()),
                         ["E", "N", "R", "S", "W", "X", "Y"])

    def test_without_obstacles_equals_terrain(self):
        grid = build()
        self.assertEqual(grid.to_tmap_dict(), grid.to_terrain_dict())

    def test_obstacle_becomes_wall(self):
        grid = build()
        grid.add_obstacle(1, 1)
        cells = grid.to_tmap_dict()["Cells"]
        center = cells[1 * 3 + 1]
        self.assertEqual(center, {"X": 1, "Y": 1, "N": False, "E": False,
                                  "S": False, "W": False, "R": False})

    def test_neighbour_direction_points_at_wall(self):
        grid = build()
        grid.add_obstacle(1, 1)
        cells = grid.to_tmap_dict()["Cells"]
        center = cells[1 * 3 + 1]
        left = cells[1 * 3 + 0]      # (0,1) 的东边是障碍
        up = cells[2 * 3 + 1]        # (1,2) 的南边是障碍
        self.assertFalse(left["E"])
        self.assertFalse(up["S"])
        self.assertTrue(center is not None)
        # 但 (0,1) 本身还是路
        self.assertTrue(left["R"])

    def test_terrain_keeps_obstacle_cell_as_road(self):
        grid = build()
        grid.add_obstacle(1, 1)
        self.assertTrue(grid.to_terrain_dict()["Cells"][4]["R"],
                        "Map.json 是原始地形，不该被障碍影响")

    def test_obstacle_count_matches_blocked_cells(self):
        grid = build()
        grid.apply_points("1.0", [(1, 1, 2)])
        grid.add_obstacle(0, 2)
        tmap_cells = grid.to_tmap_dict()["Cells"]
        terrain_cells = grid.to_terrain_dict()["Cells"]
        blocked = sum(1 for a, b in zip(tmap_cells, terrain_cells)
                      if a["R"] != b["R"])
        self.assertEqual(blocked, 2)

    def test_cells_index_matches_y_times_w_plus_x(self):
        grid = build(HOLE_CELLS)
        cells = grid.to_tmap_dict()["Cells"]
        self.assertFalse(cells[1 * 3 + 1]["R"], "(1,1) 是墙")
        self.assertTrue(cells[0]["R"])

    def test_push_points_sorted(self):
        grid = build()
        grid.apply_points("1.0", [(2, 2, 2), (0, 1, 2)])
        grid.add_obstacle(1, 0)
        self.assertEqual(grid.to_push_points(), [(1, 0), (0, 1), (2, 2)])


class TestIntegration(unittest.TestCase):
    def test_full_frame_cycle(self):
        """map 帧 → meta 帧 → 本车发现障碍 → push 载荷。"""
        map_frame = protocol.decode_frame(
            '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}')
        meta_frame = protocol.decode_frame(
            '{"cmd":"meta","Version":"1.0","Points":['
            '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1}]}')

        grid = MapGrid()
        width, height, cells = protocol.parse_map(map_frame.data)
        grid.load_map(width, height, cells)

        version, points = protocol.parse_meta(meta_frame.data)
        grid.apply_points(version, points)

        self.assertTrue(grid.ready)
        self.assertEqual((grid.start, grid.goal), ((0, 0), (2, 2)))
        self.assertFalse(grid.dirty)

        grid.add_obstacle(1, 1)
        self.assertTrue(grid.dirty)
        self.assertEqual(protocol.encode_push(grid.to_push_points()),
                         '{"cmd":"push","Points":[{"X":1,"Y":1,"type":2}]}')

    def test_snapshot_text(self):
        grid = build()
        self.assertIn("3x3-", grid.snapshot())
        self.assertIn("road=9", grid.snapshot())


if __name__ == "__main__":
    unittest.main()
