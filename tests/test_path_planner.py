# -*- coding: utf-8 -*-
"""M2 寻路：四邻接 A*、确定性、转弯惩罚、压缩与 path.json 文档、Session 接入。"""
import copy
import json
import logging
import os
import shutil
import tempfile
import types
import unittest

from app import path_planner
from app.map_manager import MapGrid
from app.session import Session
from driver import storage

MAP_FRAME = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
META_FRAME = ('{"cmd":"meta","Version":"1.0","Points":['
              '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1}]}')


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


class _SilentLog(object):
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def make_grid(w=3, h=3, walls=(), points=()):
    """w×h 全道路（walls 里的格 R=false），可再用 meta points 设起终点/障碍。"""
    cells = [0 if (i % w, i // w) in walls else 16 for i in range(w * h)]
    grid = MapGrid()
    grid.load_map(w, h, cells)
    if points:
        grid.apply_points("1.0", list(points))
    return grid


def valid_points(grid, points, start, goal):
    """压缩拐点展开后必须四邻接、可通行、起终点正确。"""
    cells = path_planner.expand(points)
    assert cells[0] == start and cells[-1] == goal
    for x, y in cells:
        assert grid.passable(x, y), (x, y)
    for a, b in zip(cells, cells[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


class PlannerTests(unittest.TestCase):
    def test_straight_path_compressed_to_two_points(self):
        grid = make_grid(5, 5)
        self.assertEqual(path_planner.find_path(grid, (0, 0), (4, 0)),
                         [(0, 0), (4, 0)])

    def test_start_equal_goal(self):
        grid = make_grid(5, 5)
        self.assertEqual(path_planner.find_path(grid, (2, 2), (2, 2)), [(2, 2)])

    def test_uses_only_four_neighbours(self):
        grid = make_grid(3, 3)
        path = path_planner.find_path(grid, (0, 0), (2, 2))
        self.assertIsNotNone(path)
        valid_points(grid, path, (0, 0), (2, 2))

    def test_wall_detour(self):
        # 第 1 列 y=0..3 都是墙，只能从 y=4 绕过去
        walls = {(1, 0), (1, 1), (1, 2), (1, 3)}
        grid = make_grid(5, 5, walls=walls)
        path = path_planner.find_path(grid, (0, 0), (4, 0))
        self.assertIsNotNone(path)
        valid_points(grid, path, (0, 0), (4, 0))
        self.assertIn((0, 4), path_planner.expand(path))
        self.assertIn((4, 4), path_planner.expand(path))

    def test_obstacles_are_avoided(self):
        grid = make_grid(3, 3, points=[
            (0, 0, 0), (2, 0, 1), (1, 0, 2),
        ])
        path = path_planner.find_path(grid, (0, 0), (2, 0))
        self.assertIsNotNone(path)
        valid_points(grid, path, (0, 0), (2, 0))
        self.assertNotIn((1, 0), path_planner.expand(path))

    def test_local_obstacle_also_avoids(self):
        grid = make_grid(3, 3)
        grid.add_obstacle(1, 0)
        path = path_planner.find_path(grid, (0, 0), (2, 0))
        self.assertNotIn((1, 0), path_planner.expand(path))

    def test_unreachable_returns_none(self):
        walls = {(1, 0), (1, 1), (1, 2)}
        grid = make_grid(3, 3, walls=walls)
        self.assertIsNone(path_planner.find_path(grid, (0, 0), (2, 0)))

    def test_missing_or_out_of_bounds_returns_none(self):
        grid = make_grid(3, 3)
        self.assertIsNone(path_planner.find_path(grid, None, (2, 2)))
        self.assertIsNone(path_planner.find_path(grid, (0, 0), None))
        self.assertIsNone(path_planner.find_path(grid, (-1, 0), (2, 2)))
        self.assertIsNone(path_planner.find_path(grid, (0, 0), (3, 0)))

    def test_wall_start_or_goal_returns_none(self):
        grid = make_grid(3, 3, walls={(0, 0)})
        self.assertIsNone(path_planner.find_path(grid, (0, 0), (2, 0)))
        grid = make_grid(3, 3, walls={(2, 2)})
        self.assertIsNone(path_planner.find_path(grid, (0, 0), (2, 2)))

    def test_unloaded_map_returns_none(self):
        self.assertIsNone(path_planner.find_path(MapGrid(), (0, 0), (2, 2)))

    def test_deterministic(self):
        grid = make_grid(7, 7)
        first = path_planner.find_path(grid, (0, 0), (6, 5))
        for _ in range(5):
            self.assertEqual(path_planner.find_path(grid, (0, 0), (6, 5)), first)

    def test_turn_penalty_prefers_fewer_turns(self):
        grid = make_grid(5, 5)
        path = path_planner.find_path(grid, (0, 0), (4, 4))
        self.assertEqual(len(path), 3, "8 步、1 次转弯的路线应只有 3 个拐点")
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (4, 4))

    def test_turn_penalty_is_configurable(self):
        grid = make_grid(5, 5)
        plain = path_planner.find_path(grid, (0, 0), (4, 4), turn_penalty=0.0)
        self.assertIsNotNone(plain)
        valid_points(grid, plain, (0, 0), (4, 4))


class CompressAndDocumentTests(unittest.TestCase):
    def test_compress_collinear_middle_cells(self):
        cells = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)]
        self.assertEqual(path_planner.compress(cells),
                         [(0, 0), (0, 2), (2, 2), (2, 1)])

    def test_expand_and_moves(self):
        points = [(0, 0), (0, 2), (2, 2)]
        self.assertEqual(path_planner.expand(points),
                         [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)])
        self.assertEqual(path_planner.moves_from_points(points), {
            "0,0": "N", "0,1": "N", "0,2": "E", "1,2": "E",
        })

    def test_expand_rejects_diagonal(self):
        with self.assertRaises(ValueError):
            path_planner.expand([(0, 0), (1, 1)])

    def test_document_roundtrip(self):
        grid = make_grid(3, 3)
        points = path_planner.find_path(grid, (0, 0), (2, 0))
        doc = path_planner.build_document(points, "1.1", grid.obstacles())
        self.assertEqual(doc["schema"], 1)
        self.assertEqual(doc["version"], "1.1")
        self.assertEqual(doc["start"], [0, 0])
        self.assertEqual(doc["goal"], [2, 0])
        self.assertEqual(doc["moves"], {"0,0": "E", "1,0": "E"})
        self.assertEqual(path_planner.points_from_document(doc), points)

    def test_document_roundtrip_with_obstacle(self):
        grid = make_grid(3, 3, points=[
            (0, 0, 0), (2, 0, 1), (1, 0, 2),
        ])
        points = path_planner.find_path(grid, (0, 0), (2, 0))
        doc = path_planner.build_document(points, "1.2", grid.obstacles())
        self.assertEqual(doc["blocked"], [[1, 0]])
        self.assertEqual(path_planner.points_from_document(doc, grid), points)

    def test_document_validation_detects_broken_or_stale(self):
        grid = make_grid(3, 3, points=[
            (0, 0, 0), (2, 0, 1), (1, 0, 2),
        ])
        points = path_planner.find_path(grid, (0, 0), (2, 0))
        doc = path_planner.build_document(points, "1.0", grid.obstacles())

        broken = copy.deepcopy(doc)
        del broken["moves"][sorted(broken["moves"])[0]]
        with self.assertRaises(ValueError):
            path_planner.points_from_document(broken)

        stale = copy.deepcopy(doc)
        stale["blocked"] = []
        with self.assertRaises(ValueError):
            path_planner.points_from_document(stale, grid)

    def test_point_goal_has_empty_moves(self):
        doc = path_planner.build_document([(1, 1)], "1.0", [])
        self.assertEqual(doc["moves"], {})
        self.assertEqual(doc["start"], doc["goal"])
        self.assertEqual(path_planner.points_from_document(doc), [(1, 1)])


class _RecStorage(object):
    def __init__(self):
        self.docs = []
        self.cleared = 0

    def on_map(self, grid, raw_frame):
        pass

    def on_meta(self, grid, version, points):
        pass

    def on_tmap(self, grid):
        pass

    def on_path(self, doc):
        self.docs.append(doc)

    def clear_paths(self):
        self.cleared += 1


class SessionPathTests(unittest.TestCase):
    def setUp(self):
        self.store = _RecStorage()
        self.session = Session("car01", storage=self.store, log=_SilentLog())

    def _ready(self):
        self.session.on_text(MAP_FRAME, 0.0)
        self.session.on_text(META_FRAME, 0.1)

    def test_path_ready_after_map_and_meta_without_start(self):
        self._ready()
        self.assertIsNotNone(self.session.path)
        self.assertEqual(self.session.path[0], (0, 0))
        self.assertEqual(self.session.path[-1], (2, 2))
        self.assertEqual(self.session.path_version, "1.0")
        doc = self.store.docs[-1]
        self.assertEqual(doc["version"], "1.0")
        self.assertEqual(doc["schema"], 1)
        self.assertEqual(doc["start"], [0, 0])
        self.assertEqual(doc["goal"], [2, 2])

    def test_no_path_before_both_map_and_meta(self):
        self.session.on_text(MAP_FRAME, 0.0)
        self.assertIsNone(self.session.path)
        self.session.on_text(META_FRAME, 0.1)
        self.assertIsNotNone(self.session.path)

    def test_local_obstacle_replans_to_next_minor(self):
        self._ready()
        self.session.on_text("Start", 0.2)
        self.session.add_obstacle(1, 1, 0.3)
        self.assertEqual(self.session.path_version, "1.1")
        self.assertEqual(self.store.docs[-1]["version"], "1.1")
        self.assertIn([1, 1], self.store.docs[-1]["blocked"])
        self.assertNotIn((1, 1), path_planner.expand(self.session.path))

    def test_no_does_not_change_path(self):
        self._ready()
        self.session.on_text("Start", 0.2)
        self.session.add_obstacle(1, 1, 0.3)
        before_version = self.session.path_version
        before_docs = len(self.store.docs)
        self.session.tick(0.35)
        self.session.on_text('{"cmd":"no","x":1,"n":1}', 0.4)
        self.assertEqual(self.session.path_version, before_version)
        self.assertEqual(len(self.store.docs), before_docs)

    def test_new_meta_major_replans_with_new_major(self):
        self._ready()
        self.session.on_text("Start", 0.2)
        self.session.add_obstacle(1, 1, 0.3)
        meta2 = ('{"cmd":"meta","Version":"2.0","Points":['
                 '{"X":0,"Y":0,"type":0},{"X":2,"Y":2,"type":1},'
                 '{"X":1,"Y":1,"type":2}]}')
        self.session.on_text(meta2, 0.5)
        self.assertEqual(self.session.path_version, "2.0")
        self.assertEqual(self.store.docs[-1]["version"], "2.0")

    def test_map_change_clears_and_recomputes_from_zero(self):
        self._ready()
        before = self.store.cleared
        alt = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,24]}'
        self.session.on_text(alt, 0.2)
        self.assertEqual(self.store.cleared, before + 1)
        self.assertIsNone(self.session.path)
        self.session.on_text(META_FRAME, 0.3)
        self.assertEqual(self.session.path_version, "1.0")

    def test_same_map_resend_keeps_path_and_files(self):
        self._ready()
        docs = len(self.store.docs)
        cleared = self.store.cleared
        version = self.session.path_version
        self.session.on_text(MAP_FRAME, 0.2)
        self.assertEqual(self.session.path_version, version)
        self.assertEqual(len(self.store.docs), docs)
        self.assertEqual(self.store.cleared, cleared)

    def test_r_forced_replan_increments_minor(self):
        self._ready()
        self.session.on_text("Start", 0.2)
        self.session.on_text("P", 0.3)
        self.session.on_text("R", 0.4)
        self.assertEqual(self.session.path_version, "1.1")

    def test_end_drops_runtime_path_but_keeps_history(self):
        self._ready()
        count = len(self.store.docs)
        self.session.on_text("End", 0.2)
        self.assertIsNone(self.session.path)
        self.assertEqual(len(self.store.docs), count)
        self.session.on_text("Start", 0.3)
        self.assertIsNotNone(self.session.path)

    def test_path_origin_uses_position_cell_when_available(self):
        self._ready()
        self.session.position = types.SimpleNamespace(
            snapshot=lambda: types.SimpleNamespace(cell=(2, 0)))
        self.session.on_text("Start", 0.2)
        self.assertEqual(self.session.path[0], (2, 0))
        self.assertEqual(self.session.path[-1], (2, 2))


class StoragePathTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="nano-path-")
        self.store = storage.Storage(self.root, log=_SilentLog())
        self.assertTrue(self.store.ensure())
        self.doc = path_planner.build_document([(0, 0), (0, 1)], "1.0", [])

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_on_path_writes_versioned_file(self):
        self.assertTrue(self.store.on_path(self.doc))
        path = os.path.join(self.store.path_dir, "path1.0.json")
        self.assertTrue(os.path.exists(path))
        with open(path, "r", encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), self.doc)
        self.assertEqual(self.store.read_path("1.0"), self.doc)

    def test_on_path_without_version_fails_softly(self):
        self.assertFalse(self.store.on_path({"moves": {}}))

    def test_clear_paths_removes_only_path_files(self):
        self.store.on_path(self.doc)
        other = os.path.join(self.store.path_dir, "keep.txt")
        with open(other, "w") as handle:
            handle.write("keep")
        self.assertEqual(self.store.clear_paths(), 1)
        self.assertFalse(os.path.exists(
            os.path.join(self.store.path_dir, "path1.0.json")))
        self.assertTrue(os.path.exists(other))


if __name__ == "__main__":
    unittest.main()
