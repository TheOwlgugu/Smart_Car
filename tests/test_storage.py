# -*- coding: utf-8 -*-
"""driver/storage.py 的单测：可读格式 + 原子写 + 三个钩子。"""
import json
import os
import shutil
import tempfile
import unittest

from app.map_manager import MapGrid
from driver import storage

GOLDEN_CELLS = [19, 27, 25, 23, 31, 29, 22, 30, 28]


class StorageCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="nano-store-")
        self.store = storage.Storage(self.root, log=_SilentLog())
        self.assertTrue(self.store.ensure())

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def make_grid(self, with_obstacle=True):
        grid = MapGrid()
        grid.load_map(3, 3, GOLDEN_CELLS)
        grid.apply_points("1.0", [(0, 0, 0), (2, 2, 1)])
        if with_obstacle:
            grid.add_obstacle(1, 1)
        return grid


class _SilentLog(object):
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


class TestDirectories(StorageCase):
    def test_paths(self):
        self.assertTrue(self.store.map_path.endswith(os.path.join("MAP", "map", "Map.json")))
        self.assertTrue(self.store.meta_path.endswith(os.path.join("MAP", "meta", "M.json")))
        self.assertTrue(self.store.tmap_path.endswith(os.path.join("MAP", "Tmap.json")))
        self.assertTrue(self.store.wire_path.endswith(os.path.join("temp", "Map.wire.json")))

    def test_ensure_creates_dirs(self):
        for path in (self.store.map_dir, self.store.meta_dir, self.store.temp_dir):
            self.assertTrue(os.path.isdir(path), path)

    def test_cleanup_removes_orphan_tmp(self):
        orphan = self.store.map_path + ".tmp"
        with open(orphan, "w") as handle:
            handle.write("half written")
        self.assertEqual(self.store.cleanup(), 1)
        self.assertFalse(os.path.exists(orphan))


class TestFormat(unittest.TestCase):
    def test_map_doc_is_readable(self):
        grid = MapGrid()
        grid.load_map(2, 2, [19, 27, 23, 31])
        text = storage.format_map_doc(grid.to_terrain_dict())

        self.assertIn('"MapId"', text)
        self.assertIn('"Height": 2,', text)
        self.assertIn('"Width": 2,', text)
        self.assertIn('{"X":0,"Y":0,"N":true,"E":true,"S":false,"W":false,"R":true}', text)
        # { / MapId / Height / Width / "Cells": [ / 4 格 / ] / }
        self.assertEqual(len(text.strip().splitlines()), 11)

    def test_map_doc_is_valid_json(self):
        grid = MapGrid()
        grid.load_map(3, 3, GOLDEN_CELLS)
        data = json.loads(storage.format_map_doc(grid.to_terrain_dict()))
        self.assertEqual(len(data["Cells"]), 9)
        self.assertEqual(data["Cells"][0]["R"], True)

    def test_meta_doc_matches_unity_layout(self):
        text = storage.format_meta_doc({
            "Version": "2.0",
            "Points": [{"X": 1, "Y": 2, "type": 0}, {"X": 3, "Y": 4, "type": 2}],
        })
        self.assertIn('"Version": "2.0",', text)
        self.assertIn('{"X":1,"Y":2,"type":0},', text)
        self.assertIn('{"X":3,"Y":4,"type":2}', text)
        self.assertEqual(json.loads(text)["Points"][1]["X"], 3)

    def test_empty_points(self):
        data = json.loads(storage.format_meta_doc({"Version": "1.0", "Points": []}))
        self.assertEqual(data["Points"], [])


class TestHooks(StorageCase):
    def test_on_map_writes_three_files(self):
        grid = self.make_grid(with_obstacle=False)
        self.assertTrue(self.store.on_map(grid, '{"cmd":"map"}'))

        self.assertTrue(os.path.exists(self.store.map_path))
        self.assertTrue(os.path.exists(self.store.tmap_path))
        self.assertTrue(os.path.exists(self.store.wire_path))

    def test_wire_keeps_raw_frame(self):
        grid = self.make_grid(with_obstacle=False)
        raw = '{"cmd":"map","Width":3,"Height":3,"Cells":[19,27,25,23,31,29,22,30,28]}'
        self.store.on_map(grid, raw)
        self.assertEqual(self.store.read_wire(), raw)

    def test_on_meta_then_tmap_reflects_obstacle(self):
        grid = self.make_grid(with_obstacle=False)
        self.store.on_map(grid, "")

        grid.add_obstacle(1, 1)
        self.store.on_meta(grid, "2.0", [(0, 0, 0), (2, 2, 1), (1, 1, 2)])

        meta = self.store.read_meta()
        self.assertEqual(meta["Version"], "2.0")
        self.assertEqual(len(meta["Points"]), 3)

        tmap = self.store.read_tmap()
        center = tmap["Cells"][1 * 3 + 1]
        self.assertFalse(center["R"], "Tmap 里障碍格必须变成 R=false")

        terrain = self.store.read_map()
        self.assertTrue(terrain["Cells"][1 * 3 + 1]["R"],
                        "Map.json 是原始地形，不该被障碍影响")

    def test_tmap_and_map_share_schema(self):
        grid = self.make_grid()
        self.store.on_map(grid, "")
        self.store.on_tmap(grid)
        terrain = self.store.read_map()
        tmap = self.store.read_tmap()
        self.assertEqual(sorted(terrain.keys()), sorted(tmap.keys()))
        self.assertEqual(terrain["MapId"], tmap["MapId"])

    def test_write_failure_does_not_raise(self):
        grid = self.make_grid()
        broken = storage.Storage(os.path.join(self.root, "nope", "deeper"),
                                 log=_SilentLog())
        # 目录不存在 → 会自己建，不抛
        self.assertIn(broken.on_tmap(grid), (True, False))


if __name__ == "__main__":
    unittest.main()
