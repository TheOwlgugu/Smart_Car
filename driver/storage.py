# -*- coding: utf-8 -*-
"""本地落盘：`MAP/map/Map.json`、`MAP/meta/M.json`、`MAP/Tmap.json`、
`MAP/path/path<X>.<Y>.json`、`temp/Map.wire.json`。

只负责"原子写 + 可读格式"，不含任何业务判断。

三条约定（见 Nanodocs/Nano/nano-architecture.md §3.5）：
    1. **磁盘是记录，内存是真相** —— 运行时从不读这些文件；
    2. `M.json` 保持 `_M` 原文格式，不加字段；
    3. `Tmap.json` 与 `Map.json` 同格式，最后写、带 MapId，是"落盘完成"的提交标记。

所有写盘函数都**不抛异常**：写失败只记日志，不能把会话搞挂。
"""
import json
import logging
import os

logger = logging.getLogger("nano.storage")

MAP_SUBDIR = ("MAP", "map")
META_SUBDIR = ("MAP", "meta")
PATH_SUBDIR = ("MAP", "path")
TEMP_SUBDIR = ("temp",)

MAP_FILE = "Map.json"
META_FILE = "M.json"
TMAP_FILE = "Tmap.json"
WIRE_FILE = "Map.wire.json"


class Storage(object):
    """接收 Session 的写入通知。root 是工程根目录，所有路径从这里派生。

    启动阶段先 ensure，再 cleanup。运行期间由 on_map、on_meta、on_tmap
    写对应快照。读取业务数据请访问 Session.grid，避免读到不同批次的文件。
    """
    def __init__(self, root, log=None):
        self.root = os.path.abspath(root)
        self.log = log or logger

        self.map_dir = os.path.join(self.root, *MAP_SUBDIR)
        self.meta_dir = os.path.join(self.root, *META_SUBDIR)
        self.path_dir = os.path.join(self.root, *PATH_SUBDIR)
        self.temp_dir = os.path.join(self.root, *TEMP_SUBDIR)

        self.map_path = os.path.join(self.map_dir, MAP_FILE)
        self.meta_path = os.path.join(self.meta_dir, META_FILE)
        self.tmap_path = os.path.join(self.root, "MAP", TMAP_FILE)
        self.wire_path = os.path.join(self.temp_dir, WIRE_FILE)

    # ---------------- 目录 ----------------

    def ensure(self):
        for path in (self.map_dir, self.meta_dir, self.temp_dir, self.path_dir):
            try:
                _makedirs(path)
            except OSError as exc:
                self.log.error("创建目录失败 %s: %s", path, exc)
                return False
        return True

    def cleanup(self):
        """清掉上次崩溃留下的 *.tmp 残片。"""
        removed = 0
        for path in (self.map_dir, self.meta_dir, self.temp_dir, self.path_dir):
            try:
                names = os.listdir(path)
            except OSError:
                continue
            for name in names:
                if not name.endswith(".tmp"):
                    continue
                try:
                    os.remove(os.path.join(path, name))
                    removed += 1
                except OSError:
                    pass
        return removed

    # ---------------- Session 用的钩子 ----------------

    def on_map(self, grid, raw_frame):
        """收到合法 map 帧：wire 原文 → Map.json → Tmap.json。"""
        ok = self._write(self.wire_path, raw_frame if raw_frame else "")
        ok = self._write(self.map_path, format_map_doc(grid.to_terrain_dict())) and ok
        ok = self.on_tmap(grid) and ok
        return ok

    def on_meta(self, grid, version, points):
        """收到 meta 帧：M.json → Tmap.json。"""
        doc = {
            "Version": version,
            "Points": [{"X": x, "Y": y, "type": t} for (x, y, t) in points],
        }
        ok = self._write(self.meta_path, format_meta_doc(doc))
        ok = self.on_tmap(grid) and ok
        return ok

    def on_tmap(self, grid):
        """重建合成图。障碍格会被写成 R=false。"""
        return self._write(self.tmap_path, format_map_doc(grid.to_tmap_dict()))

    # ---------------- 寻路结果 ----------------

    def on_path(self, doc):
        """写一份寻路结果：`MAP/path/path<version>.json`（原子写）。"""
        version = str(doc.get("version", "")).strip()
        if not version:
            self.log.error("path 文档缺 version，不写")
            return False
        path = os.path.join(self.path_dir, "path%s.json" % version)
        return self._write(path, format_path_doc(doc))

    def clear_paths(self):
        """换图时清掉 MAP/path 里的历史寻路文件（只删本目录的 path*.json）。"""
        removed = 0
        try:
            names = os.listdir(self.path_dir)
        except OSError:
            return 0
        for name in names:
            if not name.startswith("path"):
                continue
            if not (name.endswith(".json") or name.endswith(".json.tmp")):
                continue
            try:
                os.remove(os.path.join(self.path_dir, name))
                removed += 1
            except OSError:
                pass
        return removed

    def read_path(self, version):
        return _read_json(os.path.join(self.path_dir, "path%s.json" % version), self.log)

    # ---------------- 读（只给调试 / --preload 用） ----------------

    def read_map(self):
        return _read_json(self.map_path, self.log)

    def read_meta(self):
        return _read_json(self.meta_path, self.log)

    def read_tmap(self):
        return _read_json(self.tmap_path, self.log)

    def read_wire(self):
        try:
            with open(self.wire_path, "r", encoding="utf-8") as handle:
                return handle.read()
        except (OSError, IOError):
            return None

    def describe(self):
        return ("MAP=%s TEMP=%s" % (os.path.join(self.root, "MAP"), self.temp_dir))

    # ---------------- 内部 ----------------

    def _write(self, path, text):
        try:
            _atomic_write(path, text)
            return True
        except Exception as exc:      # 写盘失败不能影响会话
            self.log.error("写盘失败 %s: %s", path, exc)
            return False


# ---------------- 可读格式（与 Unity 的 MAPS/*.json 对齐） ----------------

def format_map_doc(data):
    """逐格一行的可读地图。字段顺序与 Unity 的 MapJson 写入一致。

    同一个函数既写 `Map.json` 也写 `Tmap.json` —— 两者格式完全相同，
    区别只在单元格的 `R` 有没有把障碍算进去。
    """
    cells = data.get("Cells") or []

    lines = ["{"]
    lines.append('  "MapId": %s,' % _json_str(data.get("MapId", "")))
    lines.append('  "Height": %d,' % int(data.get("Height", 0)))
    lines.append('  "Width": %d,' % int(data.get("Width", 0)))

    if data.get("Geo"):
        lines.append('  "Geo": %s,' % json.dumps(data["Geo"]))
    if cells:
        lines.append('  "Cells": [')
        last = len(cells) - 1
        for index, cell in enumerate(cells):
            suffix = "" if index == last else ","
            lines.append("    " + _format_cell(cell) + suffix)
        lines.append("  ]")
    else:
        lines.append('  "Cells": []')

    lines.append("}")
    return "\n".join(lines) + "\n"


def format_meta_doc(data):
    """`_M` 的可读格式：Version + 每点一行。"""
    points = data.get("Points") or []
    version = data.get("Version") or "1.0"

    lines = ["{"]
    lines.append('  "Version": %s,' % _json_str(version))

    if points:
        lines.append('  "Points": [')
        last = len(points) - 1
        for index, point in enumerate(points):
            suffix = "" if index == last else ","
            lines.append('    {"X":%d,"Y":%d,"type":%d}%s'
                         % (int(point["X"]), int(point["Y"]), int(point["type"]), suffix))
        lines.append("  ]")
    else:
        lines.append('  "Points": []')

    lines.append("}")
    return "\n".join(lines) + "\n"


def format_path_doc(data):
    """寻路结果：标准 JSON（按 key 排序，读起来 diff 稳定）。"""
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _format_cell(cell):
    return ('{"X":%d,"Y":%d,"N":%s,"E":%s,"S":%s,"W":%s,"R":%s}'
            % (int(cell["X"]), int(cell["Y"]),
               _json_bool(cell["N"]), _json_bool(cell["E"]),
               _json_bool(cell["S"]), _json_bool(cell["W"]),
               _json_bool(cell["R"])))


# ---------------- 内部 ----------------

def _json_bool(value):
    return "true" if value else "false"


def _json_str(value):
    return json.dumps(str(value), ensure_ascii=False)


def _makedirs(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def _atomic_write(path, text):
    """同目录写 .tmp 再 os.replace —— 同卷原子、跨卷也不会留半个文件。"""
    _makedirs(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_json(path, log=None):
    log = log or logger
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, IOError, ValueError) as exc:
        if log is not None:
            log.debug("读取失败 %s: %s", path, exc)
        return None
