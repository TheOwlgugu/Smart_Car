# -*- coding: utf-8 -*-
"""地图与点的内存模型。

职责：
    - 把 map 帧的掩码解码成可查询的栅格
    - 维护"服务器点 ∪ 本地点"的并集语义（见 Nanodocs/Nano/nano-architecture.md §3）
    - 导出三种视图：可读地形（Map.json）、合成图（Tmap.json）、push 载荷

**纯内存**：不读文件、不碰网络、不看时钟。落盘由 driver/storage.py 负责。

状态码（合成图 Cells 的取值）：
    0 = 墙（R=false）
    1 = 道路
    2 = 障碍（覆盖在道路上；障碍落在墙上时也记 2，两者都不可通行）
"""
import hashlib

from app.geo import Geo

from driver import protocol

STATE_WALL = 0
STATE_ROAD = 1
STATE_OBSTACLE = 2

# 与 map-schema §1 一致
BIT_N = 1
BIT_E = 2
BIT_S = 4
BIT_W = 8
BIT_R = 16

_DIGEST_LEN = 8


class MapGrid(object):
    """保存原始地形和两套障碍集合，坐标用 (x, y)，索引为 y * width + x。

    server 随 meta 整体替换，local 保留本轮发现的点。通行查询看并集，
    是否需要上报看 local 与 server 的差集。规划应调用 passable，
    单独看道路位 is_road 会漏掉叠加的障碍。
    """

    def __init__(self):
        self._width = 0
        self._height = 0
        self._masks = []
        self._digest = ""
        self.geo = None

        self._server = set()      # 服务器广播的障碍 (x, y)
        self._local = set()       # 本轮本车发现的障碍，含已确认的点
        self._version = "1.0"
        self._start = None        # (x, y) 或 None（未设置）
        self._goal = None

        self._terrain_ready = False

    # ---------------- 只读视图 ----------------

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    @property
    def ready(self):
        """地形已经装载（点可能还没来）。"""
        return self._terrain_ready

    @property
    def version(self):
        return self._version

    @property
    def start(self):
        return self._start

    @property
    def goal(self):
        return self._goal

    @property
    def server_obstacles(self):
        return frozenset(self._server)

    @property
    def local_obstacles(self):
        return frozenset(self._local)

    @property
    def unsynced(self):
        """本车发现、但服务器还没确认的障碍 —— 也就是"欠一次 push"的那些。"""
        return frozenset(self._local - self._server)

    @property
    def dirty(self):
        """有未同步的障碍，值得去申领。"""
        return not self._local.issubset(self._server)  # 每拍查询，避免创建临时差集

    def map_id(self):
        """地形指纹，形如 "12x12-3f9a2c1b"。没装载地形时返回 ""。"""
        if not self._terrain_ready:
            return ""
        return "%dx%d-%s" % (self._width, self._height, self._digest[:_DIGEST_LEN])

    def in_bounds(self, x, y):
        return 0 <= x < self._width and 0 <= y < self._height

    def is_road(self, x, y):
        if not self.in_bounds(x, y):
            return False
        return (self._masks[y * self._width + x] & BIT_R) != 0

    def is_obstacle(self, x, y):
        point = (x, y)
        return point in self._server or point in self._local

    def state(self, x, y):
        """合成图里的状态码。越界按墙处理。"""
        if not self.in_bounds(x, y):
            return STATE_WALL
        if self.is_obstacle(x, y):
            return STATE_OBSTACLE
        return STATE_ROAD if self.is_road(x, y) else STATE_WALL

    def passable(self, x, y):
        """A* 的唯一入口：在界内、是道路、没有障碍。"""
        return self.state(x, y) == STATE_ROAD

    def obstacles(self):
        """全部障碍，按 (Y, X) 排序 —— 输出稳定，方便 diff 和断言。"""
        return sorted(self._server | self._local, key=lambda p: (p[1], p[0]))

    # ---------------- 变更 ----------------

    def load_map(self, width, height, cells, geo=None):
        """装载地形。返回 True 表示地形真的换了。

        指纹没变（同一次 Send 的重发、或重连补发）时**保留点集合**：
        否则一次重连就会把"已经看见、但还没 push 出去"的本地障碍抹掉。
        指纹变了才清空所有点 —— 那是真的换图，旧坐标已经无意义。
        """
        digest = _digest_of(width, height, cells)
        changed = digest != self._digest

        self.geo = Geo.parse(geo)
        self._width = width
        self._height = height
        self._masks = list(cells)
        self._digest = digest
        self._terrain_ready = True

        if changed:
            self._server = set()
            self._local = set()
            self._start = None
            self._goal = None
            self._version = "1.0"

        return changed

    def apply_points(self, version, points):
        """应用一条 meta：整体替换服务器点，返回 (新增障碍数, 起点变了, 终点变了)。

        `points` 是 [(x, y, type), ...]（protocol.parse_meta 的输出）。
        越界的点直接丢弃；起点/终点越界视为"未设置"。
        """
        old_start, old_goal = self._start, self._goal
        old_server = self._server

        self._version = version
        self._server = set()
        self._start = None
        self._goal = None

        for x, y, point_type in points:
            if point_type == protocol.TYPE_OBSTACLE:
                if self.in_bounds(x, y):
                    self._server.add((x, y))
            elif point_type == protocol.TYPE_START:
                if self._start is None and self.in_bounds(x, y):
                    self._start = (x, y)
            elif point_type == protocol.TYPE_GOAL:
                if self._goal is None and self.in_bounds(x, y):
                    self._goal = (x, y)

        added = len(self._server - old_server)
        return added, self._start != old_start, self._goal != old_goal

    def add_obstacle(self, x, y):
        """登记一个本车发现的障碍。已存在（本地或服务器）则返回 False。"""
        if not self.in_bounds(x, y):
            return False

        point = (x, y)
        if point in self._local or point in self._server:
            return False

        self._local.add(point)
        return True

    def clear_round(self):
        """回合开始/结束：丢掉本轮的本地障碍，服务器点保留。"""
        self._local = set()

    # ---------------- 导出 ----------------

    def to_terrain_dict(self):
        """可读地形，结构对齐 Unity 的 Assets/MAPS/{名称}.json（多一个 MapId）。"""
        return {
            **({"Geo": self.geo.as_dict()} if self.geo else {}),
            "MapId": self.map_id(),
            "Height": self._height,
            "Width": self._width,
            "Cells": self._build_cells(self.is_road),
        }

    def to_tmap_dict(self):
        """合成图：**与地形同格式**，只是障碍格也变成 R=false。

        墙和障碍在寻路里表现一样（都走不了），所以不引入第三套状态码：
        直接把被封的格子标成"不是路"，方向位顺带按邻格重新推导，
        相邻格朝它的方向位自然变成 false。
        """
        return {
            **({"Geo": self.geo.as_dict()} if self.geo else {}),
            "MapId": self.map_id(),
            "Height": self._height,
            "Width": self._width,
            "Cells": self._build_cells(self.passable),
        }

    def _build_cells(self, passable):
        """按给定的"能不能走"谓词生成逐格对象（可读格式）。

        方向位规则与 map-schema §3 一致：本格可走、且相邻格也可走才为 true；
        边界朝外恒为 false。
        """
        cells = []
        for y in range(self._height):
            for x in range(self._width):
                ok = bool(passable(x, y))
                cells.append({
                    "X": x,
                    "Y": y,
                    "N": ok and bool(passable(x, y + 1)),
                    "E": ok and bool(passable(x + 1, y)),
                    "S": ok and bool(passable(x, y - 1)),
                    "W": ok and bool(passable(x - 1, y)),
                    "R": ok,
                })
        return cells

    def to_push_points(self):
        """push 载荷：全部障碍，(Y, X) 排序。"""
        return self.obstacles()

    def snapshot(self):
        """给日志用的一行摘要。"""
        return ("%s v%s road=%d obs=%d(local=%d) start=%s goal=%s"
                % (self.map_id() or "<无图>", self._version,
                   sum(1 for m in self._masks if m & BIT_R),
                   len(self.obstacles()), len(self._local),
                   self._start, self._goal))


def _digest_of(width, height, cells):
    """地形内容的 sha1（只用于识别"是不是同一张图"，不是安全用途）。"""
    hasher = hashlib.sha1()
    hasher.update(("%dx%d:" % (width, height)).encode("ascii"))
    hasher.update(",".join(str(c) for c in cells).encode("ascii"))
    return hasher.hexdigest()
