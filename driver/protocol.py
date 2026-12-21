# -*- coding: utf-8 -*-
"""WebSocket 帧的编解码与分流。

纯函数模块：不 import websockets、不碰文件、不碰时钟，因此可以在任何
Python 3.6+ 上直接单测。协议定义见 Nanodocs/protocol.md。

帧的分类规则（protocol §1）：只看第一个字符。
    '{'  → JSON 数据帧，按 cmd 路由
    其它 → 命令字符串，大小写不敏感

本模块只负责"结构"，不负责"语义"：
    - 不做坐标越界判断（那是 map_manager 的事）
    - 不判断回合状态（那是 round_state 的事）
    - 不判断申领是否合法（那是 claim 的事）
"""
import json
from collections import namedtuple

# ---------------- 帧类型 ----------------

#: 合法的 JSON 数据帧，data 是解析后的 dict
KIND_JSON = "json"
#: 命令字符串帧（Start / P / R / End），cmd 已归一化成协议里的写法
KIND_CMD = "cmd"
#: 空帧（心跳空隙、空字符串）
KIND_EMPTY = "empty"
#: 坏的帧（未知 JSON、未知命令），detail 里带原因，调用方记日志后丢弃即可
KIND_BAD = "bad"

#: decode_frame 的返回值。kind 见上面的常量。
#:   cmd    KIND_CMD 时是 "Start"/"P"/"R"/"End"
#:   data   KIND_JSON 时是解析后的 dict
#:   detail KIND_BAD 时是原因字符串
Frame = namedtuple("Frame", "kind cmd data detail")

# ---------------- 常量 ----------------

#: 地图边长上限，与 map-schema §2.1 的 1..200 一致
MAX_SIDE = 200

#: 掩码里已定义的 5 个位：N=1 E=2 S=4 W=8 R=16
MASK_KNOWN_BITS = 31

#: 点类型：0 起点、1 终点、2 障碍
TYPE_START = 0
TYPE_GOAL = 1
TYPE_OBSTACLE = 2
POINT_TYPES = (TYPE_START, TYPE_GOAL, TYPE_OBSTACLE)

# 命令字符串 -> 协议里的标准写法。key 一律小写。
_COMMANDS = {
    "start": "Start",
    "p": "P",
    "r": "R",
    "end": "End",
}


class FrameError(ValueError):
    """帧结构不合法：能解析成 JSON，但内容不满足协议。"""


# ---------------- 解码 ----------------

def normalize_command(text):
    """把命令字符串归一成协议里的写法；不认识返回 None。"""
    if not text:
        return None
    return _COMMANDS.get(text.strip().lower())


def decode_frame(text):
    """把一帧原始文本分流成 Frame。

    永不抛异常：所有异常都折成 KIND_BAD，调用方只需要 if frame.kind == ...。
    """
    if text is None or not isinstance(text, str) or text == "":
        return Frame(KIND_EMPTY, None, None, "empty frame")

    if text[0] != "{":
        command = normalize_command(text)
        if command is None:
            return Frame(KIND_BAD, None, None, "unknown command: " + text.strip()[:32])
        return Frame(KIND_CMD, command, None, None)

    try:
        data = json.loads(text)
    except ValueError as exc:
        return Frame(KIND_BAD, None, None, "bad json: %s" % (exc,))

    if not isinstance(data, dict):
        return Frame(KIND_BAD, None, None, "json is not an object")

    cmd = data.get("cmd")
    if not isinstance(cmd, str) or cmd == "":
        return Frame(KIND_BAD, None, None, "missing cmd")

    return Frame(KIND_JSON, cmd, data, None)


# ---------------- 编码 ----------------
# 字段名和顺序严格对齐 Unity 的 Frames.cs，方便两侧对日志。

def encode_hello(car_id):
    """{"cmd":"hello","carId":"car01"}"""
    return _dumps({"cmd": "hello", "carId": str(car_id)})


def encode_req(x, n):
    """{"cmd":"req","x":1,"n":1}"""
    return _dumps({"cmd": "req", "x": int(x), "n": int(n)})


def encode_push(points):
    """{"cmd":"push","Points":[{"X":1,"Y":2,"type":2},...]}

    points 接受 (x, y) 二元组或带 X/Y 的 dict；**一律写成 type=2**：
    服务器只接受障碍点（DataCenter.ApplyPoints 会跳过 0/1），
    发起点/终点纯属浪费带宽，还可能带出图外占位坐标。
    """
    out = []
    for point in points:
        if isinstance(point, dict):
            x, y = point.get("X"), point.get("Y")
        else:
            x, y = point[0], point[1]
        out.append({"X": int(x), "Y": int(y), "type": TYPE_OBSTACLE})
    return _dumps({"cmd": "push", "Points": out})


# ---------------- 版本 ----------------

def parse_version(text):
    """把 "3.7" 拆成 (3, 7)。

    解析失败按 (1, 0) 处理，与 Unity 的 VersionArbiter.ParseMajor 保持一致
    （那边失败返回 1）。小版本只用于日志，不参与任何判断。
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    major_text, _, minor_text = text.strip().partition(".")

    try:
        major = int(major_text)
    except ValueError:
        return 1, 0

    try:
        minor = int(minor_text)
    except ValueError:
        minor = 0

    if major < 1:
        return 1, 0
    if minor < 0:
        minor = 0
    return major, minor


def format_version(major, minor):
    """(3, 0) -> "3.0"。"""
    return "%d.%d" % (int(major), int(minor))


# ---------------- 消息体解析 ----------------

def parse_map(data):
    """解析 map 帧，返回 (width, height, cells)。

    cells 是长度恰好为 width*height 的 int 列表，只保留低 5 位
    （未定义的位直接抹掉，而不是报错，方便将来协议扩位）。

    结构不合法抛 FrameError —— 调用方应该整帧拒收、保留旧图。
    """
    if not isinstance(data, dict):
        raise FrameError("map: not an object")

    width = _as_int(data.get("Width"))
    height = _as_int(data.get("Height"))

    if width is None or height is None:
        raise FrameError("map: missing Width/Height")
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise FrameError("map: size %dx%d out of range 1..%d" % (width, height, MAX_SIDE))

    raw = data.get("Cells")
    if not isinstance(raw, list):
        raise FrameError("map: missing Cells")

    expected = width * height
    if len(raw) != expected:
        raise FrameError("map: Cells length %d != %d" % (len(raw), expected))

    cells = []
    for index, item in enumerate(raw):
        value = _as_int(item)
        if value is None:
            raise FrameError("map: Cells[%d] is not an int" % index)
        if value < 0:
            raise FrameError("map: Cells[%d] is negative" % index)
        cells.append(value & MASK_KNOWN_BITS)

    return width, height, cells


def parse_meta(data):
    """解析 meta 帧，返回 (version_text, points)。

    points 是 [(x, y, type), ...]，**不做越界过滤**（占位坐标 (-1,-1)/(W,H)
    要留给上层判断"未设置"）。只丢掉结构上就不成立的点：非 dict、非整数、
    type 不认识。

    结构不合法抛 FrameError。
    """
    if not isinstance(data, dict):
        raise FrameError("meta: not an object")

    version = data.get("Version")
    if not isinstance(version, str) or version == "":
        version = "1.0"

    raw = data.get("Points")
    if not isinstance(raw, list):
        raise FrameError("meta: missing Points")

    points = []
    for item in raw:
        if not isinstance(item, dict):
            continue

        x = _as_int(item.get("X"))
        y = _as_int(item.get("Y"))
        point_type = _as_int(item.get("type"))

        if x is None or y is None or point_type is None:
            continue
        if point_type not in POINT_TYPES:
            continue

        points.append((x, y, point_type))

    return version, points


def parse_claim(data):
    """解析 ack / no 帧，返回 (x, n)。"""
    if not isinstance(data, dict):
        raise FrameError("claim: not an object")

    x = _as_int(data.get("x"))
    n = _as_int(data.get("n"))

    if x is None or n is None:
        raise FrameError("claim: missing x/n")

    return x, n


# ---------------- 掩码工具 ----------------

def is_road(mask):
    """R 位。"""
    return (mask & 16) != 0


def has_direction(mask, bit):
    """方向位查询。bit 取 1/2/4/8（N/E/S/W）。"""
    return (mask & bit) != 0


# ---------------- 内部 ----------------

def _dumps(obj):
    # 紧凑分隔符 + 不做 ASCII 转义，和 Unity 的 Frames.cs 输出风格一致
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _as_int(value):
    """严格取整数：bool 不算，字符串不转（协议里就应该是数字）。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    return None
