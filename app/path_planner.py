# -*- coding: utf-8 -*-
"""M2 寻路：四邻接 A*（带转弯惩罚）+ 路径压缩 + path.json 文档。

纯函数：只读 MapGrid.passable()，不碰 I/O、不看时钟。

契约见 Nanodocs/Nano/path.md：
    - 输入/输出格子坐标 (x, y)；四邻接；
    - 固定展开顺序 N → E → S → W（确定性）；
    - 每步代价 1，每改变一次方向（含掉头）+ turn_penalty（默认 1.0）；
    - 输出压缩后的拐点序列，**含起点、终点**；无解返回 None 并打 warning；
    - path.json 的 moves 是逐格的 "x,y" → "N/E/S/W"（终点没有条目）。
"""
import heapq
import logging
from collections import deque

logger = logging.getLogger("nano.path")

#: 固定展开顺序 N → E → S → W（map-schema §1：+Y 北、+X 东）。
#: 不能改成任意顺序：A5 要求同图同起终点必出同一条路。
DIRECTIONS = ((0, 1, "N"), (1, 0, "E"), (0, -1, "S"), (-1, 0, "W"))
DELTA = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}

DEFAULT_TURN_PENALTY = 1.0
DOCUMENT_SCHEMA = 1


def _step_char(a, b):
    """a → b 的方位字母；不是四邻接的一步返回 None。"""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if dx == 0 and dy == 1:
        return "N"
    if dx == 1 and dy == 0:
        return "E"
    if dx == 0 and dy == -1:
        return "S"
    if dx == -1 and dy == 0:
        return "W"
    return None


def compress(cells):
    """把逐格路径压成拐点序列（含首尾）。

    共线的中间格丢掉；只保留起点、方向发生变化的格、终点。
    """
    cells = list(cells)
    if len(cells) <= 2:
        return cells
    out = [cells[0]]
    for i in range(1, len(cells) - 1):
        if _step_char(cells[i - 1], cells[i]) != _step_char(cells[i], cells[i + 1]):
            out.append(cells[i])
    out.append(cells[-1])
    return out


def expand(points):
    """把拐点序列展开成逐格序列（含首尾）。非四邻接的线段抛 ValueError。"""
    points = [tuple(p) for p in points]
    if not points:
        return []
    out = [points[0]]
    for target in points[1:]:
        x, y = out[-1]
        tx, ty = target
        dx = (tx > x) - (tx < x)
        dy = (ty > y) - (ty < y)
        if (dx and dy) or (dx == 0 and dy == 0):
            raise ValueError("非四邻接的路径段：%r → %r" % (out[-1], target))
        while (x, y) != (tx, ty):
            x += dx
            y += dy
            out.append((x, y))
    return out


def moves_from_points(points):
    """压缩拐点 → {"x,y": "N"}，覆盖除终点外的每一个路径格。"""
    cells = expand(points)
    moves = {}
    for a, b in zip(cells, cells[1:]):
        moves["%d,%d" % (a[0], a[1])] = _step_char(a, b)
    return moves


def _passable_flags(grid):
    """一次性把 MapGrid.passable 变成 bytearray（避免 A* 里十几万次方法调用）。"""
    w, h = grid.width, grid.height
    flags = bytearray(w * h)
    passable = grid.passable
    i = 0
    for y in range(h):
        for x in range(w):
            if passable(x, y):
                flags[i] = 1
            i += 1
    return flags


def _distance_field(flags, w, h, goal):
    """从终点 BFS 出每格的**实际步数**距离（不看转弯）。

    这是比曼哈顿更强的 admissible/consistent 启发式：有墙/障碍时也能准确
    知道要绕多远，避免 A* 在长墙前展开一大片。
    """
    dist = [-1] * (w * h)
    gi = goal[1] * w + goal[0]
    dist[gi] = 0
    queue = deque([gi])
    while queue:
        i = queue.popleft()
        x, y = i % w, i // w
        nd = dist[i] + 1
        if y + 1 < h:
            j = i + w
            if dist[j] < 0 and flags[j]:
                dist[j] = nd
                queue.append(j)
        if x + 1 < w:
            j = i + 1
            if dist[j] < 0 and flags[j]:
                dist[j] = nd
                queue.append(j)
        if y > 0:
            j = i - w
            if dist[j] < 0 and flags[j]:
                dist[j] = nd
                queue.append(j)
        if x > 0:
            j = i - 1
            if dist[j] < 0 and flags[j]:
                dist[j] = nd
                queue.append(j)
    return dist


def find_path(grid, start, goal, turn_penalty=DEFAULT_TURN_PENALTY, log=None):
    """在 MapGrid 上用四邻接 A* 找路，返回压缩后的拐点序列或 None。

    只走 ``grid.passable()``（界内 + 道路 + 无障碍）；start/goal 缺失、越界、
    不可通行、不可达都返回 None 并打 warning（A4：不假装能跑）。
    """
    log = log or logger
    if start is None or goal is None:
        log.warning("寻路失败：缺起点或终点（start=%r goal=%r）", start, goal)
        return None
    if not grid.ready:
        log.warning("寻路失败：地图还没到")
        return None

    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if not grid.in_bounds(*start) or not grid.in_bounds(*goal):
        log.warning("寻路失败：起点或终点越界 start=%s goal=%s", start, goal)
        return None
    if not grid.passable(*start):
        log.warning("寻路失败：起点 %s 不可通行", start)
        return None
    if not grid.passable(*goal):
        log.warning("寻路失败：终点 %s 不可通行", goal)
        return None
    if start == goal:
        return [start]

    width = grid.width
    height = grid.height
    gx, gy = goal
    count = width * height
    flags = _passable_flags(grid)
    dist = _distance_field(flags, width, height, goal)
    if dist[start[1] * width + start[0]] < 0:
        log.warning("寻路失败：起点 %s 到终点 %s 不可达", start, goal)
        return None
    inf = float("inf")
    best = [inf] * (count * 4)      # 按 (格, 进入方向) 记最优代价
    prev = [-1] * (count * 4)       # 前一个状态 id；-1 表示由起点直入
    heap = []
    seq = 0

    # 第一步：从起点按 N→E→S→W 展开，无「上一方向」，不计转弯。
    for idx, (dx, dy, _) in enumerate(DIRECTIONS):
        x, y = start[0] + dx, start[1] + dy
        if x < 0 or x >= width or y < 0 or y >= height:
            continue
        if not flags[y * width + x]:
            continue
        state = ((y * width + x) * 4) + idx
        if 1.0 < best[state]:
            best[state] = 1.0
            prev[state] = -1
            h = dist[y * width + x]
            # 同 f 的 tie-break：优先 h 小（更靠近终点），避免在开阔图上摊大饼。
            heapq.heappush(heap, (1.0 + h, h, 1.0, seq, state))
            seq += 1

    goal_state = None
    while heap:
        _f, _h, cost, _n, state = heapq.heappop(heap)
        if cost != best[state]:
            continue
        cell = state >> 2
        last = state & 3
        x, y = cell % width, cell // width
        if x == gx and y == gy:
            goal_state = state
            break

        for idx, (dx, dy, _) in enumerate(DIRECTIONS):
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if not flags[ny * width + nx]:
                continue
            nstate = ((ny * width + nx) * 4) + idx
            new_cost = cost + 1.0
            if idx != last:
                new_cost += turn_penalty
            if new_cost < best[nstate]:
                best[nstate] = new_cost
                prev[nstate] = state
                h = dist[ny * width + nx]
                priority = new_cost + h
                heapq.heappush(heap, (priority, h, new_cost, seq, nstate))
                seq += 1

    if goal_state is None:
        log.warning("寻路失败：起点 %s 到终点 %s 不可达", start, goal)
        return None

    cells = [goal]
    state = goal_state
    while prev[state] != -1:
        state = prev[state]
        cell = state >> 2
        cells.append((cell % width, cell // width))
    cells.append(start)
    cells.reverse()
    return compress(cells)


def build_document(points, version, blocked=()):
    """拐点序列 → path.json 文档（schema/version/start/goal/moves/blocked）。"""
    points = [tuple(p) for p in points]
    if not points:
        raise ValueError("空路径不能生成 path 文档")
    blocked = sorted((int(x), int(y)) for x, y in blocked)
    return {
        "schema": DOCUMENT_SCHEMA,
        "version": str(version),
        "start": [points[0][0], points[0][1]],
        "goal": [points[-1][0], points[-1][1]],
        "moves": moves_from_points(points),
        "blocked": [[x, y] for x, y in blocked],
    }


def points_from_document(doc, grid=None):
    """按 moves 从 start 走回 goal，返回压缩拐点；格式或路径非法抛 ValueError。

    grid 给了就再校验每一步可通行、blocked 与当前障碍一致。
    """
    if not isinstance(doc, dict):
        raise ValueError("path 文档必须是对象")
    try:
        start = tuple(int(v) for v in doc["start"])
        goal = tuple(int(v) for v in doc["goal"])
        moves = doc["moves"]
    except (KeyError, TypeError, ValueError):
        raise ValueError("path 文档缺 start/goal/moves")
    if len(start) != 2 or len(goal) != 2:
        raise ValueError("start/goal 必须是两个整数")
    if not isinstance(moves, dict):
        raise ValueError("moves 必须是对象")

    cells = [start]
    cur = start
    seen = set()
    while cur != goal:
        if cur in seen:
            raise ValueError("path moves 成环")
        seen.add(cur)
        char = moves.get("%d,%d" % cur)
        if char not in DELTA:
            raise ValueError("path 在 %s 断开或方向非法：%r" % (cur, char))
        dx, dy = DELTA[char]
        nxt = (cur[0] + dx, cur[1] + dy)
        if grid is not None:
            if not grid.in_bounds(*nxt) or not grid.passable(*nxt):
                raise ValueError("path 经过不可通行格 %s" % (nxt,))
        cells.append(nxt)
        cur = nxt
    if grid is not None:
        blocked = sorted(tuple(int(v) for v in p) for p in doc.get("blocked", []))
        if blocked != sorted(grid.obstacles()):
            raise ValueError("path 的 blocked 与当前障碍不一致")
    return compress(cells)
