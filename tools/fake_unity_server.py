# -*- coding: utf-8 -*-
"""假 Unity：在 PC 上复刻服务器端行为，不开 Unity 也能驱动真车代码。

它实现的是 Script/Net/ 那一侧：
    hello 登记、Send 广播 map+meta、Start/P/R/End、
    req → ack/no → push → 批次收口 → 广播 meta、
    申领 5 秒超时、掉线作废、新车上线补发快照。

用法：
    python -m tools.fake_unity_server --auto          # 车一连上就自动发图并 Start
    python -m tools.fake_unity_server --port 8082
    python -m tools.fake_unity_server --map "../Project N/Assets/MAPS/b.json"

交互命令（stdin）：
    s            发 map + meta
    g / p / r / e  Start / 暂停 / 继续 / End
    o X Y        服务器自己加一个障碍并广播新版本
    l            列出在线车辆
    q            退出
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time

import websockets

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-5s fake-unity  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("fake-unity")

BIT_N, BIT_E, BIT_S, BIT_W, BIT_R = 1, 2, 4, 8, 16
TYPE_START, TYPE_GOAL, TYPE_OBSTACLE = 0, 1, 2

DEFAULT_MAP = os.path.join("..", "Project N", "Assets", "MAPS", "b.json")
DEFAULT_META = os.path.join("..", "Project N", "Assets", "MAPS", "META", "b_M.json")


# ---------------- 数据加载 ----------------

def read_terrain(path):
    """读可读格式（Unity 的 .json）或掩码格式，返回 (w, h, masks)。"""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    width = int(data["Width"])
    height = int(data["Height"])
    cells = data.get("Cells") or []

    if cells and isinstance(cells[0], dict):
        masks = [_encode_cell(cell) for cell in cells]
    else:
        masks = [int(cell) for cell in cells]

    if len(masks) != width * height:
        raise ValueError("Cells 长度 %d != %d" % (len(masks), width * height))

    return width, height, masks


def _encode_cell(cell):
    if not cell.get("R"):
        return 0
    value = BIT_R
    if cell.get("N"):
        value |= BIT_N
    if cell.get("E"):
        value |= BIT_E
    if cell.get("S"):
        value |= BIT_S
    if cell.get("W"):
        value |= BIT_W
    return value


def read_meta(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    points = []
    for point in data.get("Points") or []:
        points.append({"X": int(point["X"]), "Y": int(point["Y"]),
                       "type": int(point["type"])})

    return {"Version": data.get("Version") or "1.0", "Points": points}


def fallback_terrain():
    """找不到 Unity 地图时的兜底：12×12，中间一排墙。"""
    width, height = 12, 12
    walls = set()
    for y in range(3, 9):
        walls.add((6, y))
    masks = []
    for y in range(height):
        for x in range(width):
            if (x, y) in walls:
                masks.append(0)
                continue
            value = BIT_R
            if y + 1 < height:
                value |= BIT_N
            if x + 1 < width:
                value |= BIT_E
            if y - 1 >= 0:
                value |= BIT_S
            if x - 1 >= 0:
                value |= BIT_W
            masks.append(value)
    return width, height, masks


def fallback_meta():
    return {"Version": "1.0",
            "Points": [{"X": 1, "Y": 1, "type": TYPE_START},
                       {"X": 10, "Y": 10, "type": TYPE_GOAL}]}


def parse_major(text):
    try:
        return max(1, int(str(text).split(".")[0]))
    except (ValueError, IndexError):
        return 1


# ---------------- 仲裁器（VersionArbiter.cs 的复刻） ----------------

class Arbiter(object):
    MAX_CLAIMS = 8
    CLAIM_TIMEOUT = 5.0

    def __init__(self, version_x=1):
        self.version_x = version_x
        self.next_n = 1
        self.batch_open = False
        self.merged = 0
        self.claims = {}          # car -> (n, deadline)

    def request(self, car, x, n, now):
        if x != self.version_x:
            return "no", self.version_x, self.next_n - 1

        if not self.batch_open:
            self.batch_open = True
            self.next_n = 1
            self.merged = 0

        if n != self.next_n or len(self.claims) >= self.MAX_CLAIMS or car in self.claims:
            return "no", self.version_x, self.next_n - 1

        self.claims[car] = (n, now + self.CLAIM_TIMEOUT)
        self.next_n = n + 1
        return "ack", self.version_x, n

    def push(self, car, points):
        """返回 (accepted, 新大版本或 None)。"""
        if car not in self.claims:
            return False, None

        del self.claims[car]
        self.merged += len([p for p in points if p.get("type") == TYPE_OBSTACLE])
        return True, self._try_close()

    def disconnect(self, car):
        if car in self.claims:
            del self.claims[car]
            return True, self._try_close()
        return False, None

    def tick(self, now):
        expired = [c for c, (_, deadline) in self.claims.items() if now >= deadline]
        for car in expired:
            log.warning("申领超时: %s", car)
            del self.claims[car]
        return self._try_close() if expired else None

    def _try_close(self):
        if not self.batch_open or self.claims:
            return None
        self.batch_open = False
        if self.merged <= 0:
            self.next_n = 1
            return None
        self.version_x += 1
        self.next_n = 1
        self.merged = 0
        return self.version_x


# ---------------- 服务器 ----------------

class FakeUnity(object):
    def __init__(self, terrain, meta, auto=False):
        self.width, self.height, self.masks = terrain
        self.meta = meta
        self.auto = auto
        self.arbiter = Arbiter(parse_major(meta.get("Version")))
        self.cars = {}            # ws -> {"name":..., "addr":..., "joined":...}
        self.auto_started = False

    # ---- 帧 ----

    def map_frame(self):
        return json.dumps({"cmd": "map", "Width": self.width, "Height": self.height,
                           "Cells": self.masks}, separators=(",", ":"))

    def meta_frame(self):
        return json.dumps({"cmd": "meta", "Version": self.meta["Version"],
                           "Points": self.meta["Points"]}, separators=(",", ":"))

    # ---- 发送 ----

    async def broadcast(self, frame):
        sent = 0
        for ws in list(self.cars):
            try:
                await ws.send(frame)
                sent += 1
            except Exception:
                pass
        log.info("广播 %d 台：%s", sent, frame[:100])
        return sent

    async def send_map_meta(self):
        await self.broadcast(self.map_frame())
        await self.broadcast(self.meta_frame())

    async def broadcast_meta(self):
        self.meta["Version"] = "%d.0" % self.arbiter.version_x
        log.info("批次收口 → 大版本 %s", self.meta["Version"])
        await self.broadcast(self.meta_frame())

    # ---- 连接 ----

    def _name(self, ws):
        info = self.cars.get(ws)
        if not info:
            return "unknown"
        return info["name"] or info["addr"]

    async def handler(self, ws, path=None):
        addr = getattr(getattr(ws, "remote_address", None), "__str__", lambda: "?")()
        self.cars[ws] = {"name": None, "addr": "car-" + addr, "joined": time.monotonic()}
        log.info("连接建立 %s", addr)

        try:
            async for message in ws:
                await self._on_message(ws, message)
        except Exception as exc:
            log.warning("连接异常 %s: %s", addr, exc)
        finally:
            info = self.cars.pop(ws, None)
            log.info("连接断开 %s（%s）", addr, info["name"] if info else "?")
            if info and info["name"]:
                _, version = self.arbiter.disconnect(info["name"])
                if version:
                    await self.broadcast_meta()

    async def _on_message(self, ws, message):
        if not isinstance(message, str) or not message.startswith("{"):
            log.info("收到非 JSON 帧: %r", message[:80])
            return

        try:
            data = json.loads(message)
        except ValueError:
            log.warning("坏 JSON: %s", message[:80])
            return

        cmd = data.get("cmd")

        if cmd == "hello":
            name = data.get("carId") or self.cars[ws]["addr"]
            self.cars[ws]["name"] = name
            log.info("车辆登记 → %s", name)
            await self._maybe_auto()
            return

        name = self._name(ws)

        if cmd == "req":
            kind, x, n = self.arbiter.request(name, int(data.get("x", 0)),
                                              int(data.get("n", 0)), time.monotonic())
            frame = json.dumps({"cmd": kind, "x": x, "n": n}, separators=(",", ":"))
            log.info("req %s.%s <- %s → %s %s.%s",
                     data.get("x"), data.get("n"), name, kind, x, n)
            await ws.send(frame)
            return

        if cmd == "push":
            points = data.get("Points") or []
            accepted, version = self.arbiter.push(name, points)
            if not accepted:
                log.warning("push 被忽略（没有有效申领）<- %s", name)
                return
            log.info("push %d 点 <- %s", len(points), name)
            new_points = [p for p in points if p.get("type") == TYPE_OBSTACLE]
            for point in new_points:
                key = (int(point["X"]), int(point["Y"]))
                if key not in [(q["X"], q["Y"]) for q in self.meta["Points"]
                               if q["type"] == TYPE_OBSTACLE]:
                    self.meta["Points"].append({"X": key[0], "Y": key[1],
                                                "type": TYPE_OBSTACLE})
            if version:
                await self.broadcast_meta()
            return

        log.info("未知 cmd: %s", cmd)

    async def _maybe_auto(self):
        if not self.auto or self.auto_started:
            return
        self.auto_started = True
        log.info("自动流程：1 秒后 Send，再 1 秒后 Start")
        await asyncio.sleep(1.0)
        await self.send_map_meta()
        await asyncio.sleep(1.0)
        await self.broadcast("Start")

    # ---- 定时器 ----

    async def tick_loop(self):
        while True:
            await asyncio.sleep(0.1)
            version = self.arbiter.tick(time.monotonic())
            if version:
                await self.broadcast_meta()

    # ---- 交互 ----

    async def handle_line(self, line):
        parts = line.split()
        if not parts:
            return True
        cmd = parts[0].lower()

        if cmd in ("q", "quit", "exit"):
            return False
        if cmd == "s":
            await self.send_map_meta()
        elif cmd == "g":
            await self.broadcast("Start")
        elif cmd == "p":
            await self.broadcast("P")
        elif cmd == "r":
            await self.broadcast("R")
        elif cmd == "e":
            await self.broadcast("End")
        elif cmd == "l":
            for ws, info in self.cars.items():
                log.info("  %s (%s) 在线 %.0fs", info["name"] or info["addr"],
                         info["addr"], time.monotonic() - info["joined"])
        elif cmd == "o" and len(parts) >= 3:
            x, y = int(parts[1]), int(parts[2])
            self.meta["Points"].append({"X": x, "Y": y, "type": TYPE_OBSTACLE})
            self.arbiter.version_x += 1
            await self.broadcast_meta()
        else:
            log.info("未知命令: %s", line)
        return True

    async def stdin_loop(self, loop):
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                return
            if not await self.handle_line(line.strip()):
                return


async def serve(args):
    if args.map and os.path.exists(args.map):
        terrain = read_terrain(args.map)
        log.info("地图来自 %s（%dx%d）", args.map, terrain[0], terrain[1])
    else:
        terrain = fallback_terrain()
        log.warning("找不到 %s，用内置 12x12 兜底地图", args.map)

    if args.meta and os.path.exists(args.meta):
        meta = read_meta(args.meta)
        log.info("_M 来自 %s（版本 %s，%d 点）", args.meta, meta["Version"], len(meta["Points"]))
    else:
        meta = fallback_meta()
        log.warning("找不到 %s，用内置起点/终点", args.meta)

    unity = FakeUnity(terrain, meta, auto=args.auto)

    async with websockets.serve(unity.handler, "0.0.0.0", args.port):
        log.info("监听 ws://0.0.0.0:%d", args.port)
        loop = asyncio.get_event_loop()
        ticker = asyncio.ensure_future(unity.tick_loop())
        reader = asyncio.ensure_future(unity.stdin_loop(loop))
        try:
            await asyncio.wait([ticker, reader])
        finally:
            ticker.cancel()
            reader.cancel()


def _new_loop():
    """显式建循环：Python 3.10+ 的 get_event_loop() 在没有当前循环时会报错。"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop


def main():
    parser = argparse.ArgumentParser(description="假 Unity 服务器")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--auto", action="store_true",
                        help="车一连上就自动 Send + Start")
    parser.add_argument("--map", default=DEFAULT_MAP)
    parser.add_argument("--meta", default=DEFAULT_META)
    args = parser.parse_args()

    loop = _new_loop()
    try:
        loop.run_until_complete(serve(args))
    except KeyboardInterrupt:
        print("\n[fake-unity] 退出")
    finally:
        loop.close()


if __name__ == "__main__":
    main()
