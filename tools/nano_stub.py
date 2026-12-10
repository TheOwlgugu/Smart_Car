"""
Nano 桩模块：假装是一台（或多台）小车，连上 Unity 的 WebSocket 服务器，
并且走完整的版本协商：req → ack → push。

用法：
    python tools/nano_stub.py                      # 1 台车，每 2 秒尝试提交一次障碍
    python tools/nano_stub.py --cars 3             # 3 台车，验证抢号/拒绝/批量合并
    python tools/nano_stub.py --cars 2 --claim-interval 0.3   # 高频提交，压测冲突路径

前提：Unity 已进入 Play 模式（服务器在 Start() 里起），端口默认 8082。

版本协议：
    车：{"cmd":"req","x":1,"n":1}       申领
    服：{"cmd":"ack","x":1,"n":1}       → 立刻 {"cmd":"push","Points":[...]}
    服：{"cmd":"no","x":1,"n":2}        号被占了，等下一条 meta 广播再试
"""
import argparse
import asyncio
import json
import random
import time

try:
    from websockets.asyncio.client import connect
except ImportError:
    from websockets import connect


def log(car_id, text):
    print("[%s] %s" % (car_id, text), flush=True)


def parse_version(text):
    try:
        major, minor = str(text).split(".")
        return int(major), int(minor)
    except Exception:
        return 1, 0


async def run_car(args, index):
    car_id = "%s%02d" % (args.id_prefix, index + 1)
    uri = "ws://%s:%d" % (args.host, args.port)

    while True:
        try:
            async with connect(uri, ping_interval=20, ping_timeout=20) as ws:
                log(car_id, "已连接 " + uri)
                await ws.send(json.dumps({"cmd": "hello", "carId": car_id}))

                state = {
                    "x": 1, "n": 0,          # 服务端当前大版本 / 已占用的最大小版本
                    "pending": False,        # 是否已经发了 req 在等回应
                    "pending_since": 0.0,
                    "running": False,
                    "paused": False,
                    "width": 0, "height": 0,
                    "obstacles": [],         # 本车已知的障碍（push 时整包发过去）
                }

                async def claim_loop():
                    while True:
                        await asyncio.sleep(args.claim_interval)
                        if not state["running"] or state["paused"]:
                            continue
                        if state["pending"] and time.monotonic() - state["pending_since"] < 3.0:
                            continue

                        state["pending"] = True
                        state["pending_since"] = time.monotonic()
                        n = state["n"] + 1
                        await ws.send(json.dumps({"cmd": "req", "x": state["x"], "n": n}))
                        log(car_id, "req %d.%d" % (state["x"], n))

                claim_task = asyncio.create_task(claim_loop())

                try:
                    async for frame in ws:
                        if frame.startswith("{"):
                            try:
                                msg = json.loads(frame)
                            except Exception:
                                log(car_id, "坏的 JSON: " + frame[:80])
                                continue

                            cmd = msg.get("cmd")

                            if cmd == "map":
                                state["width"] = msg.get("Width", 0)
                                state["height"] = msg.get("Height", 0)
                                cells = msg.get("Cells", [])
                                roads = sum(1 for c in cells if c & 16)
                                log(car_id, "MAP %dx%d cells=%d roads=%d" % (
                                    state["width"], state["height"], len(cells), roads))

                            elif cmd == "meta":
                                x, n = parse_version(msg.get("Version", "1.0"))
                                state["x"] = x
                                state["n"] = 0 if n == 0 else n
                                log(car_id, "META version=%s points=%d" % (
                                    msg.get("Version"), len(msg.get("Points", []))))

                            elif cmd == "ack":
                                state["x"] = msg.get("x", state["x"])
                                state["n"] = msg.get("n", state["n"])
                                state["pending"] = False
                                log(car_id, "ACK %d.%d -> push" % (state["x"], state["n"]))

                                if state["width"] > 0 and state["height"] > 0:
                                    ox = random.randrange(state["width"])
                                    oy = random.randrange(state["height"])
                                    state["obstacles"].append({"X": ox, "Y": oy, "type": 2})
                                    log(car_id, "发现障碍 (%d,%d)" % (ox, oy))

                                await ws.send(json.dumps({"cmd": "push", "Points": state["obstacles"]}))

                            elif cmd == "no":
                                state["x"] = msg.get("x", state["x"])
                                state["n"] = msg.get("n", state["n"])
                                state["pending"] = False
                                log(car_id, "NO %d.%d 已被占用" % (state["x"], state["n"]))
                                await asyncio.sleep(random.uniform(0.1, 0.3))

                            else:
                                log(car_id, "JSON " + frame[:120])
                            continue

                        command = frame.strip()
                        log(car_id, "COMMAND " + command)

                        if command == "Start":
                            state["running"] = True
                            state["paused"] = False
                        elif command == "P":
                            state["paused"] = True
                        elif command == "R":
                            state["paused"] = False
                        elif command == "End":
                            state["running"] = False
                            state["paused"] = False
                            state["pending"] = False
                finally:
                    claim_task.cancel()

        except asyncio.CancelledError:
            raise
        except Exception as e:
            log(car_id, "连接断开/失败: %s，2 秒后重连" % e)
            await asyncio.sleep(2)


async def main():
    parser = argparse.ArgumentParser(description="Nano 桩模块（含版本协商）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--cars", type=int, default=1)
    parser.add_argument("--id-prefix", default="car")
    parser.add_argument("--claim-interval", type=float, default=2.0,
                        help="每隔多久尝试提交一次障碍（秒）")
    args = parser.parse_args()

    print("连接 ws://%s:%d，%d 台车，Ctrl+C 退出" % (args.host, args.port, args.cars), flush=True)
    await asyncio.gather(*[run_car(args, i) for i in range(args.cars)])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("已退出", flush=True)
