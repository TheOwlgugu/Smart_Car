# -*- coding: utf-8 -*-
"""主干入口：装配 + 事件循环。

    python3 -m user.main                     # 用 config.json 里的 current_target
    python3 -m user.main --uri ws://127.0.0.1:8082 --car-id car01
    python3 -m user.main --inject 5,5        # Start 之后 2 秒假装发现一个障碍（冒烟用）

Python 3.6 没有 asyncio.run，入口沿用 loop.run_until_complete。
"""
import argparse
import asyncio
import logging
import os
import socket
import sys
import time

from app.session import Session
from driver.network_client import NetworkClient
from driver.storage import Storage
from user.initialization import get_ws_uri, load_config

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)-12s %(message)s"
LOG_DATE = "%H:%M:%S"

#: Start 之后多久注入 --inject 指定的障碍（秒）
INJECT_DELAY = 2.0

#: tick 间隔：申领延迟上限
TICK_INTERVAL = 0.05

#: 多久打一条状态摘要
STATUS_EVERY = 15.0


def project_root():
    """smart_car 根目录（本文件的上一级的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Nano 端主程序")
    parser.add_argument("--uri", default=None, help="覆盖 config.json 里的 WebSocket 地址")
    parser.add_argument("--car-id", default=None, help="覆盖 config.json 里的 car_id")
    parser.add_argument("--inject", action="append", default=[],
                        metavar="X,Y", help="Start 之后注入一个障碍，可重复")
    parser.add_argument("--verbose", action="store_true", help="打开 DEBUG 日志（含每一帧）")
    return parser.parse_args(argv)


def setup_logging(verbose):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE,
        stream=sys.stdout,
    )
    # websockets 自己的日志比较吵，只在 debug 时要
    logging.getLogger("websockets").setLevel(
        logging.DEBUG if verbose else logging.WARNING)


def parse_injects(values, log):
    points = []
    for text in values:
        parts = text.replace(";", ",").split(",")
        if len(parts) != 2:
            log.warning("忽略格式不对的 --inject: %s", text)
            continue
        try:
            points.append((int(parts[0]), int(parts[1])))
        except ValueError:
            log.warning("忽略不是整数的 --inject: %s", text)
    return points


async def tick_loop(session, client, injects, log):
    started_at = None
    injected = not injects

    while True:
        now = time.monotonic()

        for frame in session.tick(now):
            await client.send(frame)

        # 冒烟用：Start 之后 2 秒注入障碍，触发 req → ack → push 全流程
        if not injected and session.round_state.running:
            if started_at is None:
                started_at = now
            elif now - started_at >= INJECT_DELAY:
                for x, y in injects:
                    for frame in session.add_obstacle(x, y, now):
                        await client.send(frame)
                injected = True
                log.info("已注入障碍 %s", injects)

        await asyncio.sleep(TICK_INTERVAL)


async def status_loop(session, client, log):
    while True:
        await asyncio.sleep(STATUS_EVERY)
        stats = session.stats
        log.info("状态 %s | 收 %d 发 %d push %d | 重连 %d",
                 session.snapshot(), stats["in"], stats["out"], stats["push"],
                 client.connects)


async def run(session, client, injects, log):
    background = [
        asyncio.ensure_future(tick_loop(session, client, injects, log)),
        asyncio.ensure_future(status_loop(session, client, log)),
    ]
    try:
        await client.run()
    finally:
        for task in background:
            task.cancel()


def new_event_loop():
    """显式建循环：Python 3.10+ 的 get_event_loop() 在没有当前循环时会报错。

    Python 3.6 上 new_event_loop + set_event_loop 同样是标准做法，
    比 asyncio.run 更保险（3.6 根本没有 asyncio.run）。
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.verbose)
    log = logging.getLogger("nano.main")

    config = load_config()
    uri = args.uri or get_ws_uri(config)
    car_id = (args.car_id or config.get("car_id")
              or ("car-" + socket.gethostname()))
    injects = parse_injects(args.inject, log)

    storage = Storage(project_root())
    storage.ensure()
    removed = storage.cleanup()
    if removed:
        log.info("清理了 %d 个残留临时文件", removed)

    session = Session(car_id, storage=storage)
    client = NetworkClient(
        uri,
        on_connect=lambda: session.on_connected(time.monotonic()),
        on_frame=lambda text: session.on_text(text, time.monotonic()),
        on_disconnect=lambda: session.on_disconnected(time.monotonic()),
    )

    log.info("carId=%s 目标=%s", car_id, uri)
    log.info("存储 %s", storage.describe())

    loop = new_event_loop()
    try:
        loop.run_until_complete(run(session, client, injects, log))
    except KeyboardInterrupt:
        print("\n[主干] 收到 Ctrl+C，退出")
        client.stop()
    finally:
        try:
            loop.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
