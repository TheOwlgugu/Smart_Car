# -*- coding: utf-8 -*-
"""主干入口：装配 + 事件循环。

    python3 -m user.main                       # 用 config.json 里的 current_target
    python3 -m user.main --uri ws://127.0.0.1:8082 --car-id car01
    python3 -m user.main --inject 5,5          # Start 之后 2 秒假装发现一个障碍（冒烟用）
    python3 -m user.main --bench-speed 0.15    # 台架定速直行（S3a；默认 0 = 不动）
    # vision.enabled=true 时另起 YOLO 视觉子进程（M3b，配置见 yolo-vision.md §7）

S3a（2026-12-11）：串口线程接进主循环。速度源暂时是 `user/bench_drive.py`，
S3b 会换成 `app/motion.Motion`，本文件的装配结构不变。

停车语义（Nanodocs 的 Nano/car-motion.md §6，C1–C4 已拍板）：

    每 tick 下发当前帧  → serial.set_frame()（看门狗只认"最近 0.3 秒收到帧"，所以每拍都发）
    P / End           → **先**置停车帧，**再**进 Session（C3）
    ws 断线            → on_disconnect 里同步 set_idle()（C2，不指望 STM32）
    串口 fatal         → 每 tick 检查，报错退出并提示"拨 EN"（退出码 3）

退出码：0 正常 / 2 配置或串口问题 / 3 串口 I/O 异常（车可能还在动，立刻拨 EN）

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
from driver import car_base
from driver.serial_driver import SerialDriver, SerialUnavailable
from driver.storage import Storage
from user.bench_drive import BenchDrive
from user.initialization import get_ws_uri, load_config

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)-12s %(message)s"
LOG_DATE = "%H:%M:%S"

#: Start 之后多久注入 --inject 指定的障碍（秒）
INJECT_DELAY = 2.0

#: tick 间隔：申领延迟上限
TICK_INTERVAL = 0.05

#: 多久打一条状态摘要
STATUS_EVERY = 15.0

#: 退出码
EXIT_OK = 0
EXIT_USAGE = 2          # 配置 / 车驱动 / 串口打不开（且要求动车）
EXIT_SERIAL_FATAL = 3   # 串口 I/O 异常：车可能还在跑

#: 缺省值（config.json 里没写时用）
DEFAULT_CAR_MODE = "wheeltec_r550"
DEFAULT_PORT = "/dev/ttycar"
DEFAULT_BAUDRATE = 115200
DEFAULT_MAX_SPEED = 0.5
DEFAULT_WATCHDOG = 0.3

logger = logging.getLogger("nano.main")


def project_root():
    """smart_car 根目录（本文件的上一级的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Nano 端主程序")
    parser.add_argument("--uri", default=None, help="覆盖 config.json 里的 WebSocket 地址")
    parser.add_argument("--car-id", default=None, help="覆盖 config.json 里的 car_id")
    parser.add_argument("--inject", action="append", default=[],
                        metavar="X,Y", help="Start 之后注入一个障碍，可重复")
    parser.add_argument("--bench-speed", type=float, default=0.0, metavar="MPS",
                        help="台架定速直行的线速度，默认 0（不动）。只用于冒烟")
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


def speed_limit(motion, caps):
    """速度上限：config 的 max_speed 与车插件声明的 CAPS.max_speed 取小。"""
    configured = float(motion.get("max_speed") or DEFAULT_MAX_SPEED)
    declared = getattr(caps, "max_speed", None)
    if declared is None:
        return configured
    return min(configured, float(declared))


def may_drive(session):
    """这一拍允不允许动：在跑、没暂停、且图和点都到齐（degraded 时不动）。"""
    state = session.round_state
    return state.running and not state.degraded


# ---------------- 速度 → 串口 ----------------


class DriveOutput(object):
    """速度源、车插件、串口之间的胶水。

    只做三件事：把 `(vx, vy, wz)` 编成字节、交给 `serial`、在"不许动"时置停车帧。
    没接串口（PC 上只跑网络）时退化成空实现，其余逻辑照跑。
    """

    def __init__(self, car, serial, bench, link=None, log=None):
        self._car = car
        self._serial = serial
        self._link = link
        self.bench = bench
        self._log = log or logger
        self._moving = False

    @property
    def fatal(self):
        return None if self._serial is None else self._serial.fatal

    def tick(self, now, allowed):
        """主循环每 50ms 调一次。

        **每拍都必须 set_frame**：`serial_driver` 的看门狗只认"最近 `watchdog` 秒内
        收到过新帧"，省掉重复帧会让它在 0.3 秒后自己切到停车帧——车走不起来。
        """
        if not allowed or not self.bench.enabled:
            self.idle()
            return

        vx, vy, wz = self.bench.tick(now)
        self._write(vx, vy, wz)

    def idle(self):
        """立刻要求停车（并持续发停车帧）。重复调用无害。"""
        if self._moving:
            self._moving = False
            self._log.info("已置停车帧")
        if self._serial is not None:
            self._serial.set_idle()

    def shutdown(self):
        """退出前：先停，再关串口（`stop()` 自己还会补发几帧停车帧）。"""
        self.idle()
        if self._serial is not None:
            self._serial.stop()

    def _write(self, vx, vy, wz):
        if self._serial is None:
            return
        if not self._moving:
            self._moving = True
            self._log.info("开始下发速度 vx=%.2f m/s wz=%.2f rad/s（台架定速直行）",
                           vx, wz)
        self._serial.set_frame(self._car.encode_velocity(vx, vy, wz))

    def snapshot(self):
        if self._serial is None:
            return "底盘 未接（只跑网络）| %s" % self.bench.snapshot()
        text = "底盘 tx=%d" % self._serial.tx_frames
        if self._link is not None:
            link = self._link.stats()
            age = link["age"]
            text += " rx=%d dropped=%d 遥测龄=%s" % (
                link["rx"], link["dropped"],
                "无" if age is None else "%.1fs" % age)
        return "%s | %s" % (text, self.bench.snapshot())


# ---------------- 事件循环 ----------------


async def tick_loop(session, client, injects, drive, log, vision=None):
    started_at = None
    injected = not injects

    while True:
        now = time.monotonic()

        for frame in session.tick(now):
            await client.send(frame)

        drive.tick(now, may_drive(session))

        # M3b：视觉只经 Session.add_obstacle() 注入；返回值仍由网络层发。
        if vision is not None:
            try:
                cells = vision.tick(session, now)
            except Exception as exc:      # 视觉故障不许掐断主循环/停车
                log.exception("视觉桥接异常（本拍跳过，主循环继续）：%s", exc)
                cells = []
            for x, y in cells:
                for frame in session.add_obstacle(x, y, now):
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

        # 串口线程挂了：车可能还在按最后一帧跑，立刻报出来并退出
        if drive.fatal is not None:
            log.critical("串口 I/O 异常退出：%s", drive.fatal)
            log.critical("车可能仍在按最后速度行驶，请立刻拨底盘 EN 开关停车")
            client.stop()
            return

        await asyncio.sleep(TICK_INTERVAL)


async def status_loop(session, client, drive, log, vision=None):
    while True:
        await asyncio.sleep(STATUS_EVERY)
        stats = session.stats
        vision_text = "" if vision is None else " | 视觉 %s" % vision.snapshot()
        log.info("状态 %s | 收 %d 发 %d push %d | 重连 %d | %s%s",
                 session.snapshot(), stats["in"], stats["out"], stats["push"],
                 client.connects, drive.snapshot(), vision_text)


async def run(session, client, injects, drive, log, vision=None):
    background = [
        asyncio.ensure_future(tick_loop(session, client, injects, drive, log, vision)),
        asyncio.ensure_future(status_loop(session, client, drive, log, vision)),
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


# ---------------- 装配 ----------------


def apply_command(bench, command, now):
    """把网络命令翻译成速度源的许可状态。

    只在 `Session` 处理完之后调：停车帧已经在 `on_frame` 里先发出去了（C3）。
    """
    if command == "start":
        bench.arm(now)
    elif command == "r":
        bench.resume(now)
    elif command == "p":
        bench.pause(now)
    elif command == "end":
        bench.stop(now)


def make_on_frame(session, drive, log):
    """包一层 `Session.on_text`，在命令帧前后插入底盘动作。"""

    def on_frame(text):
        now = time.monotonic()
        command = None
        if not text.startswith("{"):
            command = text.strip().lower()
            # C3：`End` 先发 0、再清路径；`P` 同理（暂停必须立刻停）。
            # 这两步都在进 Session 之前做，所以"先发 0"不会被状态机拖在后面。
            if command in ("p", "end"):
                drive.idle()

        frames = session.on_text(text, now)

        if command is not None:
            apply_command(drive.bench, command, now)
            if command in ("p", "end") and drive.bench.enabled:
                log.info("命令 %s：停车帧已下发，速度源置为不允许动", text.strip())

        return frames

    return on_frame


def build_serial(car, motion, log, factory=None):
    """按配置造串口驱动（不 start）。返回 (serial, link)。"""
    link = car_base.ChassisLink(car)
    maker = factory or SerialDriver
    serial = maker(
        motion.get("port") or DEFAULT_PORT,
        int(motion.get("baudrate") or DEFAULT_BAUDRATE),
        watchdog=float(motion.get("watchdog") or DEFAULT_WATCHDOG),
        idle_frame=car.encode_idle(),
        on_chunk=link.feed,
        log=log,
    )
    return serial, link


def build_vision(config, motion, log, factory=None):
    """vision.enabled=true 才装配；关时返回 None，不导入 torch/cv2、不起进程。"""
    vision_config = config.get("vision") or {}
    if not isinstance(vision_config, dict):
        raise ValueError("vision 配置必须是对象")
    if not vision_config.get("enabled", False):
        return None
    if factory is None:
        from vision.bridge import VisionBridge
        factory = VisionBridge
    cell_size = motion.get("cell_size")
    if cell_size is None:
        cell_size = 1.0
    return factory(vision_config, project_root(), cell_size=cell_size, log=log)


def main(argv=None, config=None, client_factory=None, serial_factory=None,
         storage=None, vision_factory=None):
    """装配并跑起来。

    `config` / `client_factory` / `serial_factory` / `storage` / `vision_factory` 只给单测注入用：
    PC 上没装 websockets 时，`NetworkClient` 仍然只在真正跑的时候才 import。
    """
    args = parse_args(argv)
    setup_logging(args.verbose)
    log = logging.getLogger("nano.main")

    if client_factory is None:
        try:
            from driver.network_client import NetworkClient
        except ImportError as exc:
            log.error("没有 websockets：%s", exc)
            log.error("  Nano 上先 source ~/yolo_env/bin/activate 再跑（见 nano-handoff §5.1）")
            return EXIT_USAGE
        client_factory = NetworkClient

    config = load_config() if config is None else config
    uri = args.uri or get_ws_uri(config)
    car_id = (args.car_id or config.get("car_id")
              or ("car-" + socket.gethostname()))
    motion = config.get("motion") or {}
    injects = parse_injects(args.inject, log)

    try:
        car = car_base.load_car_driver(
            motion.get("car_mode") or DEFAULT_CAR_MODE, motion, log)
    except car_base.CarDriverError as exc:
        log.error("车驱动加载失败：%s", exc)
        return EXIT_USAGE

    bench = BenchDrive(args.bench_speed, max_speed=speed_limit(motion, car.CAPS))
    if bench.clamped:
        log.warning("--bench-speed %.2f 超过上限，已夹到 %.2f m/s",
                    args.bench_speed, bench.speed)

    storage = Storage(project_root()) if storage is None else storage
    storage.ensure()
    removed = storage.cleanup()
    if removed:
        log.info("清理了 %d 个残留临时文件", removed)

    session = Session(car_id, storage=storage)

    serial = None
    link = None
    try:
        serial, link = build_serial(car, motion, log, serial_factory)
        serial.start()
    except SerialUnavailable as exc:
        serial = None
        link = None
        if bench.enabled:
            log.error("串口打不开：%s", exc)
            log.error("已要求台架定速直行，但串口不可用 —— 无法动车，退出")
            return EXIT_USAGE
        log.error("串口打不开：%s", exc)
        log.warning("本次只跑网络，车不会动（要动车先修串口：见 nano-handoff §7）")

    drive = DriveOutput(car, serial, bench, link=link, log=log)

    boot = float(getattr(car, "boot_ignore_seconds", 0.0) or 0.0)
    if boot > 0:
        log.warning("底盘开机头 %.0f 秒会丢弃串口指令：刚上电的话请等够时间再按 Start", boot)

    log.info("carId=%s 目标=%s", car_id, uri)
    log.info("存储 %s", storage.describe())
    log.info("车 %s：%s，速度上限 %.2f m/s", car.MODE,
             "可横移" if car.CAPS.holonomic else "不可横移",
             speed_limit(motion, car.CAPS))
    if bench.enabled:
        log.warning("台架定速直行已启用：Start 后车会以 %.2f m/s 一直走，"
                    "只有 P / End / 断网会停（没有终点判定）", bench.speed)
    else:
        log.info("速度源未启用（--bench-speed 0）：Start 后车不会动，等 M2 接寻路")

    client = client_factory(
        uri,
        on_connect=lambda: session.on_connected(time.monotonic()),
        on_frame=make_on_frame(session, drive, log),
        on_disconnect=lambda: _on_disconnect(session, drive, log),
    )

    vision = None
    try:
        vision = build_vision(config, motion, log, vision_factory)
    except Exception as exc:
        log.error("视觉装配失败，已关闭视觉（网络/运动照常）：%s", exc)
    if vision is not None:
        try:
            vision.start()
        except Exception as exc:
            log.error("视觉子进程启动失败，已关闭视觉（网络/运动照常）：%s", exc)
            try:
                vision.stop()
            except Exception:
                pass
            vision = None

    loop = None
    try:
        loop = new_event_loop()
        loop.run_until_complete(run(session, client, injects, drive, log, vision))
    except KeyboardInterrupt:
        print("\n[主干] 收到 Ctrl+C，先停车再退出")
        client.stop()
    finally:
        drive.shutdown()
        if vision is not None:
            try:
                vision.stop()
            except Exception as exc:
                log.warning("停止视觉失败：%s", exc)
        if loop is not None:
            try:
                loop.close()
            except Exception:
                pass

    if drive.fatal is not None:
        return EXIT_SERIAL_FATAL
    return EXIT_OK


def _on_disconnect(session, drive, log):
    """ws 断了：先发 0（C2），再把速度源置为不允许动，最后让会话层清掉"这一轮可信"。

    顺序是有意的：固件没有指令超时，断开那一刻车正按最后速度在跑，所以第一件事就是发 0。
    速度源也一起收掉 —— 重连后服务器会补发 `map` + `meta`，若还 armed，车会**自己重新起步**，
    现场没人按任何按钮就动车是绝对不能接受的；恢复要显式按 `R`（或重新 `Start`）。
    """
    drive.idle()
    drive.bench.pause()
    session.on_disconnected(time.monotonic())
    log.warning("网络断开：已下发停车帧；恢复需要按 R（或重新 Start）")


if __name__ == "__main__":
    sys.exit(main())
