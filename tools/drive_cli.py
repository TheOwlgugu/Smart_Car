# -*- coding: utf-8 -*-
"""底盘台架直驱 / 标定工具（S1）。**不联网，不依赖 Unity。**

用法::

    python3 -m tools.drive_cli --monitor
    python3 -m tools.drive_cli --raw 0.2 0.4
    python3 -m tools.drive_cli --straight 1.0 --speed 0.2
    python3 -m tools.drive_cli --cells 3 --speed 0.2
    python3 -m tools.drive_cli --arc 0.5 90 --speed 0.2

设计约定（docs/motion-v1.md §9）：

- 所有模式都在结束时发停车帧，Ctrl+C 也发；
- 底盘开机屏蔽期内发指令没用，默认等到过了再发（``--skip-wait`` 可跳过）；
- 里程计是**速度积分**，只用于"走够长度就停"，不保证精度 —— 真距离拿尺子量；
- 具体车的帧格式由 ``asset/<car_mode>.py`` 决定，这里不认识协议。

标定流程（S1 的验收动作）：

1. ``--cells 3 --speed 0.2``，量出实际位移 L；
2. 若 L 与 ``3 * cell_size`` 差得多，说明 cell_size 或速度系数要改；
3. 日志里的"实测/指令速度比"告诉你底盘偏快还是偏慢。
"""
import argparse
import json
import logging
import math
import os
import sys
import time

from driver import car_base
from driver.serial_driver import SerialDriver, SerialUnavailable

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(message)s"
LOG_DATE = "%H:%M:%S"

#: 遥测打印间隔
PRINT_EVERY = 0.2

#: 控制循环周期
LOOP_PERIOD = 0.02

#: 遥测断流多久判定底盘失联，单位秒
TELEMETRY_TIMEOUT = 1.0

#: 超时保护：(预计耗时 * 倍数) + 余量
TIMEOUT_FACTOR = 2.0
TIMEOUT_MARGIN = 5.0

DEFAULT_SPEED = 0.2
DEFAULT_CELL_SIZE = 1.0
DEFAULT_PORT = "/dev/ttyTHS1"

logger = logging.getLogger("drive")


# ---------------- 配置 ----------------

def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_motion_config():
    """读 user/config.json 的 motion 段；缺文件或缺字段都退回默认值。"""
    path = os.path.join(project_root(), "user", "config.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (IOError, OSError, ValueError):
        return {}
    section = data.get("motion")
    return section if isinstance(section, dict) else {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="底盘台架直驱 / 标定（不联网）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：--cells 3 --speed 0.2  走 3 格；--arc 0.5 90 沿半径 0.5 m 转 90 度")

    parser.add_argument("--port", default=None, help="串口设备，默认取 config 的 motion.port")
    parser.add_argument("--baud", type=int, default=None, help="波特率，默认 115200")
    parser.add_argument("--car-mode", default=None, help="车驱动插件名，默认取 config")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="线速度 m/s")
    parser.add_argument("--cell-size", type=float, default=None, help="1 格多少米，默认取 config")
    parser.add_argument("--skip-wait", action="store_true", help="不等待底盘开机屏蔽期")
    parser.add_argument("--verbose", action="store_true", help="打印每一帧下行指令")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--monitor", action="store_true", help="只读遥测，不动车")
    group.add_argument("--raw", nargs="+", type=float, metavar="V",
                       help="直接下发 vx [wz]（rad/s），配合 --sec")
    group.add_argument("--straight", type=float, metavar="米", help="直行指定距离")
    group.add_argument("--cells", type=float, metavar="格", help="直行指定格数")
    group.add_argument("--arc", nargs=2, type=float, metavar=("半径米", "角度度"),
                       help="沿圆弧行驶，角度为正表示逆时针")

    parser.add_argument("--sec", type=float, default=3.0, help="--raw 的持续时间")
    parser.add_argument("--monitor-sec", type=float, default=5.0, help="--monitor 的持续时间")
    return parser.parse_args(argv)


def setup_logging(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format=LOG_FORMAT, datefmt=LOG_DATE, stream=sys.stdout)


# ---------------- 里程计 ----------------

class Odometer(object):
    """速度积分。只用于"走够多少就停"，不做定位。"""

    def __init__(self):
        self.distance = 0.0        # 沿车头方向累计，m
        self.yaw = 0.0             # 累计转角，rad（逆时针为正）
        self.speed_sum = 0.0
        self.speed_count = 0
        self._last = None
        self._last_ts = 0.0

    def update(self, telemetry):
        """有新遥测就积一次；返回是否消费了新帧。"""
        if telemetry is None or telemetry is self._last:
            return False

        now = time.monotonic()
        if self._last is not None:
            dt = now - self._last_ts
            if 0.0 < dt < 0.5:                      # 跳变（卡顿/重连）不算积分
                self.distance += telemetry.vx * dt
                self.yaw += telemetry.wz * dt
                self.speed_sum += telemetry.vx
                self.speed_count += 1

        self._last = telemetry
        self._last_ts = now
        return True

    @property
    def mean_speed(self):
        return self.speed_sum / self.speed_count if self.speed_count else 0.0

    def reset(self):
        self.distance = 0.0
        self.yaw = 0.0
        self.speed_sum = 0.0
        self.speed_count = 0


# ---------------- 显示 ----------------

def wait_boot(seconds):
    if seconds <= 0:
        return
    print("底盘开机 %.0f 秒内会丢弃串口数据，等待中……（Ctrl+C 可退出）" % seconds)
    deadline = time.monotonic() + seconds
    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            break
        sys.stdout.write("\r  还有 %4.1f 秒" % remain)
        sys.stdout.flush()
        time.sleep(min(1.0, remain))
    sys.stdout.write("\r" + " " * 24 + "\r")
    print("可以开始发指令了")


def describe(telemetry, odometer, elapsed):
    if telemetry is None:
        return "等待遥测……"
    return ("%6.2fs | 实测 %+0.3f m/s  w%+0.3f rad/s | 里程 %0.3f m  %+0.1f° | "
            "电池 %0.2f V%s" % (
                elapsed, telemetry.vx, telemetry.wz,
                odometer.distance, math.degrees(odometer.yaw),
                telemetry.voltage,
                "" if telemetry.enabled else "  [底盘失能]"))


def show(text):
    """原地刷新一行。补空格盖掉上一行的残留。"""
    sys.stdout.write("\r" + text.ljust(96))
    sys.stdout.flush()


# ---------------- 各模式 ----------------

def run(args, driver, car, link, odometer):
    """按模式跑，返回 (是否正常完成, 说明)。"""
    started = time.monotonic()

    if args.monitor:
        deadline = started + args.monitor_sec
        while time.monotonic() < deadline:
            odometer.update(link.telemetry)
            show(describe(link.telemetry, odometer, time.monotonic() - started))
            if link.telemetry is None and time.monotonic() - started > 3.0:
                return False, "3 秒内没有任何遥测：检查接线 / 波特率 / 底盘是否上电"
            time.sleep(LOOP_PERIOD)
        print("")
        return True, "监视结束"

    if args.raw:
        vx = args.raw[0]
        wz = args.raw[1] if len(args.raw) > 1 else 0.0
        return _drive_for(args.sec, vx, wz, args, driver, car, link, odometer, started)

    if args.straight is not None or args.cells is not None:
        target = args.straight if args.straight is not None else args.cells * args.cell_size
        return _drive_until_distance(target, args, driver, car, link, odometer, started)

    radius, degrees = args.arc
    return _drive_until_heading(radius, degrees, args, driver, car, link, odometer, started)


def _check_health(driver, link):
    """返回错误说明；正常返回 None。"""
    if driver.fatal:
        return "串口坏了：%s" % driver.fatal
    if link.telemetry_age is not None and link.telemetry_age > TELEMETRY_TIMEOUT:
        return "遥测断了超过 %.0f 秒" % TELEMETRY_TIMEOUT
    return None


def _drive_for(seconds, vx, wz, args, driver, car, link, odometer, started):
    args.effective_speed = vx
    label = "直发 vx=%+.2f m/s wz=%+.2f rad/s" % (vx, wz)
    logger.info("%s，持续 %.1f 秒", label, seconds)
    deadline = started + seconds
    while time.monotonic() < deadline:
        driver.set_frame(car.encode_velocity(vx, 0.0, wz))
        odometer.update(link.telemetry)
        show(describe(link.telemetry, odometer, time.monotonic() - started))
        problem = _check_health(driver, link)
        if problem:
            print("")
            return False, problem
        time.sleep(LOOP_PERIOD)
    print("")
    return True, label


def _drive_until_distance(target, args, driver, car, link, odometer, started):
    speed = args.speed
    expected = abs(target) / max(speed, 1e-3)
    deadline = started + expected * TIMEOUT_FACTOR + TIMEOUT_MARGIN
    direction = 1.0 if target >= 0 else -1.0

    logger.info("直行 %.2f m（%.0f 格 × %.2f m），速度 %.2f m/s，预计 %.1f 秒",
                abs(target), abs(target) / max(args.cell_size, 1e-6), args.cell_size,
                speed, expected)

    odometer.reset()
    while abs(odometer.distance) < abs(target):
        if time.monotonic() > deadline:
            print("")
            return False, ("超时：里程计只走到 %.2f m / %.2f m。常见原因："
                           "EN 拨码没开、电池低于 10 V、电位器车型档位不对、"
                           "或速度指令没生效" % (abs(odometer.distance), abs(target)))
        problem = _check_health(driver, link)
        if problem:
            print("")
            return False, problem

        driver.set_frame(car.encode_velocity(direction * speed, 0.0, 0.0))
        odometer.update(link.telemetry)
        show(describe(link.telemetry, odometer, time.monotonic() - started))
        time.sleep(LOOP_PERIOD)

    print("")
    return True, "直行完成"


def _drive_until_heading(radius, degrees, args, driver, car, link, odometer, started):
    speed = args.speed
    if radius < car.CAPS.min_turn_radius:
        print("注意：半径 %.2f m 小于该车最小转弯半径 %.2f m，实际会走更大的圈"
              % (radius, car.CAPS.min_turn_radius))

    omega = speed / radius * (1.0 if degrees >= 0 else -1.0)
    target = math.radians(abs(degrees))
    expected = target * radius / max(speed, 1e-3)
    deadline = started + expected * TIMEOUT_FACTOR + TIMEOUT_MARGIN

    logger.info("圆弧 半径 %.2f m、%.0f°，速度 %.2f m/s、角速度 %.2f rad/s，预计 %.1f 秒",
                radius, degrees, speed, omega, expected)

    odometer.reset()
    while abs(odometer.yaw) < target:
        if time.monotonic() > deadline:
            print("")
            return False, "超时：只转了 %.0f° / %.0f°" % (
                math.degrees(abs(odometer.yaw)), abs(degrees))
        problem = _check_health(driver, link)
        if problem:
            print("")
            return False, problem

        driver.set_frame(car.encode_velocity(speed, 0.0, omega))
        odometer.update(link.telemetry)
        show(describe(link.telemetry, odometer, time.monotonic() - started))
        time.sleep(LOOP_PERIOD)

    print("")
    return True, "圆弧完成"


def summary(ok, message, args, driver, link, odometer):
    tx = driver.stats()["tx"]
    rx = link.stats()
    commanded = getattr(args, "effective_speed", args.speed)
    print("")
    print("=" * 64)
    print("结果      %s" % message)
    print("下发/接收 %d 帧 / %d 帧（重同步丢弃 %d 字节）"
          % (tx, rx["rx"], rx["dropped"]))
    if odometer.speed_count:
        print("实测速度  %+0.3f m/s（均值，底盘编码器）  指令 %+0.3f m/s  比值 %.2f"
              % (odometer.mean_speed, commanded,
                 odometer.mean_speed / commanded if commanded else float("nan")))
    print("里程计    %0.3f m，%+0.1f°（速度积分，仅供对照，不是真值）"
          % (odometer.distance, math.degrees(odometer.yaw)))
    if args.cells:
        print("标定提示  拿尺子量实际位移 L：cell_size ≈ L / %.0f。"
              "若比值明显偏离 1.0，先查速度系数再看控制环。" % args.cells)
    print("=" * 64)


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.verbose)

    config = load_motion_config()
    args.port = args.port or config.get("port") or DEFAULT_PORT
    args.baud = args.baud or int(config.get("baudrate") or 115200)
    args.cell_size = args.cell_size or float(config.get("cell_size") or DEFAULT_CELL_SIZE)
    car_mode = args.car_mode or config.get("car_mode") or "wheeltec_r550"

    try:
        car = car_base.load_car_driver(car_mode, config, logger)
    except car_base.CarDriverError as exc:
        print("车驱动加载失败：%s" % exc)
        return 2

    if args.raw and car.max_wheel_speed and any(
            abs(v) > car.max_wheel_speed for v in args.raw):
        logger.warning("速度超过底盘限幅 %.1f m/s，会被夹住", car.max_wheel_speed)

    print("车 %s，串口 %s @%d，1 格 = %.2f m"
          % (car.MODE, args.port, args.baud, args.cell_size))

    link = car_base.ChassisLink(car)
    driver = SerialDriver(args.port, args.baud,
                          watchdog=float(config.get("watchdog") or 0.3),
                          idle_frame=car.encode_idle(),
                          on_chunk=link.feed, log=logger)
    odometer = Odometer()
    ok = False
    message = "未执行"

    try:
        driver.start()
    except SerialUnavailable as exc:
        print("串口打不开：%s" % exc)
        print("  检查：设备在不在（ls /dev/tty*）、有没有权限（dialout 组）、"
              "有没有被别的程序占用")
        return 2

    try:
        if not args.skip_wait:
            wait_boot(getattr(car, "boot_ignore_seconds", 0.0))
        ok, message = run(args, driver, car, link, odometer)
    except KeyboardInterrupt:
        ok = False
        message = "Ctrl+C 中断"
        print("")
    finally:
        driver.set_idle()
        driver.stop()
        summary(ok, message, args, driver, link, odometer)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
