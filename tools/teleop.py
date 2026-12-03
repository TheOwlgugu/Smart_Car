# -*- coding: utf-8 -*-
"""运动测试模式：手柄直驱底盘。**不联网，不跑 ws。**

    python3 -m tools.teleop                       # 用手柄（config 里的 teleop.device）
    python3 -m tools.teleop --car-mode wheeltec_r550
    python3 -m tools.teleop --speed 0.15 --yaw-rate 0.6

操作：**按住右肩键（RB）才输出速度**，松开立即发停车帧；按住左肩键（LB）是半速。
这个死人开关是硬要求 —— 手柄被碰到、掉线、进程卡住，车都不会自己跑。

和 drive_cli 的分工：
    drive_cli  按"走多少米 / 转多少度"精确执行，用于标定
    teleop     连续摇杆控制，用于试车和演示
两者都走同一套车驱动插件（asset/*.py），所以换车只改配置。
"""
import argparse
import json
import logging
import os
import sys
import time

from driver import car_base
from driver import gamepad as gp
from driver.serial_driver import SerialDriver, SerialUnavailable

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(message)s"
LOG_DATE = "%H:%M:%S"

#: 控制循环周期（50 Hz 读手柄，20 Hz 发帧由 serial_driver 保证）
LOOP_PERIOD = 0.02

#: 状态行刷新间隔
PRINT_EVERY = 0.2

DEFAULT_PORT = "/dev/ttyTHS1"
DEFAULT_DEVICE = "/dev/input/js0"
DEFAULT_SPEED = 0.2
DEFAULT_YAW_RATE = 0.6
DEFAULT_DEADZONE = 0.15

logger = logging.getLogger("teleop")


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config():
    path = os.path.join(project_root(), "user", "config.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (IOError, OSError, ValueError):
        return {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="手柄直驱底盘（不联网）")
    parser.add_argument("--port", default=None, help="串口设备，默认取 config")
    parser.add_argument("--baud", type=int, default=None)
    parser.add_argument("--car-mode", default=None, help="车驱动插件名，默认取 config")
    parser.add_argument("--gamepad", default=None, help="手柄设备，默认 /dev/input/js0")
    parser.add_argument("--speed", type=float, default=None, help="满摇杆线速度 m/s")
    parser.add_argument("--yaw-rate", type=float, default=None, help="满摇杆角速度 rad/s")
    parser.add_argument("--deadman", type=int, default=None,
                        help="死人开关按键号，默认 5（Xbox 的 RB）")
    parser.add_argument("--axes", default=None, metavar="LX,LY,RX,RY",
                        help="轴映射，默认 0,1,3,4（Xbox 标准）；第三方手柄常是 0,1,2,3")
    parser.add_argument("--slow-factor", type=float, default=0.5,
                        help="按住 LB 时的速度倍率")
    parser.add_argument("--skip-wait", action="store_true", help="不等待底盘开机屏蔽期")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def setup_logging(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format=LOG_FORMAT, datefmt=LOG_DATE, stream=sys.stdout)


def show(text):
    sys.stdout.write("\r" + text.ljust(110))
    sys.stdout.flush()


def parse_axes(value, default=gp.DEFAULT_AXES):
    """把 "0,1,2,3" 或 [0,1,2,3] 解析成 (LX, LY, RX, RY)。

    第三方手柄的轴号经常和 Xbox 标准不一样，写死在代码里就没法换了。
    解析失败时退回默认值并告警，不要让程序因为一个参数崩掉。
    """
    if value is None:
        return default

    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [part.strip() for part in str(value).split(",") if part.strip()]

    if len(parts) != 4:
        logger.warning("轴映射需要 4 个数字（LX,LY,RX,RY），收到 %r，用默认值", value)
        return default

    try:
        return tuple(int(part) for part in parts)
    except (TypeError, ValueError):
        logger.warning("轴映射里有非整数：%r，用默认值", value)
        return default


def command_from(sticks, deadman_pressed, slow_pressed, max_speed, max_yaw_rate,
                 deadzone, caps, slow_factor=0.5):
    """纯函数：摇杆状态 -> (vx, vy, wz)。

    **死人开关没按下就返回全 0** —— 这是整个测试模式的安全底线，
    单独抽出来是为了能直接单测，不用起线程也不用插手柄。
    可横移的车才会给 vy，阿克曼/差速车恒为 0。
    """
    if not deadman_pressed:
        return 0.0, 0.0, 0.0

    factor = slow_factor if slow_pressed else 1.0
    vx, wz = gp.sticks_to_twist(
        sticks, max_speed * factor, max_yaw_rate * factor, deadzone)
    vy = sticks.lx * max_speed * factor if caps.holonomic else 0.0
    return vx, vy, wz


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
    print("可以开始摇杆了")


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.verbose)

    config = load_config()
    motion = config.get("motion") or {}
    teleop = config.get("teleop") or {}

    args.port = args.port or motion.get("port") or DEFAULT_PORT
    args.baud = args.baud or int(motion.get("baudrate") or 115200)
    args.car_mode = args.car_mode or motion.get("car_mode") or "wheeltec_r550"
    args.gamepad = args.gamepad or teleop.get("device") or DEFAULT_DEVICE
    args.speed = args.speed if args.speed is not None else float(
        motion.get("max_speed") or DEFAULT_SPEED)
    args.yaw_rate = args.yaw_rate if args.yaw_rate is not None else float(
        motion.get("max_yaw_rate") or DEFAULT_YAW_RATE)
    args.deadman = args.deadman if args.deadman is not None else int(
        teleop.get("deadman_button", gp.DEFAULT_DEADMAN))
    deadzone = float(teleop.get("deadzone", DEFAULT_DEADZONE))
    axes = parse_axes(args.axes if args.axes is not None else teleop.get("axes"))

    try:
        car = car_base.load_car_driver(args.car_mode, motion, logger)
    except car_base.CarDriverError as exc:
        print("车驱动加载失败：%s" % exc)
        return 2

    caps = car.CAPS
    print("车 %s：%s，最小转弯半径 %.2f m，上限 %.2f m/s / %.2f rad/s"
          % (car.MODE,
             "可横移" if caps.holonomic else "不可横移",
             caps.min_turn_radius, args.speed, args.yaw_rate))
    print("串口 %s @%d，手柄 %s，死人开关=按键 %d"
          % (args.port, args.baud, args.gamepad, args.deadman))
    print("轴映射 LX=%d LY=%d RX=%d RY=%d%s"
          % (axes[0], axes[1], axes[2], axes[3],
             "" if tuple(axes) == gp.DEFAULT_AXES else "（非 Xbox 标准）"))

    link = car_base.ChassisLink(car)
    driver = SerialDriver(args.port, args.baud,
                          watchdog=float(motion.get("watchdog") or 0.3),
                          idle_frame=car.encode_idle(),
                          on_chunk=link.feed, log=logger)
    pad = gp.Gamepad(args.gamepad, log=logger, axes=axes)

    try:
        driver.start()
    except SerialUnavailable as exc:
        print("串口打不开：%s" % exc)
        return 2

    try:
        pad.start()
    except gp.GamepadUnavailable as exc:
        print("手柄打不开：%s" % exc)
        driver.stop()
        return 2

    print("就绪。按住肩键（默认 RB）起步，松开即停。Ctrl+C 退出。")
    exit_code = 0
    last_print = 0.0

    try:
        if not args.skip_wait:
            wait_boot(getattr(car, "boot_ignore_seconds", 0.0))

        while True:
            if driver.fatal:
                print("\n串口坏了：%s —— 请立刻拨 EN 开关停车" % driver.fatal)
                exit_code = 1
                break
            if not pad.alive:
                print("\n手柄断了：%s" % (pad.fatal or "未知原因"))
                exit_code = 1
                break

            sticks = pad.sticks()
            slow = pad.pressed(gp.BUTTON_LB)
            vx, vy, wz = command_from(
                sticks, pad.pressed(args.deadman), slow,
                args.speed, args.yaw_rate, deadzone, caps, args.slow_factor)

            driver.set_frame(car.encode_velocity(vx, vy, wz))

            now = time.monotonic()
            if now - last_print >= PRINT_EVERY:
                last_print = now
                telemetry = link.telemetry
                show("指令 vx%+0.2f wz%+0.2f%s | 实测 %s | 电池 %s | %s" % (
                    vx, wz,
                    " 半速" if slow else "",
                    ("vx%+0.2f wz%+0.2f" % (telemetry.vx, telemetry.wz))
                    if telemetry else "无遥测",
                    ("%0.2f V" % telemetry.voltage) if telemetry else "--",
                    "行驶中" if pad.pressed(args.deadman) else "停车（松肩键）"))

            time.sleep(LOOP_PERIOD)

    except KeyboardInterrupt:
        print("\n[teleop] 收到 Ctrl+C")
    finally:
        driver.set_idle()
        driver.stop()
        pad.stop()
        print("已停车，串口下发 %d 帧 / 收 %d 帧（丢弃 %d 字节）"
              % (driver.stats()["tx"], link.stats()["rx"], link.stats()["dropped"]))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
