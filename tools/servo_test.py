# -*- coding: utf-8 -*-
"""舵机 / 前轮测试：慢速边走边扫转向，对照 OLED 的 SERVO 数值。

为什么必须"边走边扫"：阿克曼固件在 ``Vx == 0`` 时把转角强制归零
（``Vz_to_Akm_Angle`` 的 else 分支），所以静止时打方向前轮不会动。
本脚本始终给一个很小的 ``vx``，让固件肯算转角。

诊断方法（这是本脚本存在的理由）：

* 脚本打印「预计 SERVO」= 按固件公式算出来的舵机 PWM；
* 同时看底盘 OLED 主页面上的 ``SERVO:`` 数值；
* 两者对不上 → 指令没走到舵机那条路（车型档位 / 串口）；
* 对得上但前轮不动 → 舵机、舵机线或机械卡死。

用法::

    python3 -m tools.servo_test --skip-wait
    python3 -m tools.servo_test --vx 0.05 --hold 1.0

车必须**架起来**（后轮会转）。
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

# ---------------- 固件参数（robot_select_init.h / balance.c） ----------------

#: 阿克曼轴距 / 轮距，m
AXLE_SPACING = 0.144
WHEEL_SPACING = 0.162
#: 最小转弯半径，m
MIN_TURN_RADIUS = 0.35
#: 前轮转角限幅，rad（代码里的 clamp）
ANGLE_MIN, ANGLE_MAX = -0.49, 0.32
#: 舵机零点与比例（SERVO_INIT / Ratio）
SERVO_INIT = 1500
SERVO_RATIO = 636.56
SERVO_MIN, SERVO_MAX = 800, 2200

LOOP_PERIOD = 0.02
DEFAULT_VX = 0.05
DEFAULT_HOLD = 1.2

logger = logging.getLogger("servo")


def steering_angle(vx, wz):
    """按固件 ``Vz_to_Akm_Angle`` + ``Drive_Motor`` 的限幅算前轮转角（rad）。

    vx 单位 m/s，wz 单位 rad/s。vx 或 wz 为 0 时返回 0（固件就是这么干的）。
    """
    if vx == 0 or wz == 0:
        return 0.0

    # 第一步：转弯半径小于最小值时，固件会压低角速度（而不是拒绝执行）
    if abs(vx / wz) <= MIN_TURN_RADIUS:
        wz = (abs(vx) / MIN_TURN_RADIUS) * (1.0 if wz > 0 else -1.0)

    radius = vx / wz
    angle = math.atan(AXLE_SPACING / (radius + 0.5 * WHEEL_SPACING))
    return max(ANGLE_MIN, min(ANGLE_MAX, angle))


def servo_pwm(vx, wz):
    """按固件的多项式换算舵机 PWM，用来和 OLED 上的 ``SERVO:`` 对照。"""
    angle = steering_angle(vx, wz)
    unwrapped = (-0.628 * angle ** 3 + 1.269 * angle ** 2
                 - 1.772 * angle + 1.573)
    pwm = SERVO_INIT + (unwrapped - 1.572) * SERVO_RATIO
    return int(max(SERVO_MIN, min(SERVO_MAX, pwm)))


# ---------------- 配置 / 参数 ----------------

def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_motion_config():
    path = os.path.join(project_root(), "user", "config.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (IOError, OSError, ValueError):
        return {}
    section = data.get("motion")
    return section if isinstance(section, dict) else {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="舵机 / 前轮测试（车要架起来）")
    parser.add_argument("--port", default=None)
    parser.add_argument("--car-mode", default=None)
    parser.add_argument("--vx", type=float, default=DEFAULT_VX,
                        help="边转边走用的小速度，默认 0.05 m/s")
    parser.add_argument("--hold", type=float, default=DEFAULT_HOLD,
                        help="每个档位保持多久，默认 1.2 秒")
    parser.add_argument("--skip-wait", action="store_true")
    return parser.parse_args(argv)


def wait_boot(seconds):
    if seconds <= 0:
        return
    print("等待底盘开机屏蔽期 %.0f 秒……" % seconds)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        remain = deadline - time.monotonic()
        sys.stdout.write("\r  还有 %4.1f 秒" % max(0.0, remain))
        sys.stdout.flush()
        time.sleep(min(0.5, max(0.05, remain)))
    sys.stdout.write("\r" + " " * 24 + "\r")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(levelname)-5s %(message)s")
    args = parse_args(argv)
    config = load_motion_config()

    port = args.port or config.get("port") or "/dev/ttyACM0"
    car_mode = args.car_mode or config.get("car_mode") or "wheeltec_r550"

    try:
        car = car_base.load_car_driver(car_mode, config, logger)
    except car_base.CarDriverError as exc:
        print("车驱动加载失败：%s" % exc)
        return 2

    if car.CAPS.can_rotate_in_place:
        print("注意：这款车的 CAPS 说能原地转向，本脚本的假设可能不成立")

    driver = SerialDriver(port, int(config.get("baudrate") or 115200),
                          idle_frame=car.encode_idle(),
                          watchdog=float(config.get("watchdog") or 0.3),
                          log=logger)
    try:
        driver.start()
    except SerialUnavailable as exc:
        print("串口打不开：%s" % exc)
        return 2

    # 按"转弯半径"扫，而不是按角速度扫：
    # 半径 = vx / wz，直接决定转角。小速度下 wz 稍大就会撞到最小半径，
    # 全都变成同一个极值，看不出中间的角度。
    radii = [-2.0, -1.0, -0.6, -0.4, -0.35, 0.35, 0.4, 0.6, 1.0, 2.0]
    sweep = [(vx_radius, args.vx / vx_radius) for vx_radius in radii]

    print("")
    print("=" * 72)
    print("舵机扫描表（vx=%.2f m/s）。对照底盘 OLED 上主页面那行 SERVO:" % args.vx)
    print("-" * 72)
    print("  转弯半径       wz(rad/s)   预计转角           预计 SERVO")
    for radius, wz in sweep:
        angle = steering_angle(args.vx, wz)
        print("  %+6.2f m   %+7.3f   %+7.3f rad (%+5.1f°)   %4d"
              % (radius, wz, angle, math.degrees(angle), servo_pwm(args.vx, wz)))
    print("=" * 72)
    print("现在开始扫描，注意看前轮和 OLED。Ctrl+C 停止。")
    print("")

    try:
        if not args.skip_wait:
            wait_boot(getattr(car, "boot_ignore_seconds", 0.0))

        for radius, wz in sweep:
            if driver.fatal:
                print("串口坏了：%s" % driver.fatal)
                break
            print("半径 %+5.2f m → wz=%+0.3f → 预计 SERVO %d"
                  % (radius, wz, servo_pwm(args.vx, wz)))
            deadline = time.monotonic() + args.hold
            while time.monotonic() < deadline:
                driver.set_frame(car.encode_velocity(args.vx, 0.0, wz))
                time.sleep(LOOP_PERIOD)

        # 回正
        print("回正……")
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            driver.set_frame(car.encode_velocity(0.0, 0.0, 0.0))
            time.sleep(LOOP_PERIOD)
    except KeyboardInterrupt:
        print("\n[servo] 收到 Ctrl+C")
    finally:
        driver.set_idle()
        driver.stop()

    print("")
    print("判读：")
    print("  OLED 的 SERVO 跟着上面数字变，但前轮不动 → 舵机/舵机线/机械问题")
    print("  OLED 的 SERVO 一直是 1500 不变          → 指令没走到舵机（车型档位？）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
