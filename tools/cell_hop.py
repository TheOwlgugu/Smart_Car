# -*- coding: utf-8 -*-
"""台架「单格闭环」：从起点格中心走到前方下一格中心（不联网）。

和 ``drive_cli --cells`` 的区别：这里走 ``app.motion.Motion`` 的**纯追踪闭环**——
每拍把真实遥测积分成 pose，再按航向/横向误差反馈出 vx/wz，允许走小 S 把自己纠回来；
不是用固定 wz 直冲。初期先把「格与格之间」走好，暂不接 Unity。

用法（车摆正，放在起点格中心，车头对着要走的方向）::

    python3 -m tools.cell_hop --speed 0.15
    python3 -m tools.cell_hop --speed 0.15 --cells 2

一格 = config 的 ``motion.cell_size``（2026-12-25 起为 3.0 m）。
``--steer-trim`` 可临时覆盖 config 的 ``motion.steer_trim``（前馈；默认取 config）。
"""
import argparse
import logging
import math
import sys
import time

from app.motion import Motion
from driver import car_base
from driver.serial_driver import SerialDriver, SerialUnavailable
from tools.chassis_common import load_motion_config, wait_boot

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(message)s"
LOG_DATE = "%H:%M:%S"
LOOP_PERIOD = 0.02

logger = logging.getLogger("cellhop")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="单格闭环：纯追踪从当前格中心走到前方下一格中心（不联网）")
    parser.add_argument("--port", default=None, help="串口设备，默认取 config 的 motion.port")
    parser.add_argument("--baud", type=int, default=None, help="波特率，默认 115200")
    parser.add_argument("--speed", type=float, default=0.15, help="速度上限 m/s（默认 0.15）")
    parser.add_argument("--cells", type=int, default=1,
                        help="向前的直行格数（默认 1；只验证格与格移动时用 1）")
    parser.add_argument("--cell-size", type=float, default=None, help="1 格多少米，默认取 config")
    parser.add_argument("--steer-trim", type=float, default=None,
                        help="覆盖 config 的 steer_trim（前馈 (rad/s)/(m/s)）")
    parser.add_argument("--skip-wait", action="store_true", help="不等待底盘开机屏蔽期")
    parser.add_argument("--verbose", action="store_true", help="打印更多日志")
    args = parser.parse_args(argv)
    if args.cells < 1:
        parser.error("--cells 必须 >= 1")
    if args.speed <= 0:
        parser.error("--speed 必须 > 0")
    return args


def setup_logging(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format=LOG_FORMAT, datefmt=LOG_DATE, stream=sys.stdout)


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.verbose)

    config = load_motion_config()
    args.port = args.port or config.get("port") or "/dev/ttycar"
    args.baud = args.baud or int(config.get("baudrate") or 115200)
    args.cell_size = args.cell_size or float(config.get("cell_size") or 3.0)
    if args.steer_trim is None:
        args.steer_trim = float(config.get("steer_trim") or 0.0)
    max_yaw_rate = float(config.get("max_yaw_rate") or 1.0)
    car_mode = config.get("car_mode") or "wheeltec_r550"

    try:
        car = car_base.load_car_driver(car_mode, config, logger)
    except car_base.CarDriverError as exc:
        print("车驱动加载失败：%s" % exc)
        return 2

    distance = args.cells * args.cell_size
    print("单格闭环：车 %s，串口 %s @%d，1 格 = %.2f m，走 %d 格 = %.2f m，"
          "速度上限 %.2f m/s，steer_trim %+.2f"
          % (car.MODE, args.port, args.baud, args.cell_size, args.cells,
             distance, args.speed, args.steer_trim))

    link = car_base.ChassisLink(car)
    driver = SerialDriver(args.port, args.baud,
                          watchdog=float(config.get("watchdog") or 0.3),
                          idle_frame=car.encode_idle(),
                          on_chunk=link.feed, log=logger)
    # 一条正向直线的压缩拐点：[(0,0),(cells,0)] → expand() 成 cells+1 个格中心。
    motion = Motion([(0, 0), (args.cells, 0)], cell_size=args.cell_size,
                    max_speed=args.speed, max_yaw_rate=max_yaw_rate,
                    steer_trim=args.steer_trim, log=logger)

    try:
        driver.start()
    except SerialUnavailable as exc:
        print("串口打不开：%s" % exc)
        print("  检查：设备在不在（ls /dev/tty*）、有没有权限（dialout 组）、"
              "有没有被别的程序占用")
        return 2

    started = time.monotonic()
    deadline = started + (distance / max(args.speed, 1e-3)) * 4.0 + 15.0
    ok = False
    message = "未完成"
    last_sample_ts = None
    last_print = -1.0
    try:
        if not args.skip_wait:
            wait_boot(getattr(car, "boot_ignore_seconds", 0.0))
        motion.arm(time.monotonic())
        while True:
            now = time.monotonic()
            if driver.fatal:
                message = "串口 fatal：%s （拨 EN）" % driver.fatal
                break
            if now > deadline:
                message = "超时"
                break
            sample = link.sample
            if sample is not None and sample[1] != last_sample_ts:
                motion.observe(sample[0], sample[1])
                last_sample_ts = sample[1]
            v = motion.tick(now)
            driver.set_frame(car.encode_velocity(v.vx, v.vy, v.wz))
            if motion.done:
                ok = True
                message = "到点"
                break
            if now - started - last_print >= 0.5:
                last_print = now - started
                pose = motion.pose
                print("  %.1fs | pose x=%+.3f y=%+.3f yaw=%+.1f° | v=%.3f wz=%+.3f | %s"
                      % (now - started, pose.x, pose.y, math.degrees(pose.yaw),
                         v.vx, v.wz, motion.snapshot()))
            time.sleep(LOOP_PERIOD)
    except KeyboardInterrupt:
        message = "Ctrl+C 中断"
        print("\n[cell_hop] 收到 Ctrl+C，停车并退出")
    finally:
        driver.set_idle()
        driver.stop()

    pose = motion.pose
    start_x = 0.5 * args.cell_size
    start_y = 0.5 * args.cell_size
    err = math.hypot(pose.x - (args.cells + 0.5) * args.cell_size,
                     pose.y - start_y)
    print("")
    print("=" * 64)
    print("结果      %s" % message)
    print("前进      %.3f m，左偏 %+.3f m，yaw %+.1f°"
          % (pose.x - start_x, pose.y - start_y, math.degrees(pose.yaw)))
    print("到点误差  %.3f m = %.3f 格（判据 %.1f 格）"
          % (err, err / args.cell_size, 0.2))
    print("用时      %.1f s" % (time.monotonic() - started))
    print("=" * 64)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
