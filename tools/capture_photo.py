# -*- coding: utf-8 -*-
"""相机单帧拍照冒烟（M3b 前置；不加载 YOLO、不读标定、不联网、不动底盘）。

用法::

    python3 -m tools.capture_photo
    python3 -m tools.capture_photo --list
    python3 -m tools.capture_photo --source 1 --output temp/camera_usb1.jpg
    python3 -m tools.capture_photo --csi

默认读 user/config.json 的 vision.camera，拍一张存到工程根下
temp/camera_photo.jpg。配置设备失败且没有显式指定 source/api/csi 时，会
依次探测 USB/V4L2 索引 0..4，再尝试常见 Jetson CSI GStreamer 管线。
规则与验收见 Nanodocs/Nano/yolo-vision.md §5.4。
"""
import argparse
import glob
import json
import logging
import os
import re
import sys

from vision.camera import (DEFAULT_MAX_READ_FAILURES, DEFAULT_WARMUP_FRAMES,
                           capture_photo, import_cv2)

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(message)s"
LOG_DATE = "%H:%M:%S"

#: 自动探测时尝试的 USB/V4L2 索引
USB_PROBE_INDICES = (0, 1, 2, 3, 4)

#: 自动探测候选读帧失败上限（比主配置的 30 次短，避免在错误设备上等太久）
PROBE_MAX_READ_FAILURES = 8

#: Jetson Nano 上常见的 CSI 相机 GStreamer 管线；驱动/传感器不同时用 --source 传实际管线
CSI_PIPELINE = (
    "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=(int)1280, height=(int)720, "
    "format=(string)NV12, framerate=(fraction)30/1 ! nvvidconv ! "
    "video/x-raw, format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! "
    "appsink drop=1"
)

logger = logging.getLogger("nano.vision.capture")


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args(argv=None):
    root = project_root()
    parser = argparse.ArgumentParser(
        description="相机单帧拍照冒烟（不加载 YOLO 模型/标定，不联网、不动底盘）")
    parser.add_argument("--config", default=os.path.join(root, "user", "config.json"),
                        help="配置文件，默认 user/config.json（读 vision.camera）")
    parser.add_argument("--output", default=None,
                        help="输出图片，默认工程根下 temp/camera_photo.jpg；相对路径相对工程根")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--source", default=None,
                              help="覆盖 camera.source：整数索引，或 GStreamer 管线字符串（自动用 gstreamer）")
    source_group.add_argument("--csi", action="store_true",
                              help="直接使用内置的 Jetson 常用 CSI GStreamer 管线")
    parser.add_argument("--api", choices=("any", "v4l2", "gstreamer"), default=None,
                        help="覆盖 camera.api")
    parser.add_argument("--width", type=int, default=None, help="覆盖 camera.width")
    parser.add_argument("--height", type=int, default=None, help="覆盖 camera.height")
    parser.add_argument("--fps", type=float, default=None, help="覆盖 camera.fps")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_FRAMES,
                        help="保存前丢弃多少帧（默认 5，让自动曝光稳定）")
    parser.add_argument("--no-probe", action="store_true",
                        help="配置设备失败时不自动探测其他 USB 索引/CSI 管线")
    parser.add_argument("--list", action="store_true",
                        help="只列出 /dev/video* 与 sysfs 名称后退出，不打开相机")
    parser.add_argument("--verbose", action="store_true", help="打开 DEBUG 日志")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup 必须 >= 0")
    for key in ("width", "height"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error("--%s 必须 > 0" % key)
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps 必须 > 0")
    return args


def setup_logging(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format=LOG_FORMAT, datefmt=LOG_DATE, stream=sys.stdout)


def load_camera_config(path):
    """读整份 config.json 的 vision.camera 段，返回副本。"""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("配置顶层必须是对象")
    vision = data.get("vision")
    if not isinstance(vision, dict):
        raise ValueError("配置里没有 vision 对象")
    camera = vision.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("配置里没有 vision.camera 对象")
    return dict(camera)


def _natural_video_key(path):
    name = os.path.basename(path)
    match = re.match(r"^video(\d+)$", name)
    if match:
        return (0, int(match.group(1)), name)
    return (1, 0, name)


def list_video_devices(dev_root="/dev", sysfs_root="/sys/class/video4linux"):
    """纯读取：返回 [(设备路径, sysfs 名称或 "")]；不 import cv2、不打开相机。"""
    devices = []
    for path in sorted(glob.glob(os.path.join(dev_root, "video*")),
                       key=_natural_video_key):
        name = ""
        try:
            with open(os.path.join(sysfs_root, os.path.basename(path), "name"),
                      "r", encoding="utf-8", errors="replace") as handle:
                name = handle.readline().strip()
        except (OSError, IOError):
            pass
        devices.append((path, name))
    return devices


def _resolve_output(value):
    path = os.path.expanduser(value or os.path.join("temp", "camera_photo.jpg"))
    if not os.path.isabs(path):
        path = os.path.join(project_root(), path)
    return os.path.abspath(path)


def _apply_overrides(cfg, args):
    result = dict(cfg)
    if args.csi:
        result["source"] = CSI_PIPELINE
        result["api"] = "gstreamer"
    else:
        if args.source is not None:
            text = str(args.source).strip()
            if text.lstrip("-").isdigit():
                result["source"] = int(text)
            else:
                result["source"] = args.source
                if args.api is None:
                    result["api"] = "gstreamer"
        if args.api is not None:
            result["api"] = args.api
    if args.width is not None:
        result["width"] = args.width
    if args.height is not None:
        result["height"] = args.height
    if args.fps is not None:
        result["fps"] = args.fps
    return result


def _probe_attempts(cfg, warmup, allow_probe):
    """返回 [(说明, camera配置, warmup, max_read_failures)]；仅未显式指定时展开。"""
    attempts = [("配置/参数指定的相机", dict(cfg), warmup, DEFAULT_MAX_READ_FAILURES)]
    if not allow_probe:
        return attempts

    source = cfg.get("source", 0)
    try:
        current_index = int(source)
    except (TypeError, ValueError):
        current_index = None
    for index in USB_PROBE_INDICES:
        if index == current_index:
            continue
        probe = dict(cfg)
        probe["source"] = index
        probe["api"] = "any"
        attempts.append(("USB/V4L2 索引 %d" % index, probe, warmup,
                         PROBE_MAX_READ_FAILURES))

    probe = dict(cfg)
    probe["source"] = CSI_PIPELINE
    probe["api"] = "gstreamer"
    attempts.append(("Jetson CSI 常用 GStreamer 管线", probe,
                     min(warmup, 2), PROBE_MAX_READ_FAILURES))
    return attempts


def _say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _show_devices(devices):
    if not devices:
        _say("没有发现 /dev/video* 视频设备")
        return
    _say("可见视频设备：")
    for path, name in devices:
        _say("  %s  %s" % (path, name or "(sysfs 名称未知)"))


def main(argv=None, cv2_module=None):
    args = parse_args(argv)
    setup_logging(args.verbose)
    log = logging.getLogger("nano.vision.capture.cli")

    if args.list:
        _show_devices(list_video_devices())
        return 0

    try:
        cfg = _apply_overrides(load_camera_config(args.config), args)
        output_path = _resolve_output(args.output)
    except (OSError, IOError, ValueError) as exc:
        log.error("读取配置失败：%s", exc)
        return 2
    try:
        cv2 = cv2_module if cv2_module is not None else import_cv2()
    except ImportError as exc:
        log.error("没有 OpenCV（cv2）：%s", exc)
        log.error("Nano 上先 source ~/yolo_env/bin/activate；不要 pip install opencv-python")
        return 2

    explicit = bool(args.source is not None or args.api is not None or args.csi)
    allow_probe = not explicit and not args.no_probe
    attempts = _probe_attempts(cfg, args.warmup, allow_probe)
    last_error = None
    try:
        for index, (label, attempt_cfg, warmup, max_failures) in enumerate(attempts):
            if index == 0:
                log.info("开始拍照：%s（source=%r api=%s）",
                         label, attempt_cfg.get("source"), attempt_cfg.get("api", "any"))
            else:
                log.warning("上一个设备失败，自动探测 %s（source=%r api=%s）",
                            label, attempt_cfg.get("source"), attempt_cfg.get("api", "any"))
            try:
                result = capture_photo(
                    attempt_cfg, output_path, warmup_frames=warmup,
                    max_read_failures=max_failures, cv2_module=cv2, log=logger)
            except Exception as exc:
                last_error = exc
                if len(attempts) > 1:
                    log.warning("%s 失败：%s", label, exc)
                continue
            _say("拍照成功：%s" % result["path"])
            if result.get("width") is not None:
                _say("图像：%dx%d，%d 字节" %
                     (result["width"], result["height"], result["bytes"]))
            else:
                _say("图像：%d 字节" % result["bytes"])
            _say("source=%r api=%s；丢弃预热 %d 帧后保存 1 帧" %
                 (attempt_cfg.get("source"), attempt_cfg.get("api", "any"), warmup))
            return 0
    except KeyboardInterrupt:
        _say("收到 Ctrl+C，拍照取消")
        return 130

    log.error("拍照失败：%s", last_error)
    _show_devices(list_video_devices())
    log.error("排查：USB 相机可试 --source 1；CSI 可试 --csi；--no-probe 可关自动探测；--list 只看设备")
    log.error("权限：当前用户需在 video 组；确认已 source ~/yolo_env/bin/activate 且系统 cv2 带 GStreamer")
    return 2


if __name__ == "__main__":
    sys.exit(main())
