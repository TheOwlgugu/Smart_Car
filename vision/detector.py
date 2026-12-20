# -*- coding: utf-8 -*-
"""M3b 独立推理进程入口 + 手工冒烟 CLI。

父进程通过 multiprocessing 启动 `worker_main()`；它抓帧、跑 YOLO、按静态
单应投到车体地面系，再把每条障碍类别的 Detection 放进有界结果队列。
队列满时丢最旧的一条，不等待父进程消费（yolo-vision.md §4）。

`python3 -m vision.detector --config user/config.json --frames 30 --verbose`
是给 Nano 上手工验相机/模型/标定的入口，不连网络、不动底盘。
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from queue import Empty, Full

from vision.calibration import load_calibration
from vision.camera import open_capture
from vision.contract import Detection
from vision.yolo import build_backend, resolve_obstacle_classes, resolve_path

logger = logging.getLogger("nano.vision")

#: 连续多少帧读不到就退出（0.05s 退避一次）
MAX_READ_FAILURES = 30


def project_boxes(boxes, homography, allowed_class_ids, ts):
    """原始框 → 障碍 Detection：类别过滤，底边中点经单应到车体地面系。"""
    detections = []
    for box in boxes:
        if box.class_id not in allowed_class_ids:
            continue
        u = (float(box.x1) + float(box.x2)) / 2.0
        v = float(box.y2)
        ground = homography.project(u, v)
        if ground is None:
            continue
        gx, gy = ground
        if not (math.isfinite(gx) and math.isfinite(gy) and
                math.isfinite(float(box.conf)) and math.isfinite(float(ts))):
            continue
        detections.append(Detection(gx, gy, float(box.conf), float(ts)))
    return detections


def offer_latest(result_queue, item, drop_tracker=None):
    """非阻塞发布最新结果；满则丢最旧再放新。绝不阻塞等消费。"""
    try:
        result_queue.put_nowait(item)
        return True
    except Full:
        pass

    # 先腾一条旧的；消费方可能恰好同时取走，Empty 说明已经腾空，仍继续放新。
    try:
        result_queue.get_nowait()
        if drop_tracker is not None:
            drop_tracker["dropped_old"] = drop_tracker.get("dropped_old", 0) + 1
    except Empty:
        pass

    try:
        result_queue.put_nowait(item)
        return True
    except Full:
        # 极端竞态（多生产者）下不阻塞；最新这条丢掉，至少不噎住推理循环。
        if drop_tracker is not None:
            drop_tracker["dropped_new"] = drop_tracker.get("dropped_new", 0) + 1
        return False


def run_detector(vision_config, sink=None, stop_event=None, max_frames=0,
                 project_root=None, log=None, backend_factory=None,
                 calibration_loader=None, camera_factory=None, clock=None,
                 on_frame=None):
    """抓帧→推理→投影→sink(Detection)；返回统计 dict。

    仅用于子进程与手工 CLI；所有重依赖经 backend/camera 工厂延迟进入。
    单测可注入假工厂，不装 torch/cv2 也能验整条循环。
    """
    cfg = vision_config or {}
    log = log or logger
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    backend_factory = backend_factory or build_backend
    calibration_loader = calibration_loader or load_calibration
    camera_factory = camera_factory or open_capture
    clock = clock or time.monotonic

    calibration_path = resolve_path(cfg.get("calibration"), root)
    homography = calibration_loader(calibration_path)
    backend = backend_factory(cfg, project_root=root, log=log)
    allowed = resolve_obstacle_classes(cfg.get("obstacle_classes", []), backend.names)
    log.info("视觉障碍类别：%s", sorted(allowed))

    camera = camera_factory(cfg.get("camera") or {})
    frames = 0
    boxes_total = 0
    detections_total = 0
    read_failures = 0
    try:
        while (max_frames <= 0 or frames < max_frames):
            if stop_event is not None and stop_event.is_set():
                break
            ok, frame = camera.read()
            if not ok:
                read_failures += 1
                log.warning("相机读帧失败（连续 %d 次）", read_failures)
                if read_failures >= MAX_READ_FAILURES:
                    raise RuntimeError("相机连续 %d 次读帧失败" % read_failures)
                time.sleep(0.05)
                continue
            read_failures = 0

            ts = clock()
            boxes = backend.infer(frame)
            detections = project_boxes(boxes, homography, allowed, ts)
            frames += 1
            boxes_total += len(boxes)
            detections_total += len(detections)
            if on_frame is not None:
                on_frame(ts, boxes, detections, frame)
            if sink is not None:
                for detection in detections:
                    sink(detection)
    finally:
        try:
            camera.release()
        except Exception:
            pass
    return {"frames": frames, "boxes": boxes_total, "detections": detections_total}


def worker_main(vision_config, result_queue, stop_event, project_root):
    """multiprocessing.Process 的 target：独立子进程的整个生命周期。"""
    # spawn 不继承父进程 logging 配置；未配置时给子进程一份（fork 时父已配置则不覆盖）。
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)-5s %(name)s %(message)s",
                            datefmt="%H:%M:%S", stream=sys.stdout)
    log = logging.getLogger("nano.vision.worker")
    try:
        stats = run_detector(
            vision_config,
            sink=lambda detection: offer_latest(result_queue, detection),
            stop_event=stop_event,
            project_root=project_root,
            log=log,
        )
        log.info("视觉子进程退出：%s", stats)
    except Exception:
        log.exception("视觉子进程异常退出（父进程网络/运动继续）")
        # 已由自己的 logger 打出完整堆栈；用退出码 1 告知父进程，避免 multiprocessing
        # 再向 stderr 重复打一份 traceback。
        sys.exit(1)


def _say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _load_vision_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("vision"), dict):
        raise ValueError("配置文件里没有 vision 对象: %s" % path)
    return data["vision"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLO 视觉冒烟（不联网、不动底盘）")
    parser.add_argument("--config", default=os.path.join("user", "config.json"),
                        help="含 vision 段的配置文件，默认 user/config.json")
    parser.add_argument("--frames", type=int, default=10,
                        help="成功读取并推理这么多帧后退出（默认 10）")
    parser.add_argument("--verbose", action="store_true", help="打印每帧每个原始框")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames 必须 > 0")

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-5s %(name)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    log = logging.getLogger("nano.vision.cli")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    frame_no = [0]

    def on_frame(ts, boxes, detections, frame):
        frame_no[0] += 1
        if not args.verbose and not boxes and not detections:
            return
        _say("帧 %d：原始 %d 框，障碍候选 %d" % (frame_no[0], len(boxes), len(detections)))
        if args.verbose:
            for box in boxes:
                _say("  [框] class=%s(id=%s) conf=%.3f bbox=(%.1f,%.1f)-(%.1f,%.1f)" %
                     (box.class_name, box.class_id, box.conf, box.x1, box.y1, box.x2, box.y2))
            for detection in detections:
                _say("  [车体地面] x=%.3fm y=%.3fm conf=%.3f ts=%.3f" %
                     (detection.x, detection.y, detection.conf, detection.ts))

    try:
        cfg = _load_vision_config(args.config)
        stats = run_detector(cfg, max_frames=args.frames, project_root=root,
                             log=logger, on_frame=on_frame)
    except KeyboardInterrupt:
        _say("收到 Ctrl+C，视觉冒烟结束")
        return 130
    except Exception as exc:
        if args.verbose:
            log.exception("视觉冒烟失败")
        else:
            log.error("视觉冒烟失败：%s", exc)
        return 2
    _say("完成：成功 %d 帧，原始 %d 框，障碍候选 %d" %
         (stats["frames"], stats["boxes"], stats["detections"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
