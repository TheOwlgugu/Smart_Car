# -*- coding: utf-8 -*-
"""相机单帧拍照：只验相机出图，不加载 YOLO、不读标定、不联网、不碰底盘。

`tools/capture_photo.py` 用它拍一张照片；`vision/detector.py` 复用同一个
`open_capture()` 打开方式。规格见 Nanodocs/Nano/yolo-vision.md §5.3/§5.4。

模块顶层不 import cv2；只有真正调用 open_capture / save_frame / capture_photo
时才延迟 import，保持父进程、纯逻辑单测在没装 cv2 的 PC 上也能导入。
"""
import logging
import os
import time

logger = logging.getLogger("nano.vision.camera")

#: 保存前先丢弃多少帧，等自动曝光/白平衡稳定
DEFAULT_WARMUP_FRAMES = 5

#: 连续读帧失败多少次后放弃（每次间隔 0.05s）
DEFAULT_MAX_READ_FAILURES = 30

_READ_RETRY_SLEEP = 0.05
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def import_cv2():
    """运行路径才 import 系统 OpenCV（yolo_env 继承系统带 GStreamer 的 4.1.1）。"""
    import cv2
    return cv2


def _cv_api(cv2, name):
    name = str(name or "any").lower()
    if name == "any":
        return cv2.CAP_ANY
    if name == "v4l2":
        value = getattr(cv2, "CAP_V4L2", None)
        if value is None:
            raise ValueError("当前 OpenCV 构建不支持 CAP_V4L2")
        return value
    if name == "gstreamer":
        value = getattr(cv2, "CAP_GSTREAMER", None)
        if value is None:
            raise ValueError("当前 OpenCV 构建不支持 CAP_GSTREAMER")
        return value
    raise ValueError("未知 camera.api: %s（可用 any / v4l2 / gstreamer）" % name)


def open_capture(camera_config, cv2_module=None, log=None):
    """按配置打开 cv2.VideoCapture；型号/管线由用户填，不写死硬件。"""
    cfg = camera_config or {}
    cv2 = cv2_module if cv2_module is not None else import_cv2()
    log = log or logger

    api_name = str(cfg.get("api") or "any").lower()
    api = _cv_api(cv2, api_name)
    source = cfg.get("source", 0)
    if isinstance(source, bool):
        raise ValueError("camera.source 不能是布尔值")
    if isinstance(source, int):
        capture_source = source
    elif isinstance(source, str):
        stripped = source.strip()
        if stripped.lstrip("-").isdigit():
            capture_source = int(stripped)
        else:
            capture_source = source
            if api_name != "gstreamer":
                log.warning("camera.source 是字符串但 camera.api=%s（非 gstreamer），按原样交给 OpenCV", api_name)
    else:
        raise ValueError("camera.source 必须是整数索引或 GStreamer 管线字符串")
    if api_name != "gstreamer" and not isinstance(capture_source, int):
        raise ValueError("camera.api=%s 需要 camera.source 为整数索引" % api_name)

    capture = cv2.VideoCapture(capture_source, api)
    if not capture.isOpened():
        try:
            capture.release()
        except Exception:
            pass
        raise RuntimeError("相机打不开：source=%r api=%s" % (source, api_name))

    setter = getattr(capture, "set", None)
    # GStreamer 管线的分辨率/帧率/缓冲由管线里的 caps 决定。打开后再对
    # CAP_GSTREAMER 调 set 会让 Argus 重新协商（实测 2026-12-20 在 IMX219 上
    # 触发 "Internal data stream error" 后读不到帧）；因此只在索引相机上设置。
    if setter is not None and api_name != "gstreamer":
        props = (
            ("width", "CAP_PROP_FRAME_WIDTH"),
            ("height", "CAP_PROP_FRAME_HEIGHT"),
            ("fps", "CAP_PROP_FPS"),
            ("buffer_size", "CAP_PROP_BUFFERSIZE"),
        )
        for key, prop_name in props:
            if cfg.get(key) is None:
                continue
            prop = getattr(cv2, prop_name, None)
            if prop is None:
                continue
            try:
                setter(prop, float(cfg[key]))
            except Exception as exc:
                log.warning("设置相机参数 %s=%s 失败：%s", key, cfg[key], exc)

    log.info("相机已打开：source=%r api=%s width=%s height=%s fps=%s buffer=%s",
             source if isinstance(capture_source, int) else "<pipeline>", api_name,
             cfg.get("width"), cfg.get("height"), cfg.get("fps"), cfg.get("buffer_size"))
    return capture


def _frame_ok(frame):
    if frame is None:
        return False
    size = getattr(frame, "size", None)
    if size is not None and size <= 0:
        return False
    return True


def _read_frame(camera, max_failures, sleep, log):
    for attempt in range(max_failures):
        ok, frame = camera.read()
        if ok and _frame_ok(frame):
            return frame
        if attempt == 0:
            log.warning("相机读帧失败，将最多重试 %d 次", max_failures)
        if attempt + 1 < max_failures:
            sleep(_READ_RETRY_SLEEP)
    raise RuntimeError("相机连续 %d 次读帧失败" % max_failures)


def save_frame(frame, output_path, cv2_module=None):
    """把 BGR 帧编码为图片并原子写盘；只支持 jpg/jpeg/png/bmp。"""
    if frame is None:
        raise ValueError("没有可保存的图像帧")
    if not output_path:
        raise ValueError("没有配置输出路径")
    path = os.path.abspath(os.path.expanduser(str(output_path)))
    extension = os.path.splitext(path)[1].lower()
    if extension not in _IMAGE_EXTENSIONS:
        raise ValueError("图片格式只支持 %s，收到 %s" %
                         (" / ".join(_IMAGE_EXTENSIONS), extension or "<无扩展名>"))
    cv2 = cv2_module if cv2_module is not None else import_cv2()
    try:
        ok, encoded = cv2.imencode(extension, frame)
    except Exception as exc:
        raise RuntimeError("图片编码失败：%s" % exc)
    if not ok or encoded is None:
        raise RuntimeError("图片编码失败（cv2.imencode 返回 False）")
    data = encoded.tobytes() if hasattr(encoded, "tobytes") else bytes(encoded)
    if not data:
        raise RuntimeError("图片编码结果为空")

    directory = os.path.dirname(path)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    temp_path = path + ".tmp"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(data)
        os.replace(temp_path, path)
    except Exception:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        raise
    return {"path": path, "bytes": len(data)}


def capture_photo(camera_config, output_path,
                  warmup_frames=DEFAULT_WARMUP_FRAMES,
                  max_read_failures=DEFAULT_MAX_READ_FAILURES,
                  cv2_module=None, log=None, sleep=time.sleep):
    """打开相机 → 丢弃 warmup 帧 → 保存下一张 → 无论成败释放相机。"""
    if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or warmup_frames < 0:
        raise ValueError("warmup_frames 必须是 >=0 的整数")
    if isinstance(max_read_failures, bool) or not isinstance(max_read_failures, int) or max_read_failures < 1:
        raise ValueError("max_read_failures 必须是 >=1 的整数")
    cv2 = cv2_module if cv2_module is not None else import_cv2()
    log = log or logger

    camera = open_capture(camera_config, cv2_module=cv2, log=log)
    try:
        for _ in range(warmup_frames):
            _read_frame(camera, max_read_failures, sleep, log)
        frame = _read_frame(camera, max_read_failures, sleep, log)
        result = save_frame(frame, output_path, cv2_module=cv2)
        shape = getattr(frame, "shape", None)
        if shape is not None and len(shape) >= 2:
            result["height"] = int(shape[0])
            result["width"] = int(shape[1])
        result["warmup_frames"] = warmup_frames
        return result
    finally:
        try:
            camera.release()
        except Exception as exc:
            log.warning("释放相机失败：%s", exc)
