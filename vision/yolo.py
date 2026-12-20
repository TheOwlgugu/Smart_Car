# -*- coding: utf-8 -*-
"""YOLO 推理适配器（重依赖只在实例化/推理时延迟 import）。

默认后端用**本地** YOLOv5 仓库 + 权重（torch 1.8 / Python 3.6 / Jetson Nano 的
现有环境），不联网拉模型。模型/相机/标定都由配置决定，见 yolo-vision.md §5。
"""
import importlib
import logging
import math
import os

from vision.contract import Box

logger = logging.getLogger("nano.vision")


def _bgr_to_rgb(frame_bgr):
    """cv2 给 BGR；YOLOv5 v6.0 的 AutoShape numpy 输入按 RGB 解释，喂前要翻通道。"""
    shape = getattr(frame_bgr, "shape", None)
    ndim = getattr(frame_bgr, "ndim", None)
    if ndim is None and shape is not None:
        ndim = len(shape)
    if ndim == 3 and shape is not None and len(shape) == 3 and shape[2] >= 3:
        rgb = frame_bgr[..., ::-1]
        copy = getattr(rgb, "copy", None)
        return copy() if copy is not None else rgb
    return frame_bgr


def resolve_path(value, project_root):
    """配置路径：支持 ~；相对路径相对工程根（不是当前 shell 的 cwd）。"""
    if value is None or str(value).strip() == "":
        raise ValueError("路径未配置")
    path = os.path.expanduser(str(value))
    if not os.path.isabs(path):
        path = os.path.join(project_root or os.getcwd(), path)
    return os.path.abspath(path)


def normalize_names(names):
    """把模型 names（list/tuple/dict）归一成 {int: str}；认不出来返回空 dict。"""
    result = {}
    if isinstance(names, dict):
        for key, value in names.items():
            try:
                cid = int(key)
            except (TypeError, ValueError):
                continue
            result[cid] = str(value)
    elif isinstance(names, (list, tuple)):
        for index, value in enumerate(names):
            result[index] = str(value)
    return result


def resolve_obstacle_classes(spec, names):
    """把配置的类别名/整数 id 解析成 class id 集合；空/None/"all" = 全部。

    写了不存在的名字或越界 id 会抛 ValueError（启动即发现配置错误）。
    """
    name_map = normalize_names(names)
    if spec is None or spec == "all" or spec == [] or spec == ():
        if not name_map:
            raise ValueError("模型没有可用的 names，无法确定障碍类别")
        return frozenset(name_map.keys())

    if isinstance(spec, str):
        spec = [spec]
    if not isinstance(spec, (list, tuple, set, frozenset)):
        raise ValueError("obstacle_classes 必须是列表")
    spec = list(spec)
    if "all" in spec:
        if len(spec) != 1:
            raise ValueError("obstacle_classes 的 'all' 不能和别的类别混写")
        if not name_map:
            raise ValueError("模型没有可用的 names，无法确定障碍类别")
        return frozenset(name_map.keys())

    by_name = {}
    for cid, name in name_map.items():
        by_name.setdefault(name, []).append(cid)

    chosen = set()
    for item in spec:
        if isinstance(item, bool):
            raise ValueError("obstacle_classes 含非法项: %r" % (item,))
        if isinstance(item, int):
            if name_map and item not in name_map:
                raise ValueError("obstacle_classes 的 class id %d 不在模型 names 里" % item)
            chosen.add(item)
        elif isinstance(item, str):
            if item not in by_name:
                raise ValueError("obstacle_classes 写了模型里没有的类别名: %s" % item)
            chosen.update(by_name[item])
        else:
            raise ValueError("obstacle_classes 含非法项: %r" % (item,))
    return frozenset(chosen)


class YoloV5Backend(object):
    """本地 YOLOv5 的 torch.hub 自定义模型适配器。"""

    def __init__(self, config, project_root=None, log=None):
        self._log = log or logger
        repo_dir = resolve_path(config.get("repo_dir"), project_root)
        weights = resolve_path(config.get("weights"), project_root)
        if not os.path.isdir(repo_dir):
            raise ValueError("YOLOv5 本地仓库不存在: %s" % repo_dir)
        if not os.path.isfile(weights):
            raise ValueError("YOLO 权重不存在: %s" % weights)

        import torch

        self._torch = torch
        self._device = str(config.get("device") or "cuda:0")
        self._img_size = int(config.get("img_size", 640))
        self._iou = float(config.get("iou", 0.45))
        self._max_det = int(config.get("max_det", 100))
        self._min_confidence = float(config.get("min_confidence", 0.5))
        if self._img_size <= 0 or self._max_det <= 0:
            raise ValueError("img_size/max_det 必须 > 0")
        if not (0.0 <= self._iou <= 1.0):
            raise ValueError("iou 必须在 0..1")
        if self._device.lower().startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("device=%s 但 torch.cuda.is_available() 为 False" % self._device)

        self._log.info("加载 YOLOv5 本地权重: %s（repo=%s, device=%s）",
                       weights, repo_dir, self._device)
        model = torch.hub.load(repo_dir, "custom", path=weights, source="local")
        model = model.to(self._device)
        try:
            model.conf = self._min_confidence
            model.iou = self._iou
            model.max_det = self._max_det
        except Exception as exc:       # 老版本不认某个属性时只提醒，不假装参数生效
            self._log.warning("设置 YOLOv5 推理参数时部分失败：%s", exc)
        self._model = model
        self._names = normalize_names(getattr(model, "names", None))
        if not self._names:
            raise ValueError("YOLOv5 模型没有可用的 names，无法解析类别")
        self._log.info("YOLO 就绪：%d 个类别（img_size=%d, conf>=%.2f）",
                       len(self._names), self._img_size, self._min_confidence)

    @property
    def names(self):
        return dict(self._names)

    def infer(self, frame_bgr):
        """BGR 帧 → [Box,...]（已按 min_confidence 过滤；NMS 由模型内部做）。"""
        results = self._model(_bgr_to_rgb(frame_bgr), size=self._img_size)
        xyxy = results.xyxy[0]
        if hasattr(xyxy, "detach"):
            xyxy = xyxy.detach().cpu()
        rows = xyxy.tolist() if hasattr(xyxy, "tolist") else xyxy
        names = normalize_names(getattr(results, "names", None)) or self._names

        boxes = []
        for row in rows:
            if len(row) < 6:
                continue
            try:
                x1, y1, x2, y2, confidence, class_value = [float(v) for v in row[:6]]
                class_id = int(round(class_value))
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, confidence)):
                continue
            if confidence < self._min_confidence:
                continue
            boxes.append(Box(x1, y1, x2, y2, confidence, class_id,
                             names.get(class_id, str(class_id))))
        return boxes


def build_backend(config, project_root=None, log=None):
    """按 vision.backend 创建模型适配器；支持内置 yolov5 或 '模块:工厂'。"""
    spec = config.get("backend") or "yolov5"
    if spec == "yolov5":
        return YoloV5Backend(config, project_root=project_root, log=log)
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError("不认识的 vision.backend: %r（应为 yolov5 或 模块:工厂）" % (spec,))
    module_name, sep, factory_name = spec.partition(":")
    if not module_name or not factory_name:
        raise ValueError("vision.backend 必须形如 包.模块:工厂函数")
    factory = getattr(importlib.import_module(module_name), factory_name)
    options = config.get("backend_options") or {}
    if not isinstance(options, dict):
        raise ValueError("vision.backend_options 必须是对象")
    backend = factory(options=options, project_root=project_root, log=log or logger)
    if not hasattr(backend, "names") or not hasattr(backend, "infer"):
        raise TypeError("自定义模型后端必须提供 .names 与 .infer(frame_bgr)")
    return backend
