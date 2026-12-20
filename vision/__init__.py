# -*- coding: utf-8 -*-
"""M3b：YOLO 视觉障碍识别（独立推理进程 + 父进程纯逻辑门控）。

规格见 Nanodocs/Nano/yolo-vision.md。视觉只产障碍候选，不参与运动/停车控制。
包导入本身不依赖 torch / cv2。
"""
