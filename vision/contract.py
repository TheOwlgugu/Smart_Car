# -*- coding: utf-8 -*-
"""视觉模块跨进程/跨层传递的轻量数据结构（Python 3.6 无 dataclasses）。"""
from collections import namedtuple

#: 子进程结果队列的消息：车体地面系 (x=前, y=左，单位米)、置信度、抓帧单调时钟。
Detection = namedtuple("Detection", "x y conf ts")

#: 模型适配器的单个检测框：像素坐标 (x1,y1)-(x2,y2)、置信度、类别 id/名。
Box = namedtuple("Box", "x1 y1 x2 y2 conf class_id class_name")

#: 父进程注入的车体位姿：世界米数 (x,y) 与弧度 yaw（0=+X 东，逆时针为正）。
Pose = namedtuple("Pose", "x y yaw")
