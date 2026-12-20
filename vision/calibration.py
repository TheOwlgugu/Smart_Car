# -*- coding: utf-8 -*-
"""静态单应标定：像素 → 车体地面系（+x 向前，+y 向左，单位米）。

纯标准库实现，Python 3.6 可用。支持两种标定 JSON：

    {"image_to_ground": [[h00,h01,h02],[h10,h11,h12],[h20,h21,h22]]}
    {"points": [{"pixel":[u,v], "ground":[x,y]}, ...]}   # 至少 4 组

对应点用带 Hartley 归一化的最小二乘 DLT 求单应。求解失败明确报错，
不把坏数据当成可用标定。规格见 Nanodocs/Nano/yolo-vision.md §2。
"""
import argparse
import json
import math
import sys

_EPS = 1e-12


class CalibrationError(ValueError):
    """标定文件/数值不可用。"""


def _is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _as_pair(value, what):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationError("%s 必须是两个数" % what)
    if not _is_number(value[0]) or not _is_number(value[1]):
        raise CalibrationError("%s 含非有限/非数值" % what)
    return float(value[0]), float(value[1])


def _mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _solve(matrix, rhs):
    """高斯-约当消元解小型线性方程组；奇异时报 CalibrationError。"""
    n = len(rhs)
    aug = [[float(matrix[i][j]) for j in range(n)] + [float(rhs[i])]
           for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda row: abs(aug[row][col]))
        pivot = aug[pivot_row][col]
        if not math.isfinite(pivot) or abs(pivot) < 1e-10:
            raise CalibrationError("标定点退化（矩阵奇异），无法求单应")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _least_squares(a, b):
    """法方程 A^T A h = A^T b；a 的每行 8 个系数，b 长度同 a。"""
    unknown = len(a[0])
    normal = []
    for i in range(unknown):
        row = []
        for j in range(unknown):
            row.append(sum(a[k][i] * a[k][j] for k in range(len(a))))
        normal.append(row)
    rhs = [sum(a[k][i] * b[k] for k in range(len(a))) for i in range(unknown)]
    return _solve(normal, rhs)


def _normalizer(points):
    """平移到质心、缩放到平均距离 sqrt(2)；返回 (归一化点, T, T^-1)。"""
    count = float(len(points))
    cx = sum(p[0] for p in points) / count
    cy = sum(p[1] for p in points) / count
    mean_distance = sum(math.hypot(p[0] - cx, p[1] - cy) for p in points) / count
    if not math.isfinite(mean_distance) or mean_distance <= _EPS:
        raise CalibrationError("标定点全部重合，无法求单应")

    scale = math.sqrt(2.0) / mean_distance
    norm = [((p[0] - cx) * scale, (p[1] - cy) * scale) for p in points]
    t = ((scale, 0.0, -scale * cx),
         (0.0, scale, -scale * cy),
         (0.0, 0.0, 1.0))
    t_inv = ((1.0 / scale, 0.0, cx),
             (0.0, 1.0 / scale, cy),
             (0.0, 0.0, 1.0))
    return norm, t, t_inv


class Homography(object):
    """3×3 单应；矩阵只读，投影永不抛异常（无效返回 None）。"""

    def __init__(self, matrix):
        if not isinstance(matrix, (list, tuple)) or len(matrix) != 3:
            raise CalibrationError("image_to_ground 必须是 3×3 矩阵")
        rows = []
        for i, row in enumerate(matrix):
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise CalibrationError("image_to_ground 第 %d 行不是 3 个数" % i)
            if any(not _is_number(v) for v in row):
                raise CalibrationError("image_to_ground 含非有限/非数值")
            rows.append(tuple(float(v) for v in row))
        self._matrix = tuple(rows)

    @property
    def matrix(self):
        return self._matrix

    @classmethod
    def from_correspondences(cls, pairs):
        """pairs: [(u, v, ground_x, ground_y), ...]，至少 4 组。"""
        if not isinstance(pairs, (list, tuple)) or len(pairs) < 4:
            raise CalibrationError("至少需要 4 组像素↔地面对应点")

        pixels = []
        grounds = []
        for index, item in enumerate(pairs):
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise CalibrationError("第 %d 组对应点格式应为 (u,v,gx,gy)" % (index + 1))
            if any(not _is_number(v) for v in item):
                raise CalibrationError("第 %d 组对应点含非有限/非数值" % (index + 1))
            u, v, gx, gy = [float(v) for v in item]
            pixels.append((u, v))
            grounds.append((gx, gy))

        p_norm, t_pixel, _ = _normalizer(pixels)
        g_norm, _, t_ground_inv = _normalizer(grounds)

        a = []
        b = []
        for (u, v), (x, y) in zip(p_norm, g_norm):
            # h22=1，未知量 h00 h01 h02 h10 h11 h12 h20 h21
            a.append([u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v])
            b.append(x)
            a.append([0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v])
            b.append(y)

        h = _least_squares(a, b)
        h_norm = ((h[0], h[1], h[2]),
                  (h[3], h[4], h[5]),
                  (h[6], h[7], 1.0))
        matrix = _mat_mul(t_ground_inv, _mat_mul(h_norm, t_pixel))

        # 单应整体尺度任意；优先把 h22 归一到 1，h22≈0 时按最大元素归一。
        scale = matrix[2][2]
        if abs(scale) <= _EPS:
            scale = max(abs(v) for row in matrix for v in row)
        if not math.isfinite(scale) or abs(scale) <= _EPS:
            raise CalibrationError("求得的单应全零/非有限")
        normalized = tuple(tuple(v / scale for v in row) for row in matrix)
        if any(not math.isfinite(v) for row in normalized for v in row):
            raise CalibrationError("求得的单应含非有限值")
        return cls(normalized)

    def project(self, u, v):
        """像素 → (车体前向米, 车体左向米)；分母近零/非有限返回 None。"""
        if not _is_number(u) or not _is_number(v):
            return None
        u = float(u)
        v = float(v)
        h = self._matrix
        d = h[2][0] * u + h[2][1] * v + h[2][2]
        if not math.isfinite(d) or abs(d) <= _EPS:
            return None
        gx = (h[0][0] * u + h[0][1] * v + h[0][2]) / d
        gy = (h[1][0] * u + h[1][1] * v + h[1][2]) / d
        if not math.isfinite(gx) or not math.isfinite(gy):
            return None
        return gx, gy


def load_calibration(path):
    """读取并校验静态标定 JSON，返回 Homography。"""
    if not path:
        raise CalibrationError("没有配置 vision.calibration")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, IOError) as exc:
        raise CalibrationError("读不了标定文件 %s：%s" % (path, exc))
    except ValueError as exc:
        raise CalibrationError("标定 JSON 解析失败 %s：%s" % (path, exc))

    if not isinstance(data, dict):
        raise CalibrationError("标定 JSON 顶层必须是对象")
    has_matrix = "image_to_ground" in data
    has_points = "points" in data
    if has_matrix and has_points:
        raise CalibrationError("标定 JSON 只能给 image_to_ground 或 points 之一")
    if has_matrix:
        return Homography(data["image_to_ground"])
    if not has_points:
        raise CalibrationError("标定 JSON 缺 image_to_ground / points")

    points = data["points"]
    if not isinstance(points, list):
        raise CalibrationError("标定 points 必须是列表")
    pairs = []
    for index, item in enumerate(points):
        if not isinstance(item, dict):
            raise CalibrationError("第 %d 组对应点不是对象" % (index + 1))
        pixel = _as_pair(item.get("pixel"), "第 %d 组 pixel" % (index + 1))
        ground = _as_pair(item.get("ground"), "第 %d 组 ground" % (index + 1))
        pairs.append((pixel[0], pixel[1], ground[0], ground[1]))
    return Homography.from_correspondences(pairs)


def _format_matrix(matrix):
    return "\n".join("  [%s]" % ", ".join("%.10g" % v for v in row)
                     for row in matrix)


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验静态单应标定文件")
    parser.add_argument("--check", required=True, metavar="JSON", help="标定 JSON 路径")
    args = parser.parse_args(argv)
    try:
        calibration = load_calibration(args.check)
    except CalibrationError as exc:
        sys.stderr.write("ERROR: %s\n" % exc)
        return 2
    sys.stdout.write("OK 3x3 image_to_ground:\n%s\n" % _format_matrix(calibration.matrix))
    return 0


if __name__ == "__main__":
    sys.exit(main())
