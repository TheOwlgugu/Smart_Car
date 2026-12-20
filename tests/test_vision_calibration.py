# -*- coding: utf-8 -*-
"""M3b 静态单应标定的纯逻辑单测（不需要 cv2/torch）。"""
import contextlib
import io
import json
import math
import os
import tempfile
import unittest

from vision import calibration
from vision.calibration import (CalibrationError, Homography,
                                load_calibration)


def approx_matrix(rows):
    return [[round(v, 9) for v in row] for row in rows]


class TestHomography(unittest.TestCase):
    def test_identity_projection(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(h.project(12.5, -3.0), (12.5, -3.0))

    def test_affine_scale_and_translation(self):
        h = Homography([[2, 0, 10], [0, 3, 20], [0, 0, 1]])
        self.assertEqual(h.project(1.0, 2.0), (12.0, 26.0))

    def test_projective_denominator(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [0.1, 0, 1]])
        x, y = h.project(10.0, 4.0)
        self.assertAlmostEqual(x, 5.0)
        self.assertAlmostEqual(y, 2.0)

    def test_zero_denominator_is_invalid(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [1, 0, -10]])
        self.assertIsNone(h.project(10.0, 0.0))

    def test_non_numeric_or_non_finite_is_invalid(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertIsNone(h.project(float("nan"), 1.0))
        self.assertIsNone(h.project("1", 1.0))
        self.assertIsNone(h.project(True, 1.0))

    def test_bad_matrix_shapes_are_rejected(self):
        for bad in (None, [1, 2, 3],
                    [[1, 0], [0, 1]],
                    [[1, 0, 0], [0, 1, "x"], [0, 0, 1]],
                    [[1, 0, 0], [0, float("inf"), 0], [0, 0, 1]]):
            with self.subTest(bad=bad):
                with self.assertRaises(CalibrationError):
                    Homography(bad)

    def test_matrix_is_copied_and_read_only(self):
        source = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        h = Homography(source)
        source[0][0] = 99.0
        self.assertEqual(h.matrix[0][0], 1.0)


class TestFromCorrespondences(unittest.TestCase):
    def test_identity_correspondences(self):
        pairs = [(0, 0, 0, 0), (100, 0, 1, 0),
                 (0, 100, 0, 1), (100, 100, 1, 1)]
        h = Homography.from_correspondences(pairs)
        for u, v, gx, gy in pairs:
            x, y = h.project(u, v)
            self.assertAlmostEqual(x, gx, places=7)
            self.assertAlmostEqual(y, gy, places=7)

    def test_pixel_origin_offset_and_ground_axes(self):
        # 图像中心 -> 车体 (0,0)；像素向右/向下分别对应地面 +x/+y 的示例线性映射。
        pairs = [(320, 240, 0, 0), (420, 240, 1, 0),
                 (320, 340, 0, 1), (420, 340, 1, 1)]
        h = Homography.from_correspondences(pairs)
        self.assertAlmostEqual(h.project(320, 240)[0], 0.0, places=7)
        self.assertAlmostEqual(h.project(320, 240)[1], 0.0, places=7)
        self.assertAlmostEqual(h.project(420, 240)[0], 1.0, places=7)
        self.assertAlmostEqual(h.project(320, 340)[1], 1.0, places=7)

    def test_more_than_four_points_least_squares(self):
        pairs = []
        for u, v in [(10, 20), (210, 25), (15, 170), (215, 175), (120, 90)]:
            pairs.append((u, v, (u - 10) / 100.0, (v - 20) / 100.0))
        h = Homography.from_correspondences(pairs)
        for u, v, gx, gy in pairs:
            x, y = h.project(u, v)
            self.assertAlmostEqual(x, gx, places=7)
            self.assertAlmostEqual(y, gy, places=7)

    def test_too_few_points_raise(self):
        with self.assertRaises(CalibrationError):
            Homography.from_correspondences([(0, 0, 0, 0)] * 3)

    def test_all_points_coincide_raise(self):
        with self.assertRaises(CalibrationError):
            Homography.from_correspondences([(1, 2, 0, 0)] * 4)

    def test_collinear_source_points_raise(self):
        pairs = [(0, 0, 0, 0), (100, 0, 1, 0),
                 (200, 0, 2, 0), (300, 0, 3, 0)]
        with self.assertRaises(CalibrationError):
            Homography.from_correspondences(pairs)

    def test_bad_pair_values_raise(self):
        with self.assertRaises(CalibrationError):
            Homography.from_correspondences([(0, 0, 0), (1, 0, 1, 0),
                                              (0, 1, 0, 1), (1, 1, 1, 1)])
        with self.assertRaises(CalibrationError):
            Homography.from_correspondences([(True, 0, 0, 0), (1, 0, 1, 0),
                                              (0, 1, 0, 1), (1, 1, 1, 1)])


class _TempJson(object):
    def __init__(self, data, raw=None):
        self.data = data
        self.raw = raw
        self.path = None

    def __enter__(self):
        fd, self.path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(self.path, "w", encoding="utf-8") as handle:
            if self.raw is not None:
                handle.write(self.raw)
            else:
                json.dump(self.data, handle)
        return self.path

    def __exit__(self, exc_type, exc, tb):
        try:
            os.remove(self.path)
        except OSError:
            pass


class TestLoadCalibration(unittest.TestCase):
    def test_load_matrix_file(self):
        data = {"image_to_ground": [[0.1, 0, -1], [0, 0.2, -2], [0, 0, 1]]}
        with _TempJson(data) as path:
            h = load_calibration(path)
        self.assertAlmostEqual(h.project(10, 10)[0], 0.0)
        self.assertAlmostEqual(h.project(10, 10)[1], 0.0)

    def test_load_points_file(self):
        data = {"points": [
            {"pixel": [0, 0], "ground": [0, 0]},
            {"pixel": [100, 0], "ground": [1, 0]},
            {"pixel": [0, 100], "ground": [0, 1]},
            {"pixel": [100, 100], "ground": [1, 1]},
        ]}
        with _TempJson(data) as path:
            h = load_calibration(path)
        self.assertAlmostEqual(h.project(50, 50)[0], 0.5, places=7)
        self.assertAlmostEqual(h.project(50, 50)[1], 0.5, places=7)

    def test_both_forms_rejected(self):
        data = {"image_to_ground": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "points": []}
        with _TempJson(data) as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)

    def test_missing_file_or_fields_rejected(self):
        with self.assertRaises(CalibrationError):
            load_calibration("")
        with self.assertRaises(CalibrationError):
            load_calibration("definitely-not-a-file.json")
        with _TempJson({}) as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)
        with _TempJson({"points": "bad"}) as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)

    def test_bad_json_and_bad_points_rejected(self):
        with _TempJson(None, raw="{broken") as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)
        bad = {"points": [{"pixel": [0, 0], "ground": [0, 0]}] * 4}
        with _TempJson(bad) as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)
        bad = {"points": [
            {"pixel": [0, 0], "ground": [0]},
            {"pixel": [100, 0], "ground": [1, 0]},
            {"pixel": [0, 100], "ground": [0, 1]},
            {"pixel": [100, 100], "ground": [1, 1]},
        ]}
        with _TempJson(bad) as path:
            with self.assertRaises(CalibrationError):
                load_calibration(path)


class TestCalibrationCli(unittest.TestCase):
    def test_check_success_prints_ok(self):
        data = {"image_to_ground": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
        out = io.StringIO()
        err = io.StringIO()
        with _TempJson(data) as path:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = calibration.main(["--check", path])
        self.assertEqual(code, 0)
        self.assertIn("OK 3x3", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_check_failure_nonzero(self):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = calibration.main(["--check", "missing-file.json"])
        self.assertEqual(code, 2)
        self.assertIn("ERROR", err.getvalue())


if __name__ == "__main__":
    unittest.main()
