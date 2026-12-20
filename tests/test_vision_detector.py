# -*- coding: utf-8 -*-
"""M3b 检测层纯函数、队列满丢旧、循环注入（不装 torch/cv2）。"""
import os
import sys
import tempfile
import unittest
from collections import deque
from queue import Empty, Full
from unittest import mock

from vision.contract import Box, Detection
from vision.detector import offer_latest, project_boxes, run_detector
from vision.yolo import (YoloV5Backend, normalize_names,
                         resolve_obstacle_classes, resolve_path)
from vision.calibration import Homography


class FakeQueue(object):
    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self.items = deque()

    def put_nowait(self, item):
        if self.maxsize and len(self.items) >= self.maxsize:
            raise Full
        self.items.append(item)

    def get_nowait(self):
        if not self.items:
            raise Empty
        return self.items.popleft()


class TestOfferLatest(unittest.TestCase):
    def test_normal_put(self):
        q = FakeQueue(2)
        self.assertTrue(offer_latest(q, "a"))
        self.assertEqual(list(q.items), ["a"])

    def test_full_drops_oldest_and_keeps_newest(self):
        q = FakeQueue(2)
        offer_latest(q, "old1")
        offer_latest(q, "old2")
        tracker = {}
        self.assertTrue(offer_latest(q, "new", tracker))
        self.assertEqual(list(q.items), ["old2", "new"])
        self.assertEqual(tracker["dropped_old"], 1)

    def test_single_slot_always_latest(self):
        q = FakeQueue(1)
        for value in range(10):
            offer_latest(q, value)
        self.assertEqual(list(q.items), [9])


class TestClassSelection(unittest.TestCase):
    NAMES = ["cone", "person", "car"]

    def test_normalize_list_and_dict(self):
        self.assertEqual(normalize_names(self.NAMES), {0: "cone", 1: "person", 2: "car"})
        self.assertEqual(normalize_names({"2": "car", "bad": "x"}),
                         {2: "car"})
        self.assertEqual(normalize_names(None), {})

    def test_empty_none_all_mean_all(self):
        for spec in (None, [], "all"):
            with self.subTest(spec=spec):
                self.assertEqual(resolve_obstacle_classes(spec, self.NAMES),
                                 frozenset([0, 1, 2]))

    def test_names_ids_and_mixed(self):
        self.assertEqual(resolve_obstacle_classes(["cone"], self.NAMES), frozenset([0]))
        self.assertEqual(resolve_obstacle_classes([2], self.NAMES), frozenset([2]))
        self.assertEqual(resolve_obstacle_classes(["cone", 2], self.NAMES),
                         frozenset([0, 2]))

    def test_unknown_name_or_id_rejected(self):
        with self.assertRaises(ValueError):
            resolve_obstacle_classes(["dog"], self.NAMES)
        with self.assertRaises(ValueError):
            resolve_obstacle_classes([9], self.NAMES)
        with self.assertRaises(ValueError):
            resolve_obstacle_classes(["all", "cone"], self.NAMES)
        with self.assertRaises(ValueError):
            resolve_obstacle_classes([True], self.NAMES)
        with self.assertRaises(ValueError):
            resolve_obstacle_classes(5, self.NAMES)

    def test_empty_model_names_cannot_expand_all(self):
        with self.assertRaises(ValueError):
            resolve_obstacle_classes([], {})

    def test_relative_path_resolved_against_project_root(self):
        self.assertEqual(resolve_path("vision/calib.json", "D:/some/root"),
                         os.path.abspath(os.path.join("D:/some/root", "vision/calib.json")))
        self.assertEqual(resolve_path("relative.json", "/tmp/root"),
                         os.path.abspath("/tmp/root/relative.json"))


class TestProjectBoxes(unittest.TestCase):
    def test_bottom_center_used_and_confidence_kept(self):
        h = Homography([[0.1, 0, 0], [0, 0.2, 0], [0, 0, 1]])
        boxes = [Box(10, 20, 30, 50, 0.8, 1, "cone")]
        result = project_boxes(boxes, h, frozenset([1]), 12.5)
        self.assertEqual(len(result), 1)
        # u=(10+30)/2=20 -> gx=2；v=y2=50 -> gy=10（不是框中心）
        self.assertEqual(result[0], Detection(2.0, 10.0, 0.8, 12.5))

    def test_class_filter_and_invalid_projection(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        boxes = [Box(0, 0, 10, 10, 0.9, 0, "person"),
                 Box(0, 0, 10, 10, 0.9, 1, "cone")]
        self.assertEqual(project_boxes(boxes, h, frozenset([1]), 1.0),
                         [Detection(5.0, 10.0, 0.9, 1.0)])
        zero_denominator = Homography([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(project_boxes([boxes[1]], zero_denominator,
                                       frozenset([1]), 1.0), [])

    def test_non_finite_box_is_dropped(self):
        h = Homography([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        box = Box(0, 0, 10, 10, float("nan"), 1, "cone")
        self.assertEqual(project_boxes([box], h, frozenset([1]), 1.0), [])


class FakeCamera(object):
    def __init__(self, reads):
        self.reads = deque(reads)
        self.released = False

    def read(self):
        if not self.reads:
            return False, None
        return self.reads.popleft()

    def release(self):
        self.released = True


class FakeBackend(object):
    names = {0: "cone", 1: "person"}

    def __init__(self):
        self.frames = []

    def infer(self, frame):
        self.frames.append(frame)
        if frame == "f1":
            return [Box(0, 10, 20, 30, 0.9, 0, "cone"),
                    Box(0, 0, 10, 10, 0.95, 1, "person")]
        return [Box(20, 20, 40, 50, 0.7, 0, "cone")]


class TestRunDetector(unittest.TestCase):
    def config(self):
        return {"backend": "yolov5", "calibration": "calibration.json",
                "obstacle_classes": ["cone"], "camera": {"source": 99},
                "min_confidence": 0.5}

    def test_loop_filters_and_emits_ground_detections(self):
        backend = FakeBackend()
        camera = FakeCamera([(True, "f1"), (True, "f2")])
        builder_calls = []
        calibration_paths = []
        clock_values = iter([10.0, 11.0])
        seen_frames = []
        detections = []

        def backend_factory(cfg, project_root=None, log=None):
            builder_calls.append((cfg, project_root, log))
            return backend

        def calibration_loader(path):
            calibration_paths.append(path)
            return Homography([[0.01, 0, 0], [0, 0.01, 0], [0, 0, 1]])

        def camera_factory(cfg):
            return camera

        stats = run_detector(
            self.config(), sink=detections.append, max_frames=2,
            project_root="/tmp/project", backend_factory=backend_factory,
            calibration_loader=calibration_loader, camera_factory=camera_factory,
            clock=lambda: next(clock_values),
            on_frame=lambda ts, boxes, dets, frame: seen_frames.append(
                (ts, len(boxes), len(dets), frame)),
        )
        self.assertEqual(stats, {"frames": 2, "boxes": 3, "detections": 2})
        self.assertEqual(detections, [
            Detection(0.1, 0.3, 0.9, 10.0),
            Detection(0.3, 0.5, 0.7, 11.0),
        ])
        self.assertEqual(len(builder_calls), 1)
        self.assertEqual(calibration_paths,
                         [os.path.abspath(os.path.join("/tmp/project", "calibration.json"))])
        self.assertEqual(seen_frames, [(10.0, 2, 1, "f1"), (11.0, 1, 1, "f2")])
        self.assertTrue(camera.released)

    def test_one_read_failure_retries_then_succeeds(self):
        backend = FakeBackend()
        camera = FakeCamera([(False, None), (True, "f2")])
        with mock.patch("vision.detector.time.sleep", lambda _: None):
            stats = run_detector(
                self.config(), max_frames=1, project_root="/tmp/project",
                backend_factory=lambda cfg, project_root=None, log=None: backend,
                calibration_loader=lambda path: Homography(
                    [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                camera_factory=lambda cfg: camera,
                clock=lambda: 20.0,
            )
        self.assertEqual(stats["frames"], 1)
        self.assertEqual(len(backend.frames), 1)
        self.assertTrue(camera.released)

    def test_too_many_read_failures_raises_and_releases(self):
        camera = FakeCamera([])
        with mock.patch("vision.detector.time.sleep", lambda _: None):
            with self.assertRaises(RuntimeError):
                run_detector(
                    self.config(), max_frames=1, project_root="/tmp/project",
                    backend_factory=lambda cfg, project_root=None, log=None: FakeBackend(),
                    calibration_loader=lambda path: Homography(
                        [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                    camera_factory=lambda cfg: camera,
                )
        self.assertTrue(camera.released)

    def test_already_set_stop_event_reads_zero_frames(self):
        camera = FakeCamera([(True, "f1")])

        class Stop(object):
            def is_set(self):
                return True

        stats = run_detector(
            self.config(), stop_event=Stop(), project_root="/tmp/project",
            backend_factory=lambda cfg, project_root=None, log=None: FakeBackend(),
            calibration_loader=lambda path: Homography(
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            camera_factory=lambda cfg: camera,
        )
        self.assertEqual(stats["frames"], 0)
        self.assertTrue(camera.released)


class _FakeHub(object):
    def __init__(self, model):
        self.model = model
        self.calls = []

    def load(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.model


class _FakeCuda(object):
    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available


class _FakeTensor(object):
    def __init__(self, rows):
        self.rows = rows

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class _FakeResults(object):
    def __init__(self, rows, names):
        self.xyxy = [_FakeTensor(rows)]
        self.names = names


class _FakeYoloModel(object):
    def __init__(self):
        self.names = ["cone", "person"]
        self.moved = []
        self.calls = []

    def to(self, device):
        self.moved.append(device)
        return self

    def __call__(self, frame, size=640):
        self.calls.append((frame, size))
        return _FakeResults([
            [10, 20, 30, 40, 0.9, 0],
            [1, 2, 3, 4, 0.7, 1],
            [5, 6, 7, 8, 0.5, 0],
        ], self.names)


class _FakeRGBView(object):
    def __init__(self, data):
        self.data = data

    def copy(self):
        return self


class _FakeBGRFrame(object):
    ndim = 3
    shape = (4, 5, 3)

    def __init__(self):
        self.key = None
        self.view = _FakeRGBView(("R", "G", "B"))

    def __getitem__(self, key):
        self.key = key
        return self.view


class TestYoloV5Backend(unittest.TestCase):
    def make_files(self):
        root = tempfile.mkdtemp()
        os.mkdir(os.path.join(root, "yolov5"))
        with open(os.path.join(root, "yolov5", "best.pt"), "wb") as handle:
            handle.write(b"fake")
        return root

    def test_missing_local_files_rejected_before_importing_torch(self):
        with self.assertRaises(ValueError):
            YoloV5Backend({"repo_dir": "missing-repo", "weights": "missing.pt"},
                          project_root=tempfile.gettempdir())

    def test_loads_local_hub_and_decodes_filtered_boxes(self):
        import shutil
        root = self.make_files()
        try:
            model = _FakeYoloModel()
            hub = _FakeHub(model)

            class FakeTorch(object):
                cuda = _FakeCuda(False)

            FakeTorch.hub = hub
            config = {"repo_dir": "yolov5", "weights": "yolov5/best.pt",
                      "device": "cpu", "img_size": 320, "iou": 0.5,
                      "max_det": 10, "min_confidence": 0.6}
            with mock.patch.dict(sys.modules, {"torch": FakeTorch}):
                backend = YoloV5Backend(config, project_root=root)
            self.assertEqual(len(hub.calls), 1)
            args, kwargs = hub.calls[0]
            self.assertEqual(args, (os.path.join(root, "yolov5"), "custom"))
            self.assertEqual(kwargs, {"path": os.path.join(root, "yolov5", "best.pt"),
                                      "source": "local"})
            self.assertEqual(model.moved, ["cpu"])
            self.assertEqual(model.conf, 0.6)
            self.assertEqual(model.iou, 0.5)
            self.assertEqual(model.max_det, 10)
            self.assertEqual(backend.names, {0: "cone", 1: "person"})
            boxes = backend.infer("frame")
            self.assertEqual(model.calls, [("frame", 320)])
            self.assertEqual(boxes, [
                Box(10.0, 20.0, 30.0, 40.0, 0.9, 0, "cone"),
                Box(1.0, 2.0, 3.0, 4.0, 0.7, 1, "person"),
            ])
            bgr = _FakeBGRFrame()
            backend.infer(bgr)
            self.assertEqual(bgr.key, (Ellipsis, slice(None, None, -1)),
                             "BGR 相机帧必须翻成 RGB 再喂 AutoShape")
            self.assertIs(model.calls[-1][0], bgr.view)
        finally:
            shutil.rmtree(root)

    def test_cuda_device_unavailable_is_explicit_error(self):
        import shutil
        root = self.make_files()
        try:
            class FakeTorch(object):
                cuda = _FakeCuda(False)
                hub = _FakeHub(_FakeYoloModel())
            with mock.patch.dict(sys.modules, {"torch": FakeTorch}):
                with self.assertRaises(RuntimeError) as caught:
                    YoloV5Backend({"repo_dir": "yolov5", "weights": "yolov5/best.pt",
                                   "device": "cuda:0"}, project_root=root)
            self.assertIn("cuda", str(caught.exception).lower())
        finally:
            shutil.rmtree(root)


def setUpModule():
    import logging
    logging.disable(logging.CRITICAL)


def tearDownModule():
    import logging
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
