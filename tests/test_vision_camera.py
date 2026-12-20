# -*- coding: utf-8 -*-
"""M3b 相机拍照冒烟：假 cv2 覆盖参数/读帧/保存/释放/自动探测，不碰真实相机。"""
import contextlib
import io
import json
import logging
import os
import tempfile
import unittest
from collections import deque

from tools import capture_photo as cli
from vision import camera
from vision.camera import capture_photo, open_capture, save_frame


class _Log(object):
    def __init__(self):
        self.warnings = []
        self.infos = []

    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        self.infos.append(args[0] % args[1:] if len(args) > 1 else args[0])

    def warning(self, *args, **kwargs):
        self.warnings.append(args[0] % args[1:] if len(args) > 1 else args[0])


class FakeEncoded(object):
    def __init__(self, data):
        self._data = data

    def tobytes(self):
        return self._data


class FakeFrame(object):
    def __init__(self, width=640, height=480, tag="frame"):
        self.shape = (height, width, 3)
        self.size = width * height * 3
        self.tag = tag


class FakeCapture(object):
    def __init__(self, owner, source, api):
        self.owner = owner
        self.source = source
        self.api = api
        self.opened = owner.accepts(source, api)
        self.props = {}
        self.released = False
        self.read_calls = 0
        self.reads = deque(owner.reads.get(source, []))

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        self.read_calls += 1
        if not self.opened or not self.reads:
            return False, None
        return self.reads.popleft()

    def release(self):
        self.released = True


class FakeCV2(object):
    CAP_ANY = 0
    CAP_V4L2 = 200
    CAP_GSTREAMER = 1800
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5
    CAP_PROP_BUFFERSIZE = 38

    def __init__(self, open_sources=None, reads=None, encode_ok=True):
        self.open_sources = set(open_sources or [])
        self.reads = dict(reads or {})
        self.encode_ok = encode_ok
        self.created = []
        self.encoded = []

    def accepts(self, source, api):
        return source in self.open_sources

    def VideoCapture(self, source, api):
        cap = FakeCapture(self, source, api)
        self.created.append(cap)
        return cap

    def imencode(self, ext, frame):
        self.encoded.append((ext, frame))
        if not self.encode_ok:
            return False, None
        tag = getattr(frame, "tag", "frame").encode("ascii")
        return True, FakeEncoded(b"IMAGE:" + ext.encode("ascii") + b":" + tag)


class TestOpenCapture(unittest.TestCase):
    def test_opens_configured_index_api_and_sets_properties(self):
        cv2 = FakeCV2(open_sources={2})
        log = _Log()
        cap = open_capture({"source": 2, "api": "v4l2", "width": 800,
                            "height": 600, "fps": 15, "buffer_size": 1},
                           cv2_module=cv2, log=log)
        self.assertTrue(cap.isOpened())
        self.assertEqual(cap.source, 2)
        self.assertEqual(cap.api, cv2.CAP_V4L2)
        self.assertEqual(cap.props, {
            cv2.CAP_PROP_FRAME_WIDTH: 800.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 600.0,
            cv2.CAP_PROP_FPS: 15.0,
            cv2.CAP_PROP_BUFFERSIZE: 1.0,
        })
        self.assertTrue(any("相机已打开" in message for message in log.infos))

    def test_numeric_string_source_converted_to_integer(self):
        cv2 = FakeCV2(open_sources={2})
        cap = open_capture({"source": "2", "api": "any"}, cv2_module=cv2, log=_Log())
        self.assertEqual(cap.source, 2)
        self.assertEqual(cap.api, cv2.CAP_ANY)

    def test_gstreamer_pipeline_passed_through(self):
        pipeline = "videotestsrc ! videoconvert ! appsink"
        cv2 = FakeCV2(open_sources={pipeline})
        cap = open_capture({"source": pipeline, "api": "gstreamer",
                            "width": 1280, "height": 720, "fps": 30, "buffer_size": 1},
                           cv2_module=cv2, log=_Log())
        self.assertEqual(cap.source, pipeline)
        self.assertEqual(cap.api, cv2.CAP_GSTREAMER)
        self.assertEqual(cap.props, {},
                         "GStreamer 管线参数由 caps 决定，打开后不应再 set 触发重新协商")

    def test_string_source_without_gstreamer_rejected(self):
        cv2 = FakeCV2(open_sources={"not-an-index"})
        with self.assertRaises(ValueError):
            open_capture({"source": "not-an-index", "api": "any"},
                         cv2_module=cv2, log=_Log())
        self.assertEqual(cv2.created, [])

    def test_unknown_api_and_bool_source_rejected(self):
        with self.assertRaises(ValueError):
            open_capture({"source": 0, "api": "bogus"}, cv2_module=FakeCV2(), log=_Log())
        with self.assertRaises(ValueError):
            open_capture({"source": True}, cv2_module=FakeCV2(), log=_Log())

    def test_open_failure_is_released_and_reported(self):
        cv2 = FakeCV2(open_sources=set())
        with self.assertRaises(RuntimeError):
            open_capture({"source": 0}, cv2_module=cv2, log=_Log())
        self.assertEqual(len(cv2.created), 1)
        self.assertTrue(cv2.created[0].released)


class TestSaveFrame(unittest.TestCase):
    def test_creates_directory_and_writes_encoded_bytes_atomically(self):
        cv2 = FakeCV2()
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "nested", "shot.jpg")
            result = save_frame(FakeFrame(tag="one"), path, cv2_module=cv2)
            self.assertEqual(result["path"], path)
            self.assertEqual(result["bytes"], os.path.getsize(path))
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"IMAGE:.jpg:one")
            self.assertFalse(os.path.exists(path + ".tmp"))
            self.assertEqual(cv2.encoded[0][0], ".jpg")
            self.assertEqual(cv2.encoded[0][1].tag, "one")

    def test_png_and_uppercase_extension(self):
        cv2 = FakeCV2()
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "shot.PNG")
            save_frame(FakeFrame(), path, cv2_module=cv2)
            self.assertEqual(cv2.encoded[0][0], ".png")

    def test_bad_extension_and_missing_frame_rejected_before_cv2(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                save_frame(FakeFrame(), os.path.join(root, "shot.gif"))
            with self.assertRaises(ValueError):
                save_frame(None, os.path.join(root, "shot.jpg"))

    def test_encode_false_raises_and_leaves_no_file(self):
        cv2 = FakeCV2(encode_ok=False)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "shot.jpg")
            with self.assertRaises(RuntimeError):
                save_frame(FakeFrame(), path, cv2_module=cv2)
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))


class TestCapturePhoto(unittest.TestCase):
    def test_warmup_discards_then_saves_exactly_one_frame_and_releases(self):
        frames = [(True, FakeFrame(width=320, height=240, tag="warm1")),
                  (True, FakeFrame(width=320, height=240, tag="warm2")),
                  (True, FakeFrame(width=320, height=240, tag="final"))]
        cv2 = FakeCV2(open_sources={0}, reads={0: frames})
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "out", "photo.jpg")
            result = capture_photo({"source": 0, "api": "any"}, path,
                                   warmup_frames=2, cv2_module=cv2, log=_Log())
            self.assertEqual(result["width"], 320)
            self.assertEqual(result["height"], 240)
            self.assertEqual(result["warmup_frames"], 2)
            self.assertEqual(result["bytes"], os.path.getsize(path))
            with open(path, "rb") as handle:
                self.assertIn(b"final", handle.read())
        self.assertEqual(cv2.created[0].read_calls, 3)
        self.assertEqual(len(cv2.encoded), 1)
        self.assertEqual(cv2.encoded[0][1].tag, "final")
        self.assertTrue(cv2.created[0].released)

    def test_zero_warmup_reads_and_saves_once(self):
        cv2 = FakeCV2(open_sources={0}, reads={0: [(True, FakeFrame(tag="only"))]})
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "photo.jpg")
            capture_photo({"source": 0}, path, warmup_frames=0,
                          cv2_module=cv2, log=_Log())
        self.assertEqual(cv2.created[0].read_calls, 1)
        self.assertTrue(cv2.created[0].released)

    def test_read_failure_retries_then_raises_and_releases(self):
        cv2 = FakeCV2(open_sources={0}, reads={0: [(False, None), (False, None)]})
        sleeps = []
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "photo.jpg")
            with self.assertRaises(RuntimeError):
                capture_photo({"source": 0}, path, warmup_frames=0,
                              max_read_failures=2, cv2_module=cv2,
                              log=_Log(), sleep=sleeps.append)
            self.assertFalse(os.path.exists(path))
        self.assertEqual(sleeps, [camera._READ_RETRY_SLEEP])
        self.assertEqual(cv2.created[0].read_calls, 2)
        self.assertTrue(cv2.created[0].released)

    def test_zero_size_frame_treated_as_failure(self):
        empty = FakeFrame(width=0, height=0, tag="empty")
        cv2 = FakeCV2(open_sources={0}, reads={0: [(True, empty)]})
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):
                capture_photo({"source": 0}, os.path.join(root, "x.jpg"),
                              warmup_frames=0, max_read_failures=1,
                              cv2_module=cv2, log=_Log(), sleep=lambda _: None)
        self.assertTrue(cv2.created[0].released)
        self.assertEqual(cv2.encoded, [])

    def test_bad_warmup_or_failure_budget_rejected(self):
        for kwargs in ({"warmup_frames": -1}, {"warmup_frames": True},
                       {"max_read_failures": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    capture_photo({"source": 0}, "x.jpg", cv2_module=FakeCV2(), **kwargs)


class TestCaptureCli(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = self.temp.name
        self.config = os.path.join(self.root, "config.json")
        with open(self.config, "w", encoding="utf-8") as handle:
            json.dump({"vision": {"camera": {
                "source": 0, "api": "any", "width": 640, "height": 480,
                "fps": 30, "buffer_size": 1}}}, handle)
        self.output = os.path.join(self.root, "shots", "photo.jpg")

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, extra, cv2):
        argv = ["--config", self.config, "--output", self.output, "--warmup", "0"] + list(extra)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(argv, cv2_module=cv2)
        return code, out.getvalue()

    def test_auto_probe_falls_back_to_next_usb_index(self):
        cv2 = FakeCV2(open_sources={1}, reads={1: [(True, FakeFrame(tag="usb1"))]})
        code, out = self.run_cli([], cv2)
        self.assertEqual(code, 0)
        self.assertIn("拍照成功", out)
        self.assertIn(self.output, out)
        self.assertEqual([cap.source for cap in cv2.created], [0, 1])
        self.assertTrue(os.path.isfile(self.output))
        self.assertTrue(all(cap.released for cap in cv2.created))

    def test_auto_probe_falls_back_to_csi_pipeline(self):
        cv2 = FakeCV2(open_sources={cli.CSI_PIPELINE},
                      reads={cli.CSI_PIPELINE: [(True, FakeFrame(tag="csi"))]})
        code, out = self.run_cli([], cv2)
        self.assertEqual(code, 0)
        self.assertIn("拍照成功", out)
        # 主配置 0 → 探测 1..4 → CSI；索引 0 已在主配置尝试，不重复。
        self.assertEqual([cap.source for cap in cv2.created],
                         [0, 1, 2, 3, 4, cli.CSI_PIPELINE])
        self.assertEqual(cv2.created[-1].api, cv2.CAP_GSTREAMER)

    def test_no_probe_only_tries_configured_camera(self):
        cv2 = FakeCV2(open_sources={1}, reads={1: [(True, FakeFrame())]})
        code, out = self.run_cli(["--no-probe"], cv2)
        self.assertEqual(code, 2)
        self.assertEqual([cap.source for cap in cv2.created], [0])
        self.assertFalse(os.path.exists(self.output))
        self.assertNotIn("拍照成功", out)

    def test_explicit_csi_uses_gstreamer_without_usb_probe(self):
        cv2 = FakeCV2(open_sources={cli.CSI_PIPELINE},
                      reads={cli.CSI_PIPELINE: [(True, FakeFrame(tag="csi"))]})
        code, out = self.run_cli(["--csi"], cv2)
        self.assertEqual(code, 0)
        self.assertEqual(len(cv2.created), 1)
        self.assertEqual(cv2.created[0].source, cli.CSI_PIPELINE)
        self.assertEqual(cv2.created[0].api, cv2.CAP_GSTREAMER)

    def test_explicit_source_string_auto_selects_gstreamer(self):
        pipeline = "videotestsrc ! videoconvert ! appsink"
        cv2 = FakeCV2(open_sources={pipeline},
                      reads={pipeline: [(True, FakeFrame(tag="pipe"))]})
        code, _ = self.run_cli(["--source", pipeline], cv2)
        self.assertEqual(code, 0)
        self.assertEqual(len(cv2.created), 1)
        self.assertEqual(cv2.created[0].api, cv2.CAP_GSTREAMER)

    def test_explicit_source_numeric_is_int_and_disables_probe(self):
        cv2 = FakeCV2(open_sources={0}, reads={0: [(True, FakeFrame(tag="ok"))]})
        code, _ = self.run_cli(["--source", "0"], cv2)
        self.assertEqual(code, 0)
        self.assertEqual(len(cv2.created), 1)
        self.assertIs(type(cv2.created[0].source), int)

    def test_override_width_height_fps_reach_capture(self):
        cv2 = FakeCV2(open_sources={0}, reads={0: [(True, FakeFrame(tag="ok"))]})
        code, _ = self.run_cli(["--source", "0", "--api", "v4l2",
                                "--width", "800", "--height", "600", "--fps", "10"], cv2)
        self.assertEqual(code, 0)
        cap = cv2.created[0]
        self.assertEqual(cap.props[cv2.CAP_PROP_FRAME_WIDTH], 800.0)
        self.assertEqual(cap.props[cv2.CAP_PROP_FRAME_HEIGHT], 600.0)
        self.assertEqual(cap.props[cv2.CAP_PROP_FPS], 10.0)

    def test_missing_config_is_exit_2(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["--config", os.path.join(self.root, "missing.json")],
                            cv2_module=FakeCV2())
        self.assertEqual(code, 2)

    def test_list_video_devices_reads_sysfs_names_in_numeric_order(self):
        dev_root = os.path.join(self.root, "dev")
        sysfs_root = os.path.join(self.root, "sysfs")
        os.makedirs(dev_root)
        for name, label in (("video10", "Camera Ten"), ("video1", "USB Cam"), ("video0", "CSI Cam")):
            open(os.path.join(dev_root, name), "wb").close()
            os.makedirs(os.path.join(sysfs_root, name))
            with open(os.path.join(sysfs_root, name, "name"), "w", encoding="utf-8") as handle:
                handle.write(label + "\n")
        devices = cli.list_video_devices(dev_root=dev_root, sysfs_root=sysfs_root)
        self.assertEqual(devices, [
            (os.path.join(dev_root, "video0"), "CSI Cam"),
            (os.path.join(dev_root, "video1"), "USB Cam"),
            (os.path.join(dev_root, "video10"), "Camera Ten"),
        ])

    def test_list_flag_returns_zero_without_loading_camera(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["--list"])
        self.assertEqual(code, 0)


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
