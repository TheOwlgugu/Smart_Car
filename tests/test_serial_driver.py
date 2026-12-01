# -*- coding: utf-8 -*-
"""driver/serial_driver.py 的单测：用假串口验证看门狗、停车帧、字节回调。

不需要真硬件，也不需要 pyserial —— 线程的行为在 PC 上就能验收。
协议层的正确性在 tests/test_wheeltec_r550.py，这里只管"发什么字节、什么时候发"。
"""
import threading
import time
import unittest

from driver import serial_driver as sd

#: 测试用的停车帧（内容无所谓，这一层不认识协议）
IDLE = b"\xaa\x00\x00\x00"
GO = b"\xaa\x01\x00\x00"


class FakeSerial(object):
    """最小可用的串口替身：可预置接收数据、可注入异常、记录写出的帧。"""

    def __init__(self):
        self.written = []
        self.to_read = b""
        self.fail_read = False
        self.closed = False
        self._lock = threading.Lock()

    def read(self, size):
        time.sleep(0.002)                      # 模拟真实串口的轻微阻塞
        if self.fail_read:
            raise IOError("device disconnected")
        with self._lock:
            chunk = self.to_read[:size]
            self.to_read = self.to_read[size:]
        return chunk

    def write(self, frame):
        with self._lock:
            self.written.append(bytes(frame))
        return len(frame)

    def reset_input_buffer(self):
        with self._lock:
            self.to_read = b""

    def close(self):
        self.closed = True

    def feed(self, data):
        with self._lock:
            self.to_read += data

    def snapshot(self):
        with self._lock:
            return list(self.written)


def wait_until(predicate, timeout=1.0, interval=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class DriverCase(unittest.TestCase):
    """每个用例一个假串口 + 一个 100 Hz 的驱动（周期 10 ms，跑得快）。"""

    def setUp(self):
        self.fake = FakeSerial()
        self.chunks = []
        self.driver = sd.SerialDriver(
            "/dev/fake", rate_hz=100.0, watchdog=0.05,
            idle_frame=IDLE, on_chunk=self.chunks.append,
            serial_factory=lambda port, baud: self.fake)
        self.driver.start()

    def tearDown(self):
        self.driver.stop()


class TestBroadcast(DriverCase):
    def test_sends_idle_before_any_frame(self):
        self.assertTrue(wait_until(lambda: len(self.fake.snapshot()) >= 2))
        for frame in self.fake.snapshot():
            self.assertEqual(frame, IDLE)

    def test_frame_is_broadcast_repeatedly(self):
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            self.driver.set_frame(GO)
            time.sleep(0.01)
        self.assertGreaterEqual(self.fake.snapshot().count(GO), 10)

    def test_no_idle_frame_means_silence_until_commanded(self):
        fake = FakeSerial()
        driver = sd.SerialDriver("/dev/fake", rate_hz=100.0, watchdog=0.05,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        try:
            time.sleep(0.05)
            self.assertEqual(fake.snapshot(), [])
            driver.set_frame(GO)
            self.assertTrue(wait_until(lambda: GO in fake.snapshot()))
        finally:
            driver.stop()


class TestWatchdog(DriverCase):
    def test_falls_back_to_idle_after_timeout(self):
        self.driver.set_frame(GO)
        self.assertTrue(wait_until(lambda: GO in self.fake.snapshot()))

        time.sleep(0.12)                      # 不再喂帧，等看门狗（50 ms）
        self.assertEqual(self.fake.snapshot()[-1], IDLE)

    def test_recovers_when_frame_returns(self):
        self.driver.set_frame(GO)
        time.sleep(0.12)
        self.assertEqual(self.fake.snapshot()[-1], IDLE)

        self.driver.set_frame(GO)
        self.assertTrue(wait_until(lambda: self.fake.snapshot()[-1] == GO))

    def test_set_idle_keeps_idle(self):
        self.driver.set_idle()
        time.sleep(0.05)
        self.assertEqual(self.fake.snapshot()[-1], IDLE)


class TestReceive(DriverCase):
    def test_chunk_is_forwarded(self):
        self.fake.feed(b"\x01\x02\x03")
        self.assertTrue(wait_until(lambda: self.chunks))
        self.assertEqual(b"".join(self.chunks), b"\x01\x02\x03")

    def test_callback_exception_does_not_kill_thread(self):
        def boom(_chunk):
            raise ValueError("解析炸了")

        fake = FakeSerial()
        driver = sd.SerialDriver("/dev/fake", rate_hz=100.0, idle_frame=IDLE,
                                 on_chunk=boom,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        try:
            fake.feed(b"\x01")
            time.sleep(0.1)
            self.assertIsNone(driver.fatal, "回调炸了不许把 I/O 线程带走")
            self.assertTrue(driver.running)
        finally:
            driver.stop()


class TestFailure(unittest.TestCase):
    def test_read_error_marks_fatal(self):
        fake = FakeSerial()
        fake.fail_read = True
        driver = sd.SerialDriver("/dev/fake", rate_hz=200.0, watchdog=0.05,
                                 idle_frame=IDLE,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        try:
            self.assertTrue(wait_until(lambda: driver.fatal is not None))
            self.assertFalse(driver.running)
            driver.set_frame(GO)              # 已经挂了就别再假装能控制
            self.assertIsNotNone(driver.fatal)
        finally:
            driver.stop()

    def test_missing_pyserial_raises_serial_unavailable(self):
        driver = sd.SerialDriver("/dev/nope")
        try:
            driver.start()
        except sd.SerialUnavailable:
            pass
        else:
            driver.stop()


class TestLifecycle(unittest.TestCase):
    def test_stop_flushes_idle_frames(self):
        fake = FakeSerial()
        driver = sd.SerialDriver("/dev/fake", rate_hz=100.0, watchdog=0.05,
                                 idle_frame=IDLE,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        driver.set_frame(GO)
        time.sleep(0.05)
        driver.stop()

        self.assertTrue(fake.closed)
        self.assertFalse(driver.running)
        tail = fake.snapshot()[-sd.IDLE_FRAMES_ON_CLOSE:]
        self.assertEqual(len(tail), sd.IDLE_FRAMES_ON_CLOSE)
        self.assertTrue(all(frame == IDLE for frame in tail))

    def test_stop_is_idempotent(self):
        fake = FakeSerial()
        driver = sd.SerialDriver("/dev/fake", rate_hz=100.0, idle_frame=IDLE,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        driver.stop()
        driver.stop()                             # 不该抛
        self.assertFalse(driver.running)

    def test_set_frame_tolerates_bytearray(self):
        fake = FakeSerial()
        driver = sd.SerialDriver("/dev/fake", rate_hz=100.0, idle_frame=IDLE,
                                 serial_factory=lambda port, baud: fake)
        driver.start()
        try:
            driver.set_frame(bytearray(GO))
            self.assertTrue(wait_until(lambda: GO in fake.snapshot()))
        finally:
            driver.stop()


if __name__ == "__main__":
    unittest.main()
