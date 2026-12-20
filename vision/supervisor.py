# -*- coding: utf-8 -*-
"""父进程的视觉子进程看护：启动、非阻塞收结果、发现死亡、退出回收。

这里不 import torch / cv2，也不阻塞等待推理。结果队列里的每条消息仍只有
`(x, y, conf, ts)` 四元组；坏消息丢弃并计数（yolo-vision.md §4）。
"""
import logging
import math
import multiprocessing
import time
from queue import Empty

from vision.contract import Detection
from vision.detector import worker_main

logger = logging.getLogger("nano.vision")


def _as_detection(raw):
    try:
        x, y, conf, ts = raw
    except (TypeError, ValueError):
        return None
    values = (x, y, conf, ts)
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(float(value))):
            return None
    return Detection(float(x), float(y), float(conf), float(ts))


class VisionSupervisor(object):
    """管理一个独立推理子进程；父循环每 tick 调 `poll(now)`。"""

    def __init__(self, config, project_root, log=None,
                 queue_factory=None, process_factory=None, event_factory=None,
                 target=None, clock=None):
        self._config = dict(config or {})
        self._project_root = project_root
        self._log = log or logger
        self._clock = clock or time.monotonic
        try:
            self._queue_size = int(self._config.get("queue_size", 32))
        except (TypeError, ValueError):
            raise ValueError("vision.queue_size 必须是正整数")
        if self._queue_size < 1:
            raise ValueError("vision.queue_size 必须是正整数")

        # 显式 spawn：父进程可能已起串口线程/日志，不能把线程锁和原生状态 fork 给会加载
        # CUDA/torch 的子进程；spawn 也让 Windows 单测与 Nano 行为一致。
        context = multiprocessing.get_context("spawn")
        self._queue_factory = queue_factory or context.Queue
        self._process_factory = process_factory or context.Process
        self._event_factory = event_factory or context.Event
        self._target = target or worker_main

        self._queue = None
        self._process = None
        self._stop_event = None
        self._received = 0
        self._invalid = 0
        self._last_received_at = None
        self._dead_logged = False
        self._started = False
        self._stopped = False

    # ---------------- 生命周期 ----------------

    def start(self):
        if self._started:
            return self
        if self._stopped:
            raise RuntimeError("VisionSupervisor 已停止，不能再次启动")
        result_queue = self._queue_factory(self._queue_size)
        stop_event = self._event_factory()
        process = self._process_factory(
            target=self._target,
            args=(self._config, result_queue, stop_event, self._project_root),
        )
        process.daemon = True
        try:
            process.start()
        except Exception:
            for closer in ("close", "cancel_join_thread"):
                method = getattr(result_queue, closer, None)
                if method is not None:
                    try:
                        method()
                    except Exception:
                        pass
            raise
        self._queue = result_queue
        self._stop_event = stop_event
        self._process = process
        self._started = True
        self._log.info("视觉子进程已启动（pid=%s, queue_size=%d）",
                       getattr(process, "pid", None), self._queue_size)
        return self

    def stop(self, timeout=2.0):
        if self._stopped:
            return
        self._stopped = True
        if not self._started:
            return
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception as exc:
                self._log.warning("设置视觉停止事件失败：%s", exc)
        process = self._process
        try:
            process.join(timeout)
            if process.is_alive():
                self._log.warning("视觉子进程 %.1fs 内未退出，terminate 回收", timeout)
                process.terminate()
                process.join(0.5)
        except Exception as exc:
            self._log.warning("回收视觉子进程失败：%s", exc)
        self._close_queue()

    def _close_queue(self):
        queue_obj = self._queue
        if queue_obj is None:
            return
        for name in ("close", "cancel_join_thread"):
            method = getattr(queue_obj, name, None)
            if method is not None:
                try:
                    method()
                except Exception:
                    pass

    # ---------------- 父循环调用 ----------------

    def poll(self, now):
        """非阻塞读空队列，返回合法的 Detection 列表；坏消息丢弃并计数。"""
        results = []
        queue_obj = self._queue
        if queue_obj is not None and not self._stopped:
            while True:
                try:
                    raw = queue_obj.get_nowait()
                except Empty:
                    break
                self._received += 1
                detection = _as_detection(raw)
                if detection is None:
                    self._invalid += 1
                    self._log.warning("丢弃坏的视觉结果：%r", raw)
                    continue
                self._last_received_at = now
                results.append(detection)
        self._check_exit()
        return results

    def _process_alive(self):
        process = self._process
        if process is None:
            return False
        checker = getattr(process, "is_alive", None)
        if checker is None:
            return getattr(process, "exitcode", None) is None
        try:
            return bool(checker())
        except Exception:
            return False

    def _check_exit(self):
        if not self._started or self._stopped or self._dead_logged:
            return
        if not self._process_alive():
            self._dead_logged = True
            self._log.error("视觉子进程已退出（exitcode=%r）；不再有视觉障碍上报，主循环继续",
                            getattr(self._process, "exitcode", None))

    # ---------------- 诊断 ----------------

    @property
    def alive(self):
        return bool(self._started and not self._stopped and self._process_alive())

    @property
    def stats(self):
        return {"received": self._received, "invalid": self._invalid,
                "alive": self.alive}

    def snapshot(self):
        age_text = "无"
        if self._last_received_at is not None:
            age_text = "%.1fs" % max(0.0, self._clock() - self._last_received_at)
        return ("alive=%s recv=%d invalid=%d last=%s"
                % (self.alive, self._received, self._invalid, age_text))
