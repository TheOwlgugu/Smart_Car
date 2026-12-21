# -*- coding: utf-8 -*-
"""WebSocket 客户端：连接、心跳、断线重连、收帧泵。

只做 I/O，不认识协议内容。回调的约定是 **返回要发的帧列表**，由本模块负责发出去：

    on_connect()            -> [frame, ...]   连上后立刻发（hello）
    on_frame(text)          -> [frame, ...]   收到一帧，可能带来要回的帧
    on_disconnect()         -> [frame, ...]   断开后（通常为空）

兼容性（Nano 是 Python 3.6 + 未知版本的 websockets）：
    只用 `connect / send / recv / close / ConnectionClosed` 这组稳定 API。
    不用 `.open`（websockets 14 已移除），也不用 `.state`（老版本没有）。
    连接状态由本模块自己维护。

连接阶段有意捕获多种异常：旧代码只捕三类异常，`InvalidHandshake` /
`TimeoutError` 会直接打死重连循环（nano-handoff §2 问题 2）。
"""
import asyncio
import logging
import random

import websockets

logger = logging.getLogger("nano.net")

#: 这些异常在"连不上"的时候都可能出现，全部归到重连
_RECONNECT_HINTS = "连接失败"


class NetworkClient(object):
    """单个客户端可以跨多次连接，connects 记录成功建立的连接总数。

    run 持有连接上下文。外部通过 send 主动发送，连接内的回调返回待发送帧。
    回调均在事件循环线程中执行，不能在其中等待硬件或执行耗时推理。
    """
    def __init__(self, uri, on_connect=None, on_frame=None, on_disconnect=None,
                 ping_interval=20, ping_timeout=20,
                 min_backoff=1.0, max_backoff=5.0, log=None, rng=None):
        self.uri = uri
        self._on_connect = on_connect
        self._on_frame = on_frame
        self._on_disconnect = on_disconnect

        self._ping_interval = ping_interval
        self._ping_timeout = ping_timeout
        self._min_backoff = min_backoff
        self._max_backoff = max_backoff

        self._ws = None
        self._running = True
        self._backoff = min_backoff
        self._rng = rng or random.Random()
        self.log = log or logger

        self.sent = 0
        self.received = 0
        self.connects = 0

    # ---------------- 只读 ----------------

    @property
    def connected(self):
        return self._ws is not None

    # ---------------- 生命周期 ----------------

    def stop(self):
        """禁止下一轮重连。正在等待的收发由 runtime.controller 取消。"""
        self._running = False

    async def run(self):
        """一直跑：连上 → 泵帧 → 断了就退避重连，直到 stop()。"""
        while self._running:
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as exc:            # noqa: BLE001 —— 有意兜住一切
                self.log.warning("%s: %s（%s）", _RECONNECT_HINTS, exc,
                                 type(exc).__name__)

            if not self._running:
                break

            delay = self._next_backoff()
            self.log.info("%.1f 秒后重连 %s", delay, self.uri)
            await asyncio.sleep(delay)

    async def _session(self):
        """一次完整的连接周期。"""
        async with websockets.connect(
                self.uri,
                ping_interval=self._ping_interval,
                ping_timeout=self._ping_timeout) as ws:

            self._ws = ws
            self._backoff = self._min_backoff
            self.connects += 1
            self.log.info("已连接 %s（第 %d 次）", self.uri, self.connects)

            try:
                for frame in (self._on_connect() if self._on_connect else []):
                    await self._send_now(frame)

                async for message in ws:
                    self.received += 1
                    frames = self._on_frame(message) if self._on_frame else []
                    for frame in frames:
                        await self._send_now(frame)
            except asyncio.CancelledError:
                if self._running:
                    raise
                # 主动 stop 后正常离开连接上下文。直接把取消异常交给
                # websockets 会让对端把本机主动关闭记录为内部错误 1011。
                return
            finally:
                self._ws = None
                self.log.warning("连接断开")
                if self._on_disconnect:
                    self._on_disconnect()

    # ---------------- 发送 ----------------

    async def send(self, frame):
        """给外部（tick 循环）用。没连上就静默丢弃并返回 False。"""
        if self._ws is None:
            return False
        try:
            await self._send_now(frame)
            return True
        except asyncio.CancelledError:
            # Python 3.6 的取消异常属于 Exception，必须让它穿过重试边界。
            raise
        except Exception as exc:                # noqa: BLE001
            self.log.warning("发送失败: %s", exc)
            return False

    async def _send_now(self, frame):
        await self._ws.send(frame)
        self.sent += 1
        self.log.debug("→ %s", frame[:160])

    # ---------------- 内部 ----------------

    def _next_backoff(self):
        delay = self._backoff
        self._backoff = min(self._max_backoff, self._backoff * 2.0)
        return delay * (1.0 + self._rng.uniform(-0.15, 0.15))
