# -*- coding: utf-8 -*-
"""申领状态机：车端的版本协商。

对应 Unity 的 VersionArbiter（服务器侧）的车端那一半。只判断"什么时候该发
req、该用哪个 n、收到 ack/no 之后怎么走"，不发消息也不认识 websockets ——
需要发的号由调用方拿去组装成帧（见 driver/protocol.encode_req）。

设计要点（见 Nanodocs/Nano/nano-architecture.md §5）：

1. 时钟由外部传入（`now`，秒），不使用 time.time()，所以测试里时间完全可控；
2. `no.n = 服务器本批已分配的最大号`，所以下一个有效号恒为 `srv_n + 1`；
3. **大版本会回退**，`ack.x` / `no.x` / `meta` 一律无条件采信，绝不按"只增不减"过滤；
4. 一辆车同一批只持一个号 —— `pending` 期间不会再发 req。
"""

#: 连续被拒时的退避表（秒），attempt 越界取最后一项
DEFAULT_BACKOFF = (0.2, 0.4, 0.8, 1.6, 3.0)

#: 退避上下抖动比例，避免多车同步撞号
DEFAULT_JITTER = 0.2

#: 发出 req 之后等多久还没回应就认为丢了，允许重发。
#: 必须明显小于服务器的 claimTimeout（默认 5 秒），否则会出现
#: "服务器还没超时、车端已经重发"的假 no。
DEFAULT_PENDING_TIMEOUT = 4.0


class ClaimMachine(object):
    """车端版本协商状态机。所有方法都不抛异常、不阻塞。"""

    def __init__(self, version=1, pending_timeout=DEFAULT_PENDING_TIMEOUT,
                 backoff=DEFAULT_BACKOFF, jitter=DEFAULT_JITTER, rng=None):
        self._x = version if version >= 1 else 1
        self._srv_n = 0
        self._pending = False
        self._pending_n = 0
        self._pending_deadline = 0.0
        self._attempt = 0
        self._retry_at = 0.0

        self._pending_timeout = pending_timeout
        self._backoff = tuple(backoff) if backoff else DEFAULT_BACKOFF
        self._jitter = jitter
        self._rng = rng

    # ---------------- 只读视图 ----------------

    @property
    def x(self):
        """本地大版本。"""
        return self._x

    @property
    def srv_n(self):
        """服务器本批已分配的最大号；0 表示本批还没分配。"""
        return self._srv_n

    @property
    def pending(self):
        return self._pending

    @property
    def pending_n(self):
        return self._pending_n

    @property
    def attempt(self):
        return self._attempt

    @property
    def retry_at(self):
        return self._retry_at

    def next_n(self):
        """本批下一个应当申领的号。"""
        return self._srv_n + 1

    def snapshot(self):
        """给日志用的一行摘要。"""
        return ("x=%d srv_n=%d next=%d pending=%s attempt=%d"
                % (self._x, self._srv_n, self.next_n(), self._pending, self._attempt))

    # ---------------- 生命周期 ----------------

    def reset_for_round(self, now):
        """收到 Start：新的一批从头开始。大版本保留（它跨轮次有效）。"""
        self._srv_n = 0
        self._pending = False
        self._pending_n = 0
        self._pending_deadline = 0.0
        self._attempt = 0
        self._retry_at = now

    def on_end(self, now):
        """收到 End：放弃手上的申领。服务器那边的 DataCenter 已经停工，push 也没人收。"""
        self._pending = False
        self._attempt = 0
        self._retry_at = now

    # ---------------- 驱动 ----------------

    def tick(self, now, want_claim):
        """主循环每帧调用。

        want_claim 为真且当前允许申领时返回应该发出的 `n`，否则返回 None。
        调用方拿到 n 之后自己发 `req(x=<机器自己>.x, n=n)`。
        """
        # 1) 发出去的 req 一直没回应 → 认为丢了，允许重发
        if self._pending and now >= self._pending_deadline:
            self._pending = False

        if not want_claim:
            return None
        if self._pending:
            return None
        if now < self._retry_at:
            return None

        n = self.next_n()
        self._pending = True
        self._pending_n = n
        self._pending_deadline = now + self._pending_timeout
        return n

    # ---------------- 服务器回应 ----------------

    def on_ack(self, x, n, now):
        """收到 ack：服务器给了号，调用方应当**立刻** push 全量障碍。

        返回 True 表示确实要 push。理论上 ack.x 一定等于本地 x，
        但万一对不上也照常采信 —— 能收到 ack 说明服务器已经接受了这个申领，
        丢掉它只会让这个号白占满 5 秒。
        """
        self._x = x if x >= 1 else 1
        self._srv_n = n if n >= 0 else 0
        self._pending = False
        self._pending_n = 0
        self._pending_deadline = 0.0
        self._attempt = 0
        return True

    def on_no(self, x, n, now):
        """收到 no：没抢到号。

        `x` 是服务器当前大版本（可能比本地**小**，见 §5.6 的版本回退），
        `n` 是本批已分配的最大号。两者都无条件采信，然后退避重试。
        """
        self._x = x if x >= 1 else 1
        self._srv_n = n if n >= 0 else 0
        self._pending = False
        self._pending_n = 0
        self._pending_deadline = 0.0
        self._attempt += 1
        self._retry_at = now + self._backoff_delay()

    def on_meta(self, version_major, now):
        """收到 meta 广播：服务器的大版本就是权威值。

        返回 True 表示版本变了（调用方可以据此打日志 / 决定要不要重写文件）。
        新版本意味着批次已收口，`srv_n` 归 0、退避清零。
        """
        if version_major < 1:
            version_major = 1

        changed = version_major != self._x

        self._x = version_major
        self._srv_n = 0
        self._pending = False
        self._pending_n = 0
        self._pending_deadline = 0.0
        self._attempt = 0
        self._retry_at = now
        return changed

    # ---------------- 内部 ----------------

    def _backoff_delay(self):
        index = self._attempt - 1
        if index < 0:
            index = 0
        if index >= len(self._backoff):
            index = len(self._backoff) - 1

        delay = self._backoff[index]

        if self._jitter > 0 and self._rng is not None:
            delay = delay * (1.0 + self._rng.uniform(-self._jitter, self._jitter))

        if delay < 0.05:
            delay = 0.05
        return delay
