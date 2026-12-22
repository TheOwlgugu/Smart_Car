"""Dedicated receive-only UART. No chassis framing, writes or callbacks on asyncio."""
import os
import threading
import time

from driver.nmea import Observations


def check_port(port, chassis):
    if not port or os.path.realpath(port) == os.path.realpath(chassis):
        raise ValueError('GPS requires a dedicated port')


class GpsReader:
    def __init__(self, port='/dev/ttyTHS1', baudrate=9600, factory=None,
                 on_line=None, retry=2):
        self.port, self.baudrate = port, baudrate
        self.factory, self.on_line, self.retry = factory, on_line, retry
        self.obs = Observations()
        self.error = None
        self.connected = False
        self.lines = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def latest(self):
        return self.obs.latest

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(2)

    def _run(self):
        while not self._stop.is_set():
            try:
                factory = self.factory
                if factory is None:
                    from serial import Serial
                    factory = Serial
                with factory(self.port, self.baudrate, timeout=0.25) as uart:
                    self.obs = Observations()
                    self.connected, self.error = True, None
                    pending = b''
                    while not self._stop.is_set():
                        part = uart.readline(256)
                        pending += part
                        if pending.endswith(b'\n'):
                            ts = time.monotonic()
                            self.lines += 1
                            self.obs.feed(pending, ts)
                            if self.on_line:
                                self.on_line(pending, ts)
                            pending = b''
                        elif len(pending) > 256:
                            pending = b''
            except Exception as exc:
                self.error = str(exc)
            finally:
                self.connected = False
            self._stop.wait(self.retry)
