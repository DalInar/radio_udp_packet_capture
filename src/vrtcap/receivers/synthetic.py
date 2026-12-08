"""Receiver backend that generates synthetic packets directly into the rings.

Exercises the parser, history and query layers at full rate without any
network traffic. To test the socket path instead, run ``receiver = "socket"``
together with the ``vrtcap sim`` UDP sender.
"""

from __future__ import annotations

import time

from ..sim import SyntheticSource, current_packet_number
from .base import Receiver, register


@register
class SyntheticReceiver(Receiver):
    name = "synthetic"

    def setup(self) -> None:
        cfg = self.config.synthetic
        self._sources = [
            SyntheticSource(cfg, a.index, payload_dtype=self.config.payload_dtype)
            for a in self.assignments
        ]
        self._next = current_packet_number(cfg)

    def run(self, stop_event) -> None:
        cfg = self.config.synthetic
        pairs = list(zip(self.assignments, self._sources, strict=True))
        while not stop_event.is_set():
            target = current_packet_number(cfg)
            if target <= self._next:
                time.sleep(0.0005)
                continue
            if target - self._next > cfg.packets_per_second:
                self._next = target - 1  # fell far behind: skip, like a real drop
            while self._next < target:
                for a, src in pairs:
                    ring = a.ring
                    slot = ring.try_acquire()
                    if slot < 0:
                        ring.count_drop()
                        continue
                    n = src.write_into(ring.payload_views[slot], self._next)
                    ring.commit(n, a.index, time.time_ns())
                self._next += 1
