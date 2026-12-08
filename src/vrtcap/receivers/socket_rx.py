"""Receiver backend using plain Python UDP sockets.

Each socket is non-blocking and registered with an epoll-based selector; when
a socket becomes readable we drain it (up to ``DRAIN_BATCH`` datagrams) with
``recv_into`` straight into the shared-memory ring slots, so there is no extra
copy in Python. One port per process (``ports_per_receiver = 1``) is the
recommended setting at ~10k packets/s per port.
"""

from __future__ import annotations

import logging
import selectors
import socket
import time

from .base import Receiver, register

log = logging.getLogger(__name__)

DRAIN_BATCH = 256


@register
class SocketReceiver(Receiver):
    name = "socket"

    def setup(self) -> None:
        self._sel = selectors.DefaultSelector()
        self._socks: list[socket.socket] = []
        want = self.config.socket_rcvbuf_bytes
        for a in self.assignments:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, want)
            got = s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            # Linux reports double the usable size; less than requested means
            # net.core.rmem_max capped it.
            if got < want:
                log.warning(
                    "port %d: SO_RCVBUF is %d bytes, wanted %d; raise net.core.rmem_max",
                    a.port,
                    got,
                    want,
                )
            s.bind((self.config.bind_address, a.port))
            s.setblocking(False)
            self._sel.register(s, selectors.EVENT_READ, a)
            self._socks.append(s)
        self._scratch = memoryview(bytearray(self.config.max_packet_bytes))

    def run(self, stop_event) -> None:
        select = self._sel.select
        while not stop_event.is_set():
            for key, _ in select(timeout=0.1):
                self._drain(key.fileobj, key.data)

    def _drain(self, sock: socket.socket, a) -> None:
        ring = a.ring
        recv_into = sock.recv_into
        views = ring.payload_views
        now = time.time_ns
        idx = a.index
        for _ in range(DRAIN_BATCH):
            slot = ring.try_acquire()
            if slot < 0:
                # Ring full: the parser is behind. Discard rather than block,
                # so the kernel buffer keeps draining; count it.
                try:
                    recv_into(self._scratch)
                except BlockingIOError:
                    return
                ring.count_drop()
                continue
            try:
                n = recv_into(views[slot])
            except BlockingIOError:
                return
            ring.commit(n, idx, now())

    def close(self) -> None:
        for s in self._socks:
            self._sel.unregister(s)
            s.close()
        self._sel.close()
        self._scratch.release()
