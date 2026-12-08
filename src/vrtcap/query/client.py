"""Client library for applications that want recent capture data.

    from vrtcap.query import VrtCapClient

    with VrtCapClient() as client, client.get_last(2.0) as cap:
        x = cap.values(0)        # first returned channel: complex64, or float32 if real
        print(cap.meta.gaps)     # zero-filled ranges, per channel

``cap.samples`` is an int16 array that maps the server's result directly (no
copy): shape (channels, samples, 2) of I/Q pairs for complex data, or
(channels, samples) for real data (``cap.is_complex`` says which). It is valid
until ``cap.close()``; use ``cap.samples.copy()`` or ``cap.values()`` to keep
data beyond that.
"""

from __future__ import annotations

import json
import socket
from multiprocessing import shared_memory

import numpy as np

from .engine import AlignedMeta

DEFAULT_SOCKET = "/tmp/vrtcap.sock"


class QueryError(RuntimeError):
    pass


class AlignedCapture:
    def __init__(self, shm: shared_memory.SharedMemory, shape: tuple[int, ...], meta: AlignedMeta):
        self._shm = shm
        self.meta = meta
        samples = np.ndarray(shape, dtype=np.int16, buffer=shm.buf)
        # Real data travels as (channels, samples, 1); drop that axis (no copy).
        self.samples = samples if meta.is_complex else samples.reshape(shape[:-1])

    @property
    def channels(self) -> list[int]:
        return self.meta.channels

    @property
    def is_complex(self) -> bool:
        return self.meta.is_complex

    def iq(self, i: int | None = None) -> np.ndarray:
        """complex64 copy of position ``i`` in ``channels`` (all channels if None).

        Only for complex captures; use :meth:`values` for code that handles both.
        """
        if not self.is_complex:
            raise TypeError("this capture holds real samples; use values() instead of iq()")
        s = self.samples if i is None else self.samples[i]
        out = np.empty(s.shape[:-1], dtype=np.complex64)
        out.real = s[..., 0]
        out.imag = s[..., 1]
        return out

    def values(self, i: int | None = None) -> np.ndarray:
        """Copy of position ``i`` in ``channels`` (all channels if None):
        complex64 for complex captures, float32 for real ones."""
        if self.is_complex:
            return self.iq(i)
        s = self.samples if i is None else self.samples[i]
        return s.astype(np.float32)

    def start_time(self) -> float:
        """Approximate start time in seconds (float; exact value is in meta)."""
        return self.meta.start_s + self.meta.start_frac_ps * 1e-12

    def close(self) -> None:
        if self._shm is not None:
            del self.samples
            self._shm.close()
            self._shm = None

    def __enter__(self) -> AlignedCapture:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class VrtCapClient:
    def __init__(self, socket_path: str = DEFAULT_SOCKET, timeout: float = 30.0):
        self.socket_path = socket_path
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._rfile = None

    def _connect(self) -> None:
        if self._sock is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect(self.socket_path)
            self._sock = s
            self._rfile = s.makefile("rb")

    def _send(self, obj: dict) -> None:
        self._connect()
        self._sock.sendall(json.dumps(obj).encode() + b"\n")

    def _recv(self) -> dict:
        line = self._rfile.readline()
        if not line:
            self.close()
            raise QueryError("server closed the connection")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise QueryError(resp.get("error", "unknown error"))
        return resp

    def status(self) -> dict:
        self._send({"cmd": "status"})
        return self._recv()["status"]

    def get_last(self, seconds: float, channels: list[int] | None = None) -> AlignedCapture:
        """The most recent ``seconds`` of data, time-aligned across channels."""
        req: dict = {"cmd": "get_aligned", "seconds": seconds}
        if channels is not None:
            req["channels"] = list(channels)
        self._send(req)
        resp = self._recv()
        try:
            shm = shared_memory.SharedMemory(name=resp["shm"], track=False)
        finally:
            self._send({"cmd": "ack"})
        return AlignedCapture(shm, tuple(resp["shape"]), AlignedMeta.from_dict(resp["meta"]))

    def close(self) -> None:
        if self._sock is not None:
            self._rfile.close()
            self._sock.close()
            self._sock = self._rfile = None

    def __enter__(self) -> VrtCapClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
