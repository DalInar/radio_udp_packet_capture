"""Single-producer / single-consumer ring of raw packets in shared memory.

This ring is the *only* contract between a receiver backend (sockets today,
io_uring / AF_XDP / a C helper later) and the parser. A receiver just has to
put each datagram into a slot and publish it; everything downstream reads
from the ring.

Layout::

    [control block, 256 B]
        u64[0]   write index   (producer-owned, own cache line)
        u64[8]   read index    (consumer-owned, own cache line)
        u64[16]  drop count    (producer-owned: packets discarded because the ring was full)
        u64[24]  magic, u64[25] n_slots, u64[26] slot stride, u64[27] slot payload capacity
    [slot 0][slot 1]...        each slot = 16 B header + payload, padded to 64 B
        slot header: u32 length, u32 port index, i64 host receive time (ns since epoch)

Indices increase forever; slot = index % n_slots. The producer writes the slot
and then stores ``write index + 1``; the consumer processes slots and then stores
``read index + n``. A single aligned 8-byte store is atomic on x86-64 and
AArch64, and x86-64 preserves store order, so no locks are needed. (On weakly
ordered CPUs, a native backend should use release/acquire atomics here.)
"""

from __future__ import annotations

import struct
from multiprocessing import shared_memory

import numpy as np

MAGIC = 0x3147_4E49_5254_5256  # "VRTRING1" little-endian
CTRL_BYTES = 256
_W, _R, _DROPS = 0, 8, 16
_MAGIC, _NSLOTS, _STRIDE, _PAYLOAD = 24, 25, 26, 27

SLOT_HEADER = struct.Struct("<IIq")
SLOT_HEADER_SIZE = SLOT_HEADER.size  # 16


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


class RawRing:
    def __init__(self, shm: shared_memory.SharedMemory, owner: bool):
        self._shm = shm
        self._owner = owner
        self._buf = shm.buf
        self._ctrl = np.ndarray((CTRL_BYTES // 8,), dtype=np.uint64, buffer=self._buf)
        if int(self._ctrl[_MAGIC]) != MAGIC:
            raise ValueError(f"shared memory {shm.name!r} is not a RawRing")
        self.n_slots = int(self._ctrl[_NSLOTS])
        self.stride = int(self._ctrl[_STRIDE])
        self.slot_payload = int(self._ctrl[_PAYLOAD])
        self._slot_offsets = [CTRL_BYTES + i * self.stride for i in range(self.n_slots)]
        #: Writable memoryview of each slot's payload area (receivers recv_into these).
        self.payload_views = [
            self._buf[o + SLOT_HEADER_SIZE : o + SLOT_HEADER_SIZE + self.slot_payload]
            for o in self._slot_offsets
        ]
        self._w = int(self._ctrl[_W])
        self._r = int(self._ctrl[_R])
        self._r_cache = self._r

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, name: str, n_slots: int, slot_payload: int) -> RawRing:
        stride = _round_up(SLOT_HEADER_SIZE + slot_payload, 64)
        shm = shared_memory.SharedMemory(name=name, create=True, size=CTRL_BYTES + n_slots * stride)
        ctrl = np.ndarray((CTRL_BYTES // 8,), dtype=np.uint64, buffer=shm.buf)
        ctrl[:] = 0
        ctrl[_MAGIC] = MAGIC
        ctrl[_NSLOTS] = n_slots
        ctrl[_STRIDE] = stride
        ctrl[_PAYLOAD] = slot_payload
        del ctrl
        return cls(shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> RawRing:
        return cls(shared_memory.SharedMemory(name=name, track=False), owner=False)

    @property
    def name(self) -> str:
        return self._shm.name

    def close(self, unlink: bool | None = None) -> None:
        for v in self.payload_views:
            v.release()
        self.payload_views = []
        del self._ctrl
        self._buf = None
        self._shm.close()
        if self._owner if unlink is None else unlink:
            self._shm.unlink()

    # ------------------------------------------------------------------ producer side
    def try_acquire(self) -> int:
        """Slot index for the next packet, or -1 if the ring is full."""
        w = self._w
        if w - self._r_cache >= self.n_slots:
            self._r_cache = int(self._ctrl[_R])
            if w - self._r_cache >= self.n_slots:
                return -1
        return w % self.n_slots

    def commit(self, length: int, port_index: int, rx_ns: int) -> None:
        """Publish the slot returned by the last :meth:`try_acquire`."""
        w = self._w
        SLOT_HEADER.pack_into(
            self._buf, self._slot_offsets[w % self.n_slots], length, port_index, rx_ns
        )
        self._w = w + 1
        self._ctrl[_W] = w + 1

    def count_drop(self, n: int = 1) -> None:
        self._ctrl[_DROPS] += n

    # ------------------------------------------------------------------ consumer side
    def pending(self, max_n: int | None = None) -> int:
        n = int(self._ctrl[_W]) - self._r
        return n if max_n is None or n < max_n else max_n

    def entry(self, k: int) -> tuple[int, int, int, memoryview]:
        """(length, port_index, rx_ns, payload view) of the k-th pending packet."""
        slot = (self._r + k) % self.n_slots
        length, port, rx_ns = SLOT_HEADER.unpack_from(self._buf, self._slot_offsets[slot])
        return length, port, rx_ns, self.payload_views[slot]

    def release(self, n: int) -> None:
        self._r += n
        self._ctrl[_R] = self._r

    # ------------------------------------------------------------------ stats
    @property
    def write_index(self) -> int:
        return int(self._ctrl[_W])

    @property
    def read_index(self) -> int:
        return int(self._ctrl[_R])

    @property
    def drops(self) -> int:
        return int(self._ctrl[_DROPS])
