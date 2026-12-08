"""Per-channel history of parsed signal data packets, in shared memory.

One store per channel, written by exactly one parser process and read by any
number of readers (the query server, or a client library attached directly).

Layout::

    [header, 512 B]   u64 words: write count, magic, capacity, max samples,
                      channel, port, components, counters (sequence gaps, parse errors, truncations)
    [index]           INDEX_DTYPE[capacity]  - parsed header fields per packet
    [samples]         int16[capacity, max_samples, components]  - native byte order;
                      components = 2 (I, Q) for complex data, 1 for real

Packet number ``seq`` (0, 1, 2, ...) lives in entry ``seq % capacity``. The
writer fills an entry and only then bumps the write count, so entries
``[write_count - capacity, write_count)`` are complete. Readers never block
the writer; instead they re-check the write count after copying and throw away
anything the writer may have overwritten meanwhile (seqlock style).
"""

from __future__ import annotations

from multiprocessing import shared_memory

import numpy as np

MAGIC = 0x3154_5349_4854_5256  # "VRTHIST1"
HEADER_BYTES = 512
H_WRITE_COUNT, H_MAGIC, H_CAPACITY, H_MAX_SAMPLES, H_CHANNEL, H_PORT = 0, 1, 2, 3, 4, 5
H_COMPONENTS = 6  # int16 values per sample: 2 = complex I/Q, 1 = real
H_SEQ_GAPS, H_PARSE_ERRORS, H_TRUNCATED, H_NOT_SIGNAL = 8, 9, 10, 11

#: Packet-count (mod 16) discontinuity immediately before this packet.
FLAG_SEQ_GAP = 0x01
#: Payload had more samples than fit in a history entry and was truncated.
FLAG_TRUNCATED = 0x02

INDEX_DTYPE = np.dtype(
    [
        ("seq", "<u8"),
        ("rx_ns", "<i8"),
        ("tsf", "<u8"),
        ("tsi", "<u4"),
        ("stream_id", "<u4"),
        ("n_samples", "<u4"),
        ("pkt_count", "u1"),
        ("tsi_type", "u1"),
        ("tsf_type", "u1"),
        ("flags", "u1"),
    ]
)


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


class HistoryStore:
    def __init__(self, shm: shared_memory.SharedMemory, owner: bool):
        self._shm = shm
        self._owner = owner
        buf = shm.buf
        self._hdr = np.ndarray((HEADER_BYTES // 8,), dtype=np.uint64, buffer=buf)
        if int(self._hdr[H_MAGIC]) != MAGIC:
            raise ValueError(f"shared memory {shm.name!r} is not a HistoryStore")
        self.capacity = int(self._hdr[H_CAPACITY])
        self.max_samples = int(self._hdr[H_MAX_SAMPLES])
        self.channel = int(self._hdr[H_CHANNEL])
        self.port = int(self._hdr[H_PORT])
        self.components = int(self._hdr[H_COMPONENTS])
        idx_bytes = _round_up(self.capacity * INDEX_DTYPE.itemsize, 64)
        self.index = np.ndarray(
            (self.capacity,), dtype=INDEX_DTYPE, buffer=buf, offset=HEADER_BYTES
        )
        self.samples = np.ndarray(
            (self.capacity, self.max_samples, self.components),
            dtype=np.int16,
            buffer=buf,
            offset=HEADER_BYTES + idx_bytes,
        )
        self._wc = int(self._hdr[H_WRITE_COUNT])

    # ------------------------------------------------------------------ lifecycle
    @staticmethod
    def nbytes(capacity: int, max_samples: int, components: int = 2) -> int:
        return (
            HEADER_BYTES
            + _round_up(capacity * INDEX_DTYPE.itemsize, 64)
            + capacity * max_samples * 2 * components
        )

    @classmethod
    def create(
        cls,
        name: str,
        capacity: int,
        max_samples: int,
        channel: int,
        port: int,
        components: int = 2,
    ) -> HistoryStore:
        if components not in (1, 2):
            raise ValueError("components must be 1 (real) or 2 (complex)")
        shm = shared_memory.SharedMemory(
            name=name, create=True, size=cls.nbytes(capacity, max_samples, components)
        )
        hdr = np.ndarray((HEADER_BYTES // 8,), dtype=np.uint64, buffer=shm.buf)
        hdr[:] = 0
        hdr[H_MAGIC] = MAGIC
        hdr[H_CAPACITY] = capacity
        hdr[H_MAX_SAMPLES] = max_samples
        hdr[H_CHANNEL] = channel
        hdr[H_PORT] = port
        hdr[H_COMPONENTS] = components
        del hdr
        return cls(shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> HistoryStore:
        return cls(shared_memory.SharedMemory(name=name, track=False), owner=False)

    @property
    def name(self) -> str:
        return self._shm.name

    def close(self, unlink: bool | None = None) -> None:
        del self._hdr, self.index, self.samples
        self._shm.close()
        if self._owner if unlink is None else unlink:
            self._shm.unlink()

    # ------------------------------------------------------------------ counters
    @property
    def write_count(self) -> int:
        return int(self._hdr[H_WRITE_COUNT])

    def counter(self, which: int) -> int:
        return int(self._hdr[which])

    def bump(self, which: int, n: int = 1) -> None:
        """Increment a writer-owned counter (H_SEQ_GAPS, H_PARSE_ERRORS, ...)."""
        self._hdr[which] += n

    # ------------------------------------------------------------------ writer
    def append(
        self,
        buf,
        payload_offset: int,
        n_samples: int,
        src_dtype: str,
        *,
        rx_ns: int,
        tsi: int,
        tsf: int,
        tsi_type: int,
        tsf_type: int,
        stream_id: int,
        pkt_count: int,
        flags: int = 0,
        swap_iq: bool = False,
    ) -> int:
        """Store one packet. ``buf[payload_offset:]`` holds ``n_samples`` samples
        of ``self.components`` int16 values each, in ``src_dtype`` byte order
        ('>i2' or '<i2'). Complex samples are I then Q (Q then I if ``swap_iq``).
        Stored native-endian (complex as I, Q). Returns its seq."""
        if n_samples > self.max_samples:
            n_samples = self.max_samples
            flags |= FLAG_TRUNCATED
            self._hdr[H_TRUNCATED] += 1
        wc = self._wc
        slot = wc % self.capacity
        if n_samples:
            c = self.components
            src = np.frombuffer(buf, dtype=src_dtype, count=c * n_samples, offset=payload_offset)
            src = src.reshape(n_samples, c)
            self.samples[slot, :n_samples] = src[:, ::-1] if swap_iq and c == 2 else src
        self.index[slot] = (
            wc,
            rx_ns,
            tsf,
            tsi,
            stream_id,
            n_samples,
            pkt_count,
            tsi_type,
            tsf_type,
            flags,
        )
        self._wc = wc + 1
        self._hdr[H_WRITE_COUNT] = wc + 1  # publish
        return wc

    # ------------------------------------------------------------------ readers
    def oldest_valid_seq(self) -> int:
        """Entries with seq below this may already be overwritten (or be mid-write)."""
        return self.write_count - self.capacity + 1

    def snapshot_index(self, margin: int | None = None) -> np.ndarray:
        """Copy of the index entries currently in history, oldest first.

        ``margin`` entries at the old end are skipped so that a reader is not
        racing the writer for the slot it is about to overwrite.
        """
        cap = self.capacity
        if margin is None:
            margin = max(1, cap // 64)
        wc = self.write_count
        lo = max(0, wc - cap + margin)
        count = wc - lo
        if count <= 0:
            return np.empty(0, dtype=INDEX_DTYPE)
        s0 = lo % cap
        if s0 + count <= cap:
            rows = self.index[s0 : s0 + count].copy()
        else:
            rows = np.concatenate((self.index[s0:], self.index[: count - (cap - s0)]))
        expected = np.arange(lo, wc, dtype=np.uint64)
        ok = (rows["seq"] == expected) & (expected.astype(np.int64) >= self.oldest_valid_seq())
        return rows[ok]
