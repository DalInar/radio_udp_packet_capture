"""Time-aligned extraction of samples across channels.

Packets from different ports don't share boundaries, and any port may drop
packets, so "the last 2 seconds" is answered on a common sample grid:

1. Snapshot each channel's packet index and convert every packet's VITA
   timestamp to picoseconds relative to a reference second.
2. The window ends at the latest instant *all* requested channels have data
   for, and spans ``round(seconds * fs)`` samples.
3. Each packet is copied into the output at
   ``round((packet_time - window_start) * fs)``. Spans with no valid packet are
   zero-filled and reported as gaps, so channel ``i`` sample ``k`` in the result
   is the same instant for every channel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..history import FLAG_SEQ_GAP, HistoryStore
from ..vita49 import TSF_FREE_RUNNING, TSF_NONE, TSF_REAL_TIME, TSF_SAMPLE_COUNT, TSI_NONE

PS = 10**12

#: Which clock the timestamps of a capture are on.
TIME_SCHEMES = {
    TSF_REAL_TIME: "vita_real_time",
    TSF_SAMPLE_COUNT: "vita_sample_count",
    TSF_FREE_RUNNING: "vita_free_running",
    TSF_NONE: "host_rx",
}


class NoDataError(RuntimeError):
    pass


def _scheme(rows: np.ndarray) -> int:
    """TSF type used for timing (TSF_NONE = fall back to host receive time)."""
    tsf_type = int(rows["tsf_type"][-1])
    if tsf_type in (TSF_REAL_TIME, TSF_SAMPLE_COUNT) and int(rows["tsi_type"][-1]) == TSI_NONE:
        return TSF_NONE
    return tsf_type


def reference_second(rows: np.ndarray, scheme: int, fs: float | None) -> int:
    """An integer second near the newest packet, used to keep picosecond math in int64."""
    last = rows[-1]
    if scheme == TSF_NONE:
        return int(last["rx_ns"]) // 10**9
    if scheme == TSF_FREE_RUNNING:
        if fs is None:
            raise ValueError("free-running timestamps need a sample rate")
        return int(int(last["tsf"]) // fs)
    return int(last["tsi"])


def packet_start_ps(rows: np.ndarray, scheme: int, ref_s: int, fs: float | None) -> np.ndarray:
    """Start time of each packet in picoseconds after ``ref_s``."""
    if scheme == TSF_NONE:
        return rows["rx_ns"].astype(np.int64) * 1000 - ref_s * PS
    if scheme == TSF_FREE_RUNNING:
        return np.rint(rows["tsf"].astype(np.float64) * (PS / fs)).astype(np.int64) - ref_s * PS
    sec = rows["tsi"].astype(np.int64) - ref_s
    if scheme == TSF_REAL_TIME:
        return sec * PS + rows["tsf"].astype(np.int64)
    if fs is None:
        raise ValueError("sample-count timestamps need sample_rate_hz in the config")
    return sec * PS + np.rint(rows["tsf"].astype(np.float64) * (PS / fs)).astype(np.int64)


def estimate_sample_rate(rows: np.ndarray, t_ps: np.ndarray, n_last: int = 256) -> float | None:
    """Samples per second implied by consecutive packet timestamps."""
    rows, t_ps = rows[-n_last:], t_ps[-n_last:]
    if len(rows) < 2:
        return None
    # Use the longest trailing run with no packet-count gap.
    gaps = np.nonzero(rows["flags"][1:] & FLAG_SEQ_GAP)[0]
    a = int(gaps[-1]) + 1 if len(gaps) else 0
    if len(rows) - a < 2:
        return None
    dt = int(t_ps[-1] - t_ps[a])
    if dt <= 0:
        return None
    return float(rows["n_samples"][a:-1].sum()) * PS / dt


@dataclass
class AlignedMeta:
    channels: list[int]
    sample_rate_hz: float
    n_samples: int
    time_scheme: str
    start_s: int  # integer seconds of the first sample (on the time_scheme clock)
    start_frac_ps: int  # plus this many picoseconds
    #: Per channel, [start, stop) sample ranges with no data (zero-filled).
    gaps: list[list[tuple[int, int]]]
    #: True for complex (I/Q) samples, False for real samples.
    is_complex: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> AlignedMeta:
        d = dict(d)
        d["gaps"] = [[tuple(g) for g in ch] for ch in d["gaps"]]
        return cls(**d)


@dataclass
class _ChannelPlan:
    channel: int
    store: HistoryStore
    rows: np.ndarray
    t_ps: np.ndarray


@dataclass
class AlignedPlan:
    channels: list[_ChannelPlan]
    fs: float
    scheme: int
    ref_s: int
    start_ps: int
    n_samples: int
    components: int = 2  # int16 values per sample: 2 complex, 1 real

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.channels), self.n_samples, self.components)


class QueryEngine:
    def __init__(self, stores: dict[int, HistoryStore], sample_rate_hz: float | None = None):
        self.stores = stores
        self.sample_rate_hz = sample_rate_hz
        # The sample format is global: every channel is real or every channel is
        # complex. Each store records its own format; they must agree.
        comps = {s.components for s in stores.values()}
        if len(comps) > 1:
            raise ValueError(f"history stores disagree on sample format: {comps}")
        self.components = comps.pop() if comps else 2

    @property
    def is_complex(self) -> bool:
        return self.components == 2

    def plan_aligned(self, seconds: float, channels: list[int] | None = None) -> AlignedPlan:
        """Work out the window and which packets fall in it (cheap: index only)."""
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        channels = sorted(self.stores) if channels is None else list(channels)
        for ch in channels:
            if ch not in self.stores:
                raise ValueError(f"unknown channel {ch}")
        snaps = {ch: self.stores[ch].snapshot_index() for ch in channels}
        empty = [ch for ch, r in snaps.items() if len(r) == 0]
        if empty:
            raise NoDataError(f"no packets received yet on channel(s) {empty}")

        schemes = {_scheme(r) for r in snaps.values()}
        if len(schemes) != 1:
            raise ValueError(f"channels use different timestamp types: {schemes}")
        scheme = schemes.pop()

        fs = self.sample_rate_hz
        first = snaps[channels[0]]
        ref_s = reference_second(first, scheme, fs)
        if fs is None:
            ests = [
                estimate_sample_rate(r, packet_start_ps(r, scheme, ref_s, None))
                for r in snaps.values()
            ]
            ests = [e for e in ests if e]
            if not ests:
                raise NoDataError("not enough packets to estimate the sample rate")
            fs = float(np.median(ests))

        plans: list[_ChannelPlan] = []
        end_ps = None
        for ch in channels:
            rows = snaps[ch]
            t = packet_start_ps(rows, scheme, ref_s, fs)
            order = np.argsort(t, kind="stable")
            rows, t = rows[order], t[order]
            ends = t + np.rint(rows["n_samples"] * (PS / fs)).astype(np.int64)
            ch_end = int(ends.max())
            end_ps = ch_end if end_ps is None else min(end_ps, ch_end)
            plans.append(_ChannelPlan(ch, self.stores[ch], rows, t))

        n = int(round(seconds * fs))
        start_ps = end_ps - int(round(n * PS / fs))
        for p in plans:
            ends = p.t_ps + np.rint(p.rows["n_samples"] * (PS / fs)).astype(np.int64)
            keep = (ends > start_ps) & (p.t_ps < end_ps)
            p.rows, p.t_ps = p.rows[keep], p.t_ps[keep]
        return AlignedPlan(plans, fs, scheme, ref_s, start_ps, n, self.components)

    def fill_aligned(self, plan: AlignedPlan, out: np.ndarray) -> AlignedMeta:
        """Copy samples for ``plan`` into ``out`` (shape ``plan.shape``, int16;
        the last axis is (I, Q) for complex data, length 1 for real).

        Copies are done oldest-first across *all* channels, so the copy front
        stays ahead of the writers overwriting the oldest history. Any packet
        overwritten anyway before it was copied is zero-filled and reported.
        """
        if out.shape != plan.shape or out.dtype != np.int16:
            raise ValueError(f"out must be int16 with shape {plan.shape}")
        n_out = plan.n_samples
        scale = plan.fs / PS

        # (start offset, channel pos, first seq, n packets, samples per packet, s0, s1)
        jobs: list[tuple[int, int, int, int, int, int, int]] = []
        for ci, p in enumerate(plan.channels):
            cap = p.store.capacity
            offs = np.rint((p.t_ps - plan.start_ps) * scale).astype(np.int64)
            seqs = p.rows["seq"].astype(np.int64)
            counts = p.rows["n_samples"].astype(np.int64)
            for i, j in _runs(offs, seqs, counts, cap, n_out):
                if j - i > 1:  # interior run: whole packets, one block copy
                    jobs.append(
                        (int(offs[i]), ci, int(seqs[i]), j - i, int(counts[i]), 0, int(counts[i]))
                    )
                    continue
                off, n = int(offs[i]), int(counts[i])
                s0 = -off if off < 0 else 0
                s1 = n if off + n <= n_out else n_out - off
                if s1 > s0:
                    jobs.append((off, ci, int(seqs[i]), 1, n, s0, s1))
        jobs.sort()

        valid: list[list[tuple[int, int]]] = [[] for _ in plan.channels]
        for off, ci, seq, k, n, s0, s1 in jobs:
            store = plan.channels[ci].store
            slot = seq % store.capacity
            if k > 1:
                out[ci, off : off + k * n].reshape(k, n, plan.components)[...] = store.samples[
                    slot : slot + k, :n
                ]
                a, b = off, off + k * n
            else:
                out[ci, off + s0 : off + s1] = store.samples[slot, s0:s1]
                a, b = off + s0, off + s1
            # Seqlock check: data is good if the writer had not yet started
            # overwriting these slots when we finished reading them.
            oldest = store.oldest_valid_seq()
            if seq >= oldest:
                valid[ci].append((a, b))
            elif seq + k - 1 >= oldest:  # run partly overwritten: keep the good tail
                valid[ci].append((a + (oldest - seq) * n, b))

        all_gaps: list[list[tuple[int, int]]] = []
        for ci in range(len(plan.channels)):
            gaps = _gaps(valid[ci], n_out)
            for a, b in gaps:
                out[ci, a:b] = 0
            all_gaps.append(gaps)

        abs_start = plan.ref_s * PS + plan.start_ps
        return AlignedMeta(
            channels=[p.channel for p in plan.channels],
            sample_rate_hz=plan.fs,
            n_samples=n_out,
            time_scheme=TIME_SCHEMES[plan.scheme],
            start_s=abs_start // PS,
            start_frac_ps=abs_start % PS,
            gaps=all_gaps,
            is_complex=plan.components == 2,
        )

    def get_aligned(
        self, seconds: float, channels: list[int] | None = None
    ) -> tuple[np.ndarray, AlignedMeta]:
        plan = self.plan_aligned(seconds, channels)
        out = np.empty(plan.shape, dtype=np.int16)
        return out, self.fill_aligned(plan, out)


def _runs(
    offs: np.ndarray, seqs: np.ndarray, counts: np.ndarray, cap: int, n_out: int, max_run: int = 64
):
    """Yield [i, j) index ranges of packets that can be copied as one block:
    same sample count, back-to-back in time, consecutive seq, no slot wrap."""
    m = len(offs)
    if m == 0:
        return
    brk = np.ones(m, dtype=bool)
    brk[1:] = (
        (offs[1:] != offs[:-1] + counts[:-1])
        | (counts[1:] != counts[:-1])
        | (seqs[1:] != seqs[:-1] + 1)
        | (seqs[1:] % cap == 0)
    )
    # Packets straddling either end of the window get runs of their own.
    edge = (offs < 0) | (offs + counts > n_out)
    brk |= edge
    brk[1:] |= edge[:-1]
    starts = np.flatnonzero(brk).tolist() + [m]
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        for i in range(a, b, max_run):
            yield i, min(i + max_run, b)


def _gaps(intervals: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    gaps = []
    pos = 0
    for a, b in sorted(intervals):
        if a > pos:
            gaps.append((pos, a))
        pos = max(pos, b)
    if pos < n:
        gaps.append((pos, n))
    return gaps
