"""Alignment tests: feed synthetic packets through ring -> parser -> history -> engine."""

import numpy as np
import pytest

from vrtcap.config import SyntheticConfig
from vrtcap.history import HistoryStore
from vrtcap.parser import ChannelParser
from vrtcap.query.engine import PS, QueryEngine
from vrtcap.shm_ring import RawRing
from vrtcap.sim import SyntheticSource

OFFSETS = [0, 100, 2199, 37]
SPP = 200
FS = 2_000_000  # 10k packets/s
EPOCH = 1_700_000_000


@pytest.fixture
def setup(shm_name):
    cfg = SyntheticConfig(
        sample_rate_hz=FS,
        samples_per_packet=SPP,
        tone_bin=3,
        channel_offsets_samples=OFFSETS,
        epoch_s=EPOCH,
    )
    rings, stores, parsers = [], [], []
    for ch in range(len(OFFSETS)):
        r = RawRing.create(f"{shm_name}_r{ch}", 64, 2048)
        s = HistoryStore.create(f"{shm_name}_h{ch}", 512, 512, ch, 5000 + ch)
        rings.append(r)
        stores.append(s)
        parsers.append(ChannelParser(r, s, ">i2"))
    yield cfg, rings, stores, parsers
    for r in rings:
        r.close()
    for s in stores:
        s.close()


def feed(cfg, rings, parsers, pkt_range, skip=()):
    for ch, (ring, p) in enumerate(zip(rings, parsers, strict=True)):
        src = SyntheticSource(cfg, ch)
        for k in pkt_range:
            if (ch, k) in skip:
                continue
            slot = ring.try_acquire()
            n = src.write_into(ring.payload_views[slot], k)
            ring.commit(n, ch, 0)
            if ring.pending() > 32:
                p.process()
        while p.process():
            pass


def expected(cfg, meta):
    start_ps = (meta.start_s - EPOCH) * PS + meta.start_frac_ps
    start_sample = start_ps * FS // PS
    assert start_sample * PS // FS == start_ps  # window starts exactly on a sample
    return SyntheticSource.expected_samples(cfg, start_sample, meta.n_samples)


def test_channels_line_up_despite_offset_packets(setup):
    cfg, rings, stores, parsers = setup
    feed(cfg, rings, parsers, range(300))
    engine = QueryEngine(dict(enumerate(stores)), sample_rate_hz=None)  # estimates fs
    out, meta = engine.get_aligned(0.01)  # 20,000 samples = 100 packets
    assert meta.sample_rate_hz == pytest.approx(FS)
    assert meta.n_samples == 20_000
    assert meta.gaps == [[], [], [], []]
    want = expected(cfg, meta)
    for ch in range(len(OFFSETS)):
        np.testing.assert_array_equal(out[ch], want)


def test_dropped_packet_becomes_gap(setup):
    cfg, rings, stores, parsers = setup
    feed(cfg, rings, parsers, range(300), skip={(2, 280)})
    engine = QueryEngine(dict(enumerate(stores)), sample_rate_hz=FS)
    out, meta = engine.get_aligned(0.01)
    assert stores[2].counter(8) == 1  # one sequence gap counted
    assert meta.gaps[0] == [] and len(meta.gaps[2]) == 1
    a, b = meta.gaps[2][0]
    assert b - a == SPP
    assert not out[2, a:b].any()
    want = expected(cfg, meta)
    np.testing.assert_array_equal(out[2, :a], want[:a])
    np.testing.assert_array_equal(out[2, b:], want[b:])
    np.testing.assert_array_equal(out[0], want)


def test_channel_subset_and_history_limit(setup):
    cfg, rings, stores, parsers = setup
    feed(cfg, rings, parsers, range(1000))  # more than capacity (512)
    engine = QueryEngine(dict(enumerate(stores)), sample_rate_hz=FS)
    out, meta = engine.get_aligned(0.01, channels=[3, 1])
    assert meta.channels == [3, 1] and out.shape == (2, 20_000, 2)
    np.testing.assert_array_equal(out[0], out[1])
    # Asking for more than is in history zero-fills the oldest part.
    out, meta = engine.get_aligned(0.1)
    assert all(g and g[0][0] == 0 for g in meta.gaps)


def test_packets_overwritten_during_copy_are_reported(setup):
    cfg, rings, stores, parsers = setup
    feed(cfg, rings, parsers, range(300))
    engine = QueryEngine(dict(enumerate(stores)), sample_rate_hz=FS)
    plan = engine.plan_aligned(0.01)
    # Pretend channel 1's writer lapped the reader up to packet 250 mid-copy.
    stores[1].oldest_valid_seq = lambda: 250
    out = np.full(plan.shape, 7, dtype=np.int16)
    meta = engine.fill_aligned(plan, out)
    assert meta.gaps[0] == [] and len(meta.gaps[1]) == 1
    a, b = meta.gaps[1][0]
    assert a == 0 and not out[1, :b].any()
    rows = plan.channels[1].rows
    first_ok = np.flatnonzero(rows["seq"] == 250)[0]
    expected_b = round((int(plan.channels[1].t_ps[first_ok]) - plan.start_ps) * FS / PS)
    assert b == expected_b
    np.testing.assert_array_equal(out[1, b:], out[0, b:])
