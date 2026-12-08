"""Alignment tests: feed synthetic packets through ring -> parser -> history -> engine."""

import numpy as np
import pytest

from vrtcap.config import SyntheticConfig
from vrtcap.history import H_PARSE_ERRORS, HistoryStore
from vrtcap.parser import ChannelParser
from vrtcap.query.engine import PS, QueryEngine
from vrtcap.shm_ring import RawRing
from vrtcap.sim import SyntheticSource
from vrtcap.vita49 import HeaderFormat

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
    comps = 2 if meta.is_complex else 1
    return SyntheticSource.expected_samples(cfg, start_sample, meta.n_samples, comps)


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


@pytest.mark.parametrize(
    "header_format, payload_dtype, swap_iq",
    [
        (HeaderFormat("little", True), "<i2", False),
        (HeaderFormat("little", True), "<i2", True),  # whole 32-bit sample words swapped
        (HeaderFormat("little", False), "<i2", False),
    ],
)
def test_little_endian_radio_formats(shm_name, header_format, payload_dtype, swap_iq):
    cfg = SyntheticConfig(
        sample_rate_hz=FS,
        samples_per_packet=SPP,
        tone_bin=3,
        channel_offsets_samples=[0, 150],
        epoch_s=EPOCH,
    )
    fmt_kw = dict(payload_dtype=payload_dtype, swap_iq=swap_iq, header_format=header_format)
    stores = {}
    try:
        for ch in range(2):
            ring = RawRing.create(f"{shm_name}_r{ch}", 512, 2048)
            store = stores[ch] = HistoryStore.create(f"{shm_name}_h{ch}", 512, 512, ch, 1)
            parser = ChannelParser(ring, store, **fmt_kw)
            src = SyntheticSource(cfg, ch, **fmt_kw)
            for k in range(300):
                n = src.write_into(ring.payload_views[ring.try_acquire()], k)
                ring.commit(n, ch, 0)
            parser.process(1000)
            ring.close()
            assert store.counter(H_PARSE_ERRORS) == 0
        out, meta = QueryEngine(stores, sample_rate_hz=FS).get_aligned(0.01)
        assert meta.gaps == [[], []]
        want = expected(cfg, meta)
        np.testing.assert_array_equal(out[0], want)
        np.testing.assert_array_equal(out[1], want)
    finally:
        for s in stores.values():
            s.close()


def test_byte_order_mismatch_is_counted_and_hinted(shm_name, caplog):
    cfg = SyntheticConfig(sample_rate_hz=FS, samples_per_packet=SPP, epoch_s=EPOCH)
    ring = RawRing.create(f"{shm_name}_r", 16, 2048)
    store = HistoryStore.create(f"{shm_name}_h", 16, 512, 0, 50001)
    try:
        src = SyntheticSource(cfg, 0, payload_dtype="<i2", header_format=HeaderFormat("little"))
        for k in range(5):
            ring.commit(src.write_into(ring.payload_views[ring.try_acquire()], k), 0, 0)
        with caplog.at_level("WARNING"):
            ChannelParser(ring, store, ">i2").process()  # configured as standard big-endian
        assert store.counter(H_PARSE_ERRORS) == 5 and store.write_count == 0
        assert "header_byte_order = 'little'" in caplog.text
        assert caplog.text.count("header_byte_order") == 1  # hinted once, not per packet
    finally:
        ring.close()
        store.close()


@pytest.mark.parametrize("spp", [200, 201], ids=["even", "odd_padded"])
@pytest.mark.parametrize("payload_dtype", [">i2", "<i2"])
def test_real_samples(shm_name, spp, payload_dtype):
    """Real int16 samples, including odd-length packets whose last 16 bits are
    padding announced by the class ID's pad bit count."""
    cfg = SyntheticConfig(
        sample_rate_hz=spp * 10_000,
        samples_per_packet=spp,
        tone_bin=3,
        channel_offsets_samples=[0, 77],
        epoch_s=EPOCH,
    )
    fmt_kw = dict(payload_dtype=payload_dtype, components=1)
    stores = {}
    try:
        for ch in range(2):
            ring = RawRing.create(f"{shm_name}_r{ch}", 512, 2048)
            store = stores[ch] = HistoryStore.create(f"{shm_name}_h{ch}", 512, 1024, ch, 1, 1)
            src = SyntheticSource(cfg, ch, **fmt_kw)
            assert (src._class_id is not None) == (spp % 2 == 1)
            for k in range(300):
                n = src.write_into(ring.payload_views[ring.try_acquire()], k)
                ring.commit(n, ch, 0)
            ChannelParser(ring, store, payload_dtype).process(1000)
            ring.close()
            rows = store.snapshot_index()
            assert set(rows["n_samples"].tolist()) == {spp}  # padding not counted as a sample
        engine = QueryEngine(stores, sample_rate_hz=None)
        assert not engine.is_complex
        out, meta = engine.get_aligned(0.01)
        assert not meta.is_complex and out.shape == (2, spp * 100, 1)
        assert meta.sample_rate_hz == pytest.approx(spp * 10_000)
        assert meta.gaps == [[], []]
        want = SyntheticSource.expected_samples(
            cfg,
            ((meta.start_s - EPOCH) * PS + meta.start_frac_ps) * cfg.sample_rate_hz // PS,
            meta.n_samples,
            1,
        )
        np.testing.assert_array_equal(out[0], want)
        np.testing.assert_array_equal(out[1], want)
    finally:
        for s in stores.values():
            s.close()


def test_mixed_real_and_complex_stores_rejected(shm_name):
    a = HistoryStore.create(f"{shm_name}_a", 8, 8, 0, 1, components=2)
    b = HistoryStore.create(f"{shm_name}_b", 8, 8, 1, 2, components=1)
    try:
        with pytest.raises(ValueError, match="disagree on sample format"):
            QueryEngine({0: a, 1: b})
    finally:
        a.close()
        b.close()
