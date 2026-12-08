"""Full multi-process pipeline tests (real processes, real shared memory)."""

import socket
import threading
import time

import numpy as np
import pytest

from vrtcap.config import Config, SyntheticConfig
from vrtcap.pipeline import Pipeline
from vrtcap.query import QueryError, VrtCapClient
from vrtcap.query.engine import PS
from vrtcap.sim import SyntheticSource, run_udp_sender


def free_udp_ports(n):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def make_config(tmp_path, shm_name, receiver, n_ports=4):
    return Config(
        ports=free_udp_ports(n_ports),
        bind_address="127.0.0.1",
        receiver=receiver,
        ports_per_parser=2,
        socket_rcvbuf_bytes=4 * 1024 * 1024,
        raw_ring_slots=4096,
        history_seconds=1.0,
        query_socket=str(tmp_path / "q.sock"),
        shm_prefix=shm_name,
        synthetic=SyntheticConfig(channel_offsets_samples=[0, 100, 1500, 2199]),
    )


def check_aligned(cap, cfg, pipe=None):
    m = cap.meta
    assert m.sample_rate_hz == pytest.approx(cfg.synthetic.sample_rate_hz, rel=1e-6)
    fs = cfg.synthetic.sample_rate_hz
    start_ps = (m.start_s - cfg.synthetic.epoch_s) * PS + m.start_frac_ps
    want = SyntheticSource.expected_samples(
        cfg.synthetic, round(start_ps * fs / PS), m.n_samples, cfg.payload_components
    )
    if not m.is_complex:
        want = want[:, 0]  # real captures come back as (channels, samples)
    for i in range(len(m.channels)):
        ok = np.ones(m.n_samples, bool)
        for a, b in m.gaps[i]:
            ok[a:b] = False
        # On failure, show where the gaps are and what the pipeline counted, so
        # an intermittent failure can be told apart (drops vs. alignment bug).
        assert ok.mean() > 0.95, (
            f"channel {m.channels[i]}: {1 - ok.mean():.1%} missing; gaps={m.gaps}; "
            f"window start {m.start_s}.{m.start_frac_ps:012d}; "
            f"stats={pipe.stats() if pipe is not None else 'n/a'}"
        )
        np.testing.assert_array_equal(cap.samples[i][ok], want[ok])


def wait_for_data(client, seconds, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        try:
            st = client.status()
            if all(c["packets_in_history"] > seconds * 10_000 for c in st["channels"]):
                return st
        except QueryError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(st)
        time.sleep(0.1)


def test_synthetic_pipeline(tmp_path, shm_name):
    cfg = make_config(tmp_path, shm_name, "synthetic")
    with Pipeline(cfg) as pipe, VrtCapClient(cfg.query_socket) as client:
        wait_for_data(client, 0.3)
        with client.get_last(0.2) as cap:
            assert cap.samples.shape == (4, 4_400_000, 2)
            check_aligned(cap, pipe.config, pipe)
        stats = pipe.stats()
        assert all(s.parse_errors == 0 and s.ring_drops == 0 for s in stats)


@pytest.mark.parametrize(
    "wire",
    [
        {},  # VITA 49 standard (big-endian)
        {"header_byte_order": "little", "payload_format": "int16_qi_le"},
        {"payload_format": "int16_real_be"},
    ],
    ids=["big_endian", "little_endian", "real"],
)
def test_socket_pipeline_with_udp_sender(tmp_path, shm_name, wire):
    cfg = make_config(tmp_path, shm_name, "socket")
    for key, value in wire.items():
        setattr(cfg, key, value)
    cfg.synthetic.epoch_s = int(time.time())
    stop = threading.Event()
    with Pipeline(cfg) as pipe, VrtCapClient(cfg.query_socket) as client:
        sender = threading.Thread(
            target=run_udp_sender, args=(cfg,), kwargs={"stop_event": stop}, daemon=True
        )
        sender.start()
        try:
            wait_for_data(client, 0.3, timeout=15)
            with client.get_last(0.2, channels=[2, 0]) as cap:
                assert cap.channels == [2, 0]
                check_aligned(cap, cfg, pipe)
                n = cap.meta.n_samples
                x = cap.values(1)
                assert abs(x[0]) > 0
                if cfg.payload.is_complex:
                    assert cap.is_complex and cap.samples.shape == (2, n, 2)
                    assert x.dtype == np.complex64
                    np.testing.assert_array_equal(cap.iq(1), x)
                else:
                    assert not cap.is_complex and cap.samples.shape == (2, n)
                    assert x.dtype == np.float32
                    with pytest.raises(TypeError, match="real samples"):
                        cap.iq(1)
                assert client.status()["is_complex"] == cfg.payload.is_complex
        finally:
            stop.set()
            sender.join()
        stats = pipe.stats()
        assert sum(s.received for s in stats) > 0
        assert all(s.parse_errors == 0 for s in stats)
