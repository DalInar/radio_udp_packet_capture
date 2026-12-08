"""Supervisor: creates the shared memory and runs the three process stages.

    receivers (1 per ``ports_per_receiver`` ports)   NIC  -> raw rings
    parsers   (1 per ``ports_per_parser`` ports)     raw rings -> history stores
    query server (1)                                 history stores -> clients

The supervisor owns (creates and unlinks) every ring and store; child
processes attach by name. Processes are started with the "spawn" method so
they don't inherit sockets or state from the parent.
"""

from __future__ import annotations

import copy
import logging
import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass

from .cleanup import stale_segments
from .config import Config
from .history import H_NOT_SIGNAL, H_PARSE_ERRORS, H_SEQ_GAPS, HistoryStore
from .shm_ring import RawRing

log = logging.getLogger(__name__)


def _chunks(seq: list, n: int) -> list[list]:
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def _child_init(level: int) -> None:
    # Ctrl-C is delivered to the whole process group; children shut down via
    # the stop event set by the supervisor instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=level, format="%(asctime)s %(processName)s %(levelname)s %(message)s")


# ---------------------------------------------------------------------- process entry points
def _receiver_main(config: Config, items: list[tuple[int, str]], stop, ready, log_level) -> None:
    from .receivers import PortAssignment, get_receiver_class

    _child_init(log_level)
    rings = [RawRing.attach(name) for _, name in items]
    assignments = [
        PortAssignment(idx, config.ports[idx], r) for (idx, _), r in zip(items, rings, strict=True)
    ]
    rx = get_receiver_class(config.receiver)(config, assignments)
    try:
        rx.setup()
        ready.set()
        rx.run(stop)
    finally:
        rx.close()
        for r in rings:
            r.close()


def _parser_main(config: Config, items: list[tuple[str, str]], stop, ready, log_level) -> None:
    from .parser import ChannelParser, run_parser

    _child_init(log_level)
    chans = [
        ChannelParser(
            RawRing.attach(rn),
            HistoryStore.attach(sn),
            config.payload_dtype,
            swap_iq=config.payload_swap_iq,
            header_format=config.header_format,
        )
        for rn, sn in items
    ]
    try:
        ready.set()
        run_parser(chans, stop)
    finally:
        for c in chans:
            c.ring.close()
            c.store.close()


def _query_main(config: Config, store_names: dict[int, str], stop, ready, log_level) -> None:
    from .query.server import QueryServer

    _child_init(log_level)
    QueryServer(
        config.query_socket,
        store_names,
        sample_rate_hz=config.sample_rate_hz,
        prefix=config.shm_prefix,
    ).serve(stop, ready)


# ---------------------------------------------------------------------- supervisor
@dataclass
class PortStats:
    channel: int
    port: int
    received: int  # datagrams taken off the socket (incl. ring-full drops)
    ring_drops: int  # discarded because the parser fell behind
    ring_fill: int  # packets waiting in the raw ring
    parsed: int  # packets stored in history
    seq_gaps: int  # packet-count discontinuities (sender or network drops)
    parse_errors: int
    non_signal: int
    kernel_drops: int | None  # socket buffer overflows reported by the kernel


class Pipeline:
    def __init__(self, config: Config):
        config.validate()
        self.config = copy.deepcopy(config)
        if self.config.receiver == "synthetic" and self.config.synthetic.epoch_s is None:
            self.config.synthetic.epoch_s = int(time.time())
        tag = f"{self.config.shm_prefix}_{os.getpid()}"
        self.ring_names = [f"{tag}_raw{i}" for i in range(self.config.n_channels)]
        self.store_names = [f"{tag}_hist{i}" for i in range(self.config.n_channels)]
        self.rings: list[RawRing] = []
        self.stores: list[HistoryStore] = []
        self.procs: list[mp.Process] = []
        self._ctx = mp.get_context("spawn")
        self._stop = self._ctx.Event()

    # ------------------------------------------------------------------ lifecycle
    def start(self, timeout: float = 30.0) -> None:
        cfg = self.config
        n = cfg.n_channels
        cap, max_s = cfg.history_capacity, cfg.max_samples_per_packet
        comps = cfg.payload_components
        total = n * HistoryStore.nbytes(cap, max_s, comps) / 2**30
        log.info("allocating %d x %d-packet history (%.2f GiB total)", n, cap, total)
        stale = stale_segments(cfg.shm_prefix)
        if stale:
            log.warning(
                "%d stale shared memory segment(s) from crashed runs are holding %.2f GiB "
                "in /dev/shm; run `vrtcap cleanup` to free them",
                len(stale),
                sum(s.size for s in stale) / 2**30,
            )
        try:
            for i, port in enumerate(cfg.ports):
                self.rings.append(
                    RawRing.create(self.ring_names[i], cfg.raw_ring_slots, cfg.max_packet_bytes)
                )
                self.stores.append(
                    HistoryStore.create(self.store_names[i], cap, max_s, i, port, comps)
                )

            level = logging.getLogger().getEffectiveLevel()
            readies = []
            idx = list(range(n))

            def spawn(target, name, *args):
                ready = self._ctx.Event()
                p = self._ctx.Process(
                    target=target, name=name, args=(cfg, *args, self._stop, ready, level)
                )
                p.start()
                self.procs.append(p)
                readies.append((p, ready))

            # Query server and parsers first, so nothing is waiting on them.
            spawn(_query_main, "query", dict(enumerate(self.store_names)))
            for k, group in enumerate(_chunks(idx, cfg.ports_per_parser)):
                spawn(
                    _parser_main,
                    f"parser{k}",
                    [(self.ring_names[i], self.store_names[i]) for i in group],
                )
            for k, group in enumerate(_chunks(idx, cfg.ports_per_receiver)):
                spawn(_receiver_main, f"rx{k}", [(i, self.ring_names[i]) for i in group])

            deadline = time.monotonic() + timeout
            for p, ready in readies:
                while not ready.wait(0.1):
                    if not p.is_alive():
                        raise RuntimeError(f"process {p.name} exited with code {p.exitcode}")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"process {p.name} did not become ready")
        except BaseException:
            self.stop()
            raise

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for p in self.procs:
            p.join(timeout)
            if p.is_alive():
                log.warning("terminating %s", p.name)
                p.terminate()
                p.join(1)
        self.procs.clear()
        for r in self.rings:
            r.close(unlink=True)
        for s in self.stores:
            s.close(unlink=True)
        self.rings.clear()
        self.stores.clear()

    def dead_processes(self) -> list[str]:
        return [p.name for p in self.procs if not p.is_alive()]

    def __enter__(self) -> Pipeline:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------ monitoring
    def stats(self) -> list[PortStats]:
        kdrops = udp_kernel_drops(self.config.ports) if self.config.receiver == "socket" else {}
        out = []
        for i, (r, s) in enumerate(zip(self.rings, self.stores, strict=True)):
            w = r.write_index
            out.append(
                PortStats(
                    channel=i,
                    port=s.port,
                    received=w + r.drops,
                    ring_drops=r.drops,
                    ring_fill=w - r.read_index,
                    parsed=s.write_count,
                    seq_gaps=s.counter(H_SEQ_GAPS),
                    parse_errors=s.counter(H_PARSE_ERRORS),
                    non_signal=s.counter(H_NOT_SIGNAL),
                    kernel_drops=kdrops.get(s.port),
                )
            )
        return out


def udp_kernel_drops(ports: list[int]) -> dict[int, int]:
    """Per-port receive drops from /proc/net/udp{,6} (Linux only)."""
    wanted = set(ports)
    drops: dict[int, int] = {}
    for path in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            with open(path) as f:
                next(f)
                for line in f:
                    parts = line.split()
                    port = int(parts[1].rsplit(":", 1)[1], 16)
                    if port in wanted:
                        drops[port] = drops.get(port, 0) + int(parts[-1])
        except (OSError, StopIteration, ValueError, IndexError):
            continue
    return drops
