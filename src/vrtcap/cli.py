"""Command line: ``vrtcap run | sim | status | get``."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time

from .config import Config


def _load(args) -> Config:
    return Config.from_toml(args.config) if args.config else Config()


def cmd_run(args) -> int:
    from .pipeline import Pipeline

    cfg = _load(args)
    if args.receiver:
        cfg.receiver = args.receiver
    pipe = Pipeline(cfg)
    stopping = False

    def on_signal(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    pipe.start()
    logging.info(
        "capturing on ports %s with %r receiver; query socket %s",
        cfg.ports,
        cfg.receiver,
        cfg.query_socket,
    )
    prev = {s.channel: s for s in pipe.stats()}
    t_prev = time.monotonic()
    rc = 0
    try:
        while not stopping:
            deadline = time.monotonic() + cfg.stats_interval_s
            while not stopping and time.monotonic() < deadline:
                time.sleep(0.1)
            dead = pipe.dead_processes()
            if dead:
                logging.error("process(es) died: %s; shutting down", dead)
                rc = 1
                break
            now = time.monotonic()
            dt = now - t_prev
            for s in pipe.stats():
                p = prev[s.channel]
                logging.info(
                    "ch%d port %d: %7.0f pkt/s rx, %7.0f pkt/s parsed, ring %5d, "
                    "ring drops %d, seq gaps %d, kernel drops %s, errors %d, non-signal %d",
                    s.channel,
                    s.port,
                    (s.received - p.received) / dt,
                    (s.parsed - p.parsed) / dt,
                    s.ring_fill,
                    s.ring_drops,
                    s.seq_gaps,
                    s.kernel_drops,
                    s.parse_errors,
                    s.non_signal,
                )
                prev[s.channel] = s
            t_prev = now
    finally:
        logging.info("stopping")
        pipe.stop()
    return rc


def cmd_sim(args) -> int:
    from .sim import run_udp_sender

    cfg = _load(args)
    try:
        n = run_udp_sender(cfg, host=args.host, duration_s=args.duration)
    except KeyboardInterrupt:
        return 0
    logging.info("sent %d packets per port", n)
    return 0


def cmd_cleanup(args) -> int:
    from .cleanup import find_segments, remove_segments

    prefix = args.prefix or _load(args).shm_prefix
    segments = find_segments(prefix)
    stale = [s for s in segments if not s.alive]
    live = [s for s in segments if s.alive]
    for seg in live:
        print(f"  in use  {seg.name:40s} {seg.size / 2**20:10.1f} MiB  (pid {seg.pid} running)")
    for seg in stale:
        print(f"  stale   {seg.name:40s} {seg.size / 2**20:10.1f} MiB  (pid {seg.pid} gone)")
    total = sum(s.size for s in stale) / 2**30
    if not stale:
        print(f"no stale '{prefix}_*' shared memory found")
        return 0
    if args.dry_run:
        print(f"{len(stale)} stale segment(s), {total:.2f} GiB; rerun without --dry-run to remove")
        return 0
    removed = remove_segments(stale)
    print(f"removed {len(removed)} stale segment(s), freeing {total:.2f} GiB")
    return 0


def cmd_status(args) -> int:
    from .query import VrtCapClient

    with VrtCapClient(args.socket) as c:
        print(json.dumps(c.status(), indent=2))
    return 0


def cmd_get(args) -> int:
    import numpy as np

    from .query import VrtCapClient

    channels = [int(c) for c in args.channels.split(",")] if args.channels else None
    with VrtCapClient(args.socket) as c, c.get_last(args.seconds, channels) as cap:
        m = cap.meta
        print(
            f"{len(m.channels)} channels x {m.n_samples} samples at {m.sample_rate_hz:.6g} Hz, "
            f"start {m.start_s}.{m.start_frac_ps:012d} ({m.time_scheme})"
        )
        for ch, gaps in zip(m.channels, m.gaps, strict=True):
            missing = sum(b - a for a, b in gaps)
            print(f"  ch{ch}: {len(gaps)} gap(s), {missing} samples missing")
        if args.out:
            np.savez(args.out, samples=cap.samples, meta=json.dumps(m.to_dict()))
            print(f"saved to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vrtcap", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the capture pipeline")
    p.add_argument("-c", "--config", help="TOML config file")
    p.add_argument("--receiver", help="override the receiver backend (socket, synthetic)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sim", help="send synthetic VITA 49.2 packets over UDP")
    p.add_argument("-c", "--config", help="TOML config file (ports, [synthetic])")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--duration", type=float, help="seconds (default: until Ctrl-C)")
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser(
        "cleanup", help="remove shared memory left behind by crashed vrtcap processes"
    )
    p.add_argument("-c", "--config", help="TOML config file (for shm_prefix)")
    p.add_argument("--prefix", help="segment name prefix (default: config's shm_prefix)")
    p.add_argument("-n", "--dry-run", action="store_true", help="list only, remove nothing")
    p.set_defaults(func=cmd_cleanup)

    for name, func, hlp in (
        ("status", cmd_status, "show capture status"),
        ("get", cmd_get, "fetch the last N seconds, time-aligned"),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--socket", default="/tmp/vrtcap.sock")
        p.set_defaults(func=func)
        if name == "get":
            p.add_argument("-s", "--seconds", type=float, default=1.0)
            p.add_argument("--channels", help="comma-separated channel indices")
            p.add_argument("-o", "--out", help="save to .npz")

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
