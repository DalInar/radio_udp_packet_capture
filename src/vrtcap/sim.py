"""Synthetic VITA 49.2 signal data source, for testing without the radio.

Every channel carries the same complex tone, timestamped against a shared
sample clock, so a correctly aligned capture shows identical samples on all
channels even when the channels' packet boundaries are offset from each other.
"""

from __future__ import annotations

import logging
import socket
import struct
import time

import numpy as np

from .config import Config, SyntheticConfig
from .vita49 import (
    PKT_TYPE_SIGNAL_SID,
    TSF_REAL_TIME,
    TSI_UTC,
    VITA_STANDARD,
    HeaderFormat,
)

log = logging.getLogger(__name__)

PS_PER_SECOND = 10**12
HEADER_BYTES = 20  # header word, stream ID, TSI, TSF (2 words)


class SyntheticSource:
    def __init__(
        self,
        cfg: SyntheticConfig,
        channel: int,
        *,
        payload_dtype: str = ">i2",
        swap_iq: bool = False,
        header_format: HeaderFormat = VITA_STANDARD,
    ):
        if cfg.epoch_s is None:
            raise ValueError("SyntheticConfig.epoch_s must be set")
        self.cfg = cfg
        self.channel = channel
        self.stream_id = 0x1000 + channel
        offsets = cfg.channel_offsets_samples
        self.offset_samples = offsets[channel] if channel < len(offsets) else 0
        spp = cfg.samples_per_packet
        self.packet_bytes = HEADER_BYTES + 4 * spp
        self._size_words = self.packet_bytes // 4
        e = ">" if header_format.byte_order == "big" else "<"
        self._hdr = struct.Struct(e + "5I")  # header, stream ID, TSI, TSF as 2 words
        self._msw_first = header_format.msw_first

        # The tone is periodic in exactly one packet, so with a fixed per-channel
        # offset every packet of a channel has the same payload: build it once.
        k = np.arange(spp) + self.offset_samples
        phase = 2 * np.pi * cfg.tone_bin * k / spp
        iq = np.empty((spp, 2), dtype=payload_dtype)
        i_col, q_col = (1, 0) if swap_iq else (0, 1)
        iq[:, i_col] = np.round(cfg.amplitude * np.cos(phase))
        iq[:, q_col] = np.round(cfg.amplitude * np.sin(phase))
        self.payload = iq.tobytes()

    @classmethod
    def from_config(cls, config: Config, channel: int) -> SyntheticSource:
        """A source emitting the wire format ``config`` expects to receive."""
        return cls(
            config.synthetic,
            channel,
            payload_dtype=config.payload_dtype,
            swap_iq=config.payload_swap_iq,
            header_format=config.header_format,
        )

    @staticmethod
    def expected_samples(cfg: SyntheticConfig, start_sample: int, n: int) -> np.ndarray:
        """The tone as it should appear in an aligned capture (int16 I/Q pairs)."""
        k = np.arange(n) + start_sample
        phase = 2 * np.pi * cfg.tone_bin * k / cfg.samples_per_packet
        out = np.empty((n, 2), dtype=np.int16)
        out[:, 0] = np.round(cfg.amplitude * np.cos(phase))
        out[:, 1] = np.round(cfg.amplitude * np.sin(phase))
        return out

    def timestamp(self, pkt_no: int) -> tuple[int, int]:
        """(TSI seconds, TSF picoseconds) of the first sample of packet ``pkt_no``."""
        fs = self.cfg.sample_rate_hz
        sample = pkt_no * self.cfg.samples_per_packet + self.offset_samples
        sec, rem = divmod(sample, fs)
        return self.cfg.epoch_s + sec, rem * PS_PER_SECOND // fs

    def write_into(self, buf, pkt_no: int) -> int:
        """Write packet ``pkt_no`` into ``buf``; returns its length in bytes."""
        tsi, tsf = self.timestamp(pkt_no)
        w0 = (
            (PKT_TYPE_SIGNAL_SID << 28)
            | (TSI_UTC << 22)
            | (TSF_REAL_TIME << 20)
            | ((pkt_no & 0xF) << 16)
            | self._size_words
        )
        hi, lo = tsf >> 32, tsf & 0xFFFFFFFF
        if not self._msw_first:
            hi, lo = lo, hi
        self._hdr.pack_into(buf, 0, w0, self.stream_id, tsi, hi, lo)
        buf[HEADER_BYTES : self.packet_bytes] = self.payload
        return self.packet_bytes

    def packet(self, pkt_no: int) -> bytes:
        buf = bytearray(self.packet_bytes)
        self.write_into(buf, pkt_no)
        return bytes(buf)


def current_packet_number(cfg: SyntheticConfig) -> int:
    """Packet number that the shared sample clock is at right now."""
    return int((time.time() - cfg.epoch_s) * cfg.packets_per_second)


def run_udp_sender(
    config: Config, host: str = "127.0.0.1", duration_s: float | None = None, stop_event=None
) -> int:
    """Send synthetic packets to every configured port at the real-time rate.

    Returns the number of packets sent per port.
    """
    cfg = config.synthetic
    if cfg.epoch_s is None:
        cfg.epoch_s = int(time.time())
    sources = [SyntheticSource.from_config(config, ch) for ch in range(config.n_channels)]
    dests = [(host, p) for p in config.ports]
    buf = bytearray(max(s.packet_bytes for s in sources))
    mv = memoryview(buf)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
    next_pkt = current_packet_number(cfg)
    first = next_pkt
    t_end = None if duration_s is None else time.monotonic() + duration_s
    log.info("sending %.0f packets/s to %d ports on %s", cfg.packets_per_second, len(dests), host)
    try:
        while (t_end is None or time.monotonic() < t_end) and not (
            stop_event is not None and stop_event.is_set()
        ):
            target = current_packet_number(cfg)
            if target <= next_pkt:
                time.sleep(0.0005)
                continue
            # If we fall far behind (e.g. process was descheduled), skip ahead
            # rather than bursting: the receiver will see it as a gap.
            if target - next_pkt > cfg.packets_per_second:
                next_pkt = target - 1
            while next_pkt < target:
                for src, dest in zip(sources, dests, strict=True):
                    n = src.write_into(mv, next_pkt)
                    sock.sendto(mv[:n], dest)
                next_pkt += 1
    finally:
        sock.close()
    return next_pkt - first
