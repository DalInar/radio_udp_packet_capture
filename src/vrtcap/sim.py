"""Synthetic VITA 49.2 signal data source, for testing without the radio.

Every channel carries the same tone (complex, or a cosine for real data),
timestamped against a shared sample clock, so a correctly aligned capture shows
identical samples on all channels even when the channels' packet boundaries
are offset from each other.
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
    class_id_word,
)

log = logging.getLogger(__name__)

PS_PER_SECOND = 10**12
HEADER_BYTES = 20  # header word, stream ID, TSI, TSF (2 words); +8 with a class ID


class SyntheticSource:
    """Packets for one channel.

    ``components`` is 2 for complex I/Q samples (a complex tone) or 1 for real
    samples (a cosine). A real packet with an odd number of samples ends with
    16 bits of padding, so it also carries a class ID whose pad bit count says
    so, as VITA 49 requires for the receiver to get the sample count right.
    """

    def __init__(
        self,
        cfg: SyntheticConfig,
        channel: int,
        *,
        payload_dtype: str = ">i2",
        swap_iq: bool = False,
        header_format: HeaderFormat = VITA_STANDARD,
        components: int = 2,
    ):
        if cfg.epoch_s is None:
            raise ValueError("SyntheticConfig.epoch_s must be set")
        if components not in (1, 2):
            raise ValueError("components must be 1 (real) or 2 (complex)")
        self.cfg = cfg
        self.channel = channel
        self.components = components
        self.stream_id = 0x1000 + channel
        offsets = cfg.channel_offsets_samples
        self.offset_samples = offsets[channel] if channel < len(offsets) else 0
        spp = cfg.samples_per_packet

        data_bytes = 2 * components * spp
        pad_bytes = -data_bytes % 4  # pad the payload to whole 32-bit words
        self._class_id = (
            class_id_word(oui=0, packet_class=1, pad_bits=8 * pad_bytes) if pad_bytes else None
        )
        self.header_bytes = HEADER_BYTES + (8 if self._class_id is not None else 0)
        self.packet_bytes = self.header_bytes + data_bytes + pad_bytes
        self._size_words = self.packet_bytes // 4
        e = ">" if header_format.byte_order == "big" else "<"
        n_words = self.header_bytes // 4
        self._hdr = struct.Struct(f"{e}{n_words}I")
        self._msw_first = header_format.msw_first

        # The tone is periodic in exactly one packet, so with a fixed per-channel
        # offset every packet of a channel has the same payload: build it once.
        tone = self.expected_samples(cfg, self.offset_samples, spp, components)
        wire = tone[:, ::-1] if swap_iq and components == 2 else tone
        self.payload = wire.astype(payload_dtype).tobytes() + bytes(pad_bytes)

    @classmethod
    def from_config(cls, config: Config, channel: int) -> SyntheticSource:
        """A source emitting the wire format ``config`` expects to receive."""
        return cls(
            config.synthetic,
            channel,
            payload_dtype=config.payload_dtype,
            swap_iq=config.payload_swap_iq,
            header_format=config.header_format,
            components=config.payload_components,
        )

    @staticmethod
    def expected_samples(
        cfg: SyntheticConfig, start_sample: int, n: int, components: int = 2
    ) -> np.ndarray:
        """The tone as it should appear in an aligned capture: int16 of shape
        (n, 2) of I/Q pairs, or (n, 1) for real samples."""
        k = np.arange(n) + start_sample
        phase = 2 * np.pi * cfg.tone_bin * k / cfg.samples_per_packet
        out = np.empty((n, components), dtype=np.int16)
        out[:, 0] = np.round(cfg.amplitude * np.cos(phase))
        if components == 2:
            out[:, 1] = np.round(cfg.amplitude * np.sin(phase))
        return out

    def timestamp(self, pkt_no: int) -> tuple[int, int]:
        """(TSI seconds, TSF picoseconds) of the first sample of packet ``pkt_no``."""
        fs = self.cfg.sample_rate_hz
        sample = pkt_no * self.cfg.samples_per_packet + self.offset_samples
        sec, rem = divmod(sample, fs)
        return self.cfg.epoch_s + sec, rem * PS_PER_SECOND // fs

    def _u64_words(self, value: int) -> tuple[int, int]:
        hi, lo = value >> 32, value & 0xFFFFFFFF
        return (hi, lo) if self._msw_first else (lo, hi)

    def write_into(self, buf, pkt_no: int) -> int:
        """Write packet ``pkt_no`` into ``buf``; returns its length in bytes."""
        tsi, tsf = self.timestamp(pkt_no)
        w0 = (
            (PKT_TYPE_SIGNAL_SID << 28)
            | ((self._class_id is not None) << 27)
            | (TSI_UTC << 22)
            | (TSF_REAL_TIME << 20)
            | ((pkt_no & 0xF) << 16)
            | self._size_words
        )
        if self._class_id is None:
            self._hdr.pack_into(buf, 0, w0, self.stream_id, tsi, *self._u64_words(tsf))
        else:
            self._hdr.pack_into(
                buf,
                0,
                w0,
                self.stream_id,
                *self._u64_words(self._class_id),
                tsi,
                *self._u64_words(tsf),
            )
        buf[self.header_bytes : self.packet_bytes] = self.payload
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
