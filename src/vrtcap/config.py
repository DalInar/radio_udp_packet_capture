"""Configuration, loadable from a TOML file (see config/example.toml)."""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PAYLOAD_FORMATS = {
    "int16_iq_be": ">i2",  # VITA 49 default: big-endian, I then Q
    "int16_iq_le": "<i2",
}


@dataclass
class SyntheticConfig:
    """Settings for the synthetic packet source (used by ``receiver = "synthetic"``
    and by the ``vrtcap sim`` UDP sender)."""

    sample_rate_hz: int = 22_000_000
    samples_per_packet: int = 2200  # 8800 B payload + 20 B header: fits a 9000 B MTU
    tone_bin: int = 7  # tone frequency = tone_bin * fs / samples_per_packet
    amplitude: int = 8000
    #: Per-channel time offset of packet boundaries, in samples. Lets you check
    #: that the aligned query lines channels up even when packets don't.
    channel_offsets_samples: list[int] = field(default_factory=list)
    #: Shared time origin (UTC seconds). Filled in at start-up if not given.
    epoch_s: int | None = None

    @property
    def packets_per_second(self) -> float:
        return self.sample_rate_hz / self.samples_per_packet


@dataclass
class Config:
    ports: list[int] = field(default_factory=lambda: list(range(50000, 50008)))
    bind_address: str = "0.0.0.0"

    #: Receiver backend name (see vrtcap.receivers): "socket" or "synthetic".
    receiver: str = "socket"
    ports_per_receiver: int = 1
    ports_per_parser: int = 4
    socket_rcvbuf_bytes: int = 64 * 1024 * 1024

    #: Largest datagram accepted (bytes). Jumbo frames: 9000 B MTU -> 8972 B UDP payload.
    max_packet_bytes: int = 9216
    #: Raw ring depth per port, in packets (8192 = ~0.8 s at 10k packets/s).
    raw_ring_slots: int = 8192

    history_seconds: float = 4.0
    expected_packets_per_second: int = 10_000
    payload_format: str = "int16_iq_be"
    #: Sample rate for timestamp alignment. None = estimate from packet timestamps.
    sample_rate_hz: float | None = None

    query_socket: str = "/tmp/vrtcap.sock"
    shm_prefix: str = "vrtcap"
    stats_interval_s: float = 5.0

    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)

    # ------------------------------------------------------------------ derived
    @property
    def n_channels(self) -> int:
        return len(self.ports)

    @property
    def history_capacity(self) -> int:
        """Packets of history kept per channel (10 % headroom over the target)."""
        return math.ceil(self.history_seconds * self.expected_packets_per_second * 1.1) + 64

    @property
    def max_samples_per_packet(self) -> int:
        return self.max_packet_bytes // 4

    @property
    def payload_dtype(self) -> str:
        return PAYLOAD_FORMATS[self.payload_format]

    def validate(self) -> None:
        if not self.ports:
            raise ValueError("at least one port is required")
        if len(set(self.ports)) != len(self.ports):
            raise ValueError("ports must be unique")
        if self.payload_format not in PAYLOAD_FORMATS:
            raise ValueError(f"payload_format must be one of {sorted(PAYLOAD_FORMATS)}")
        for name in ("ports_per_receiver", "ports_per_parser", "raw_ring_slots"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, data: dict) -> Config:
        data = dict(data)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        syn = data.pop("synthetic", {})
        syn_known = {f.name for f in fields(SyntheticConfig)}
        if set(syn) - syn_known:
            raise ValueError(f"unknown [synthetic] keys: {sorted(set(syn) - syn_known)}")
        cfg = cls(**data, synthetic=SyntheticConfig(**syn))
        cfg.validate()
        return cfg

    @classmethod
    def from_toml(cls, path: str | Path) -> Config:
        with open(path, "rb") as f:
            return cls.from_dict(tomllib.load(f))

    def to_dict(self) -> dict:
        return asdict(self)
