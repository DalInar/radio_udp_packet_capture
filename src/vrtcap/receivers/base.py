"""Receiver backend interface.

A receiver's only job is to move datagrams from the NIC into the per-port
:class:`~vrtcap.shm_ring.RawRing` as fast as possible, stamping each with the
host receive time. It must never block on the downstream parser: if a ring is
full, it discards the packet and calls ``ring.count_drop()``.

To add a backend (io_uring, AF_XDP, a C helper, pcap replay, ...), subclass
:class:`Receiver`, implement :meth:`run`, and decorate it with
:func:`register`. Nothing downstream of the ring needs to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from ..config import Config
from ..shm_ring import RawRing


@dataclass
class PortAssignment:
    index: int  # channel index (position in Config.ports)
    port: int  # UDP port number
    ring: RawRing


class Receiver(ABC):
    name: ClassVar[str]

    def __init__(self, config: Config, assignments: list[PortAssignment]):
        self.config = config
        self.assignments = assignments

    def setup(self) -> None:  # noqa: B027 - optional hook
        """Bind sockets / allocate resources. Called before the ready signal."""

    @abstractmethod
    def run(self, stop_event) -> None:
        """Receive until ``stop_event`` is set."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources (rings are closed by the caller)."""


_REGISTRY: dict[str, type[Receiver]] = {}


def register(cls: type[Receiver]) -> type[Receiver]:
    _REGISTRY[cls.name] = cls
    return cls


def get_receiver_class(name: str) -> type[Receiver]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown receiver {name!r}; available: {sorted(_REGISTRY)}") from None
