"""Parser stage: raw rings -> parsed per-channel history.

Every packet is parsed as it arrives: the VITA 49.2 header and trailer are
decoded, the payload is converted from wire byte order into the channel's
int16 I/Q history, and packet-count discontinuities are flagged. One parser
process can serve several ports (``ports_per_parser``); each port's history is
written by exactly one parser.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .history import FLAG_SEQ_GAP, H_NOT_SIGNAL, H_PARSE_ERRORS, H_SEQ_GAPS, HistoryStore
from .shm_ring import RawRing
from .vita49 import Vita49Error, parse_signal_header

log = logging.getLogger(__name__)

BATCH = 512
IDLE_SLEEP_S = 0.0005


@dataclass
class ChannelParser:
    ring: RawRing
    store: HistoryStore
    payload_dtype: str
    last_count: int = -1

    def process(self, max_n: int = BATCH) -> int:
        ring, store = self.ring, self.store
        n = ring.pending(max_n)
        for k in range(n):
            length, _port, rx_ns, view = ring.entry(k)
            try:
                h = parse_signal_header(view, length)
            except Vita49Error as e:
                # Context / extension packets land here until they are supported.
                if length >= 4 and (view[0] >> 4) > 1:
                    store.bump(H_NOT_SIGNAL)
                else:
                    store.bump(H_PARSE_ERRORS)
                    log.debug("channel %d: %s", store.channel, e)
                continue
            flags = 0
            if self.last_count >= 0 and h.packet_count != (self.last_count + 1) & 0xF:
                flags |= FLAG_SEQ_GAP
                store.bump(H_SEQ_GAPS)
            self.last_count = h.packet_count
            store.append(
                view,
                h.payload_offset,
                h.payload_length // 4,
                self.payload_dtype,
                rx_ns=rx_ns,
                tsi=h.tsi,
                tsf=h.tsf,
                tsi_type=h.tsi_type,
                tsf_type=h.tsf_type,
                stream_id=h.stream_id,
                pkt_count=h.packet_count,
                flags=flags,
            )
        if n:
            ring.release(n)
        return n


def run_parser(channels: list[ChannelParser], stop_event) -> None:
    while not stop_event.is_set():
        busy = 0
        for ch in channels:
            busy += ch.process()
        if not busy:
            time.sleep(IDLE_SLEEP_S)
    # Drain what's left so a clean shutdown doesn't lose the tail.
    for ch in channels:
        while ch.process():
            pass
