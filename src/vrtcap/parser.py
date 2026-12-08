"""Parser stage: raw rings -> parsed per-channel history.

Every packet is parsed as it arrives: the VITA 49.2 header and trailer are
decoded, the payload is converted from wire byte order into the channel's
int16 history (I/Q pairs, or single values for real data), and packet-count
discontinuities are flagged. One parser process can serve several ports
(``ports_per_parser``); each port's history is written by exactly one parser.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .history import FLAG_SEQ_GAP, H_NOT_SIGNAL, H_PARSE_ERRORS, H_SEQ_GAPS, HistoryStore
from .shm_ring import RawRing
from .vita49 import (
    VITA_STANDARD,
    HeaderFormat,
    NotSignalPacket,
    Vita49Error,
    parse_signal_header,
)

log = logging.getLogger(__name__)

BATCH = 512
IDLE_SLEEP_S = 0.0005


@dataclass
class ChannelParser:
    ring: RawRing
    store: HistoryStore
    payload_dtype: str
    swap_iq: bool = False
    header_format: HeaderFormat = VITA_STANDARD
    last_count: int = -1
    _hinted: bool = field(default=False, repr=False)

    def process(self, max_n: int = BATCH) -> int:
        ring, store, fmt = self.ring, self.store, self.header_format
        bits_per_sample = 16 * store.components
        n = ring.pending(max_n)
        for k in range(n):
            length, _port, rx_ns, view = ring.entry(k)
            try:
                h = parse_signal_header(view, length, fmt)
            except NotSignalPacket:
                # Context / extension packets land here until they are supported.
                store.bump(H_NOT_SIGNAL)
                continue
            except Vita49Error as e:
                store.bump(H_PARSE_ERRORS)
                log.debug("channel %d: %s", store.channel, e)
                if not self._hinted:
                    self._hint_byte_order(view, length)
                continue
            flags = 0
            if self.last_count >= 0 and h.packet_count != (self.last_count + 1) & 0xF:
                flags |= FLAG_SEQ_GAP
                store.bump(H_SEQ_GAPS)
            self.last_count = h.packet_count
            # Payloads are padded to whole 32-bit words; the class ID's pad bit
            # count (when present) says how much of the last word is padding.
            # This matters for real data with an odd number of samples.
            data_bits = h.payload_length * 8 - h.pad_bits
            store.append(
                view,
                h.payload_offset,
                max(0, data_bits) // bits_per_sample,
                self.payload_dtype,
                rx_ns=rx_ns,
                tsi=h.tsi,
                tsf=h.tsf,
                tsi_type=h.tsi_type,
                tsf_type=h.tsf_type,
                stream_id=h.stream_id,
                pkt_count=h.packet_count,
                flags=flags,
                swap_iq=self.swap_iq,
            )
        if n:
            ring.release(n)
        return n

    def _hint_byte_order(self, view, length: int) -> None:
        """Once per channel: if a packet that failed to parse parses with the
        other header byte order, say which setting is probably wrong."""
        self._hinted = True
        cur = self.header_format
        other = HeaderFormat("little" if cur.byte_order == "big" else "big", cur.msw_first)
        try:
            parse_signal_header(view, length, other)
        except NotSignalPacket:
            pass
        except Vita49Error:
            return
        log.warning(
            "channel %d (port %d): packets fail to parse as %s-endian but parse as "
            "%s-endian; set header_byte_order = %r",
            self.store.channel,
            self.store.port,
            cur.byte_order,
            other.byte_order,
            other.byte_order,
        )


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
