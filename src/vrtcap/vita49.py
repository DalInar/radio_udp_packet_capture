"""VITA 49.2 signal data packet header parsing and building.

Only signal data packets (packet types 0 and 1) are handled for now. Context
packets (types 4/5) are rejected with :class:`Vita49Error` so the parser can
count and skip them; support can be added here later without touching the
capture or query layers.

Header word layout (VITA 49.2, signal data)::

    31..28  packet type (0 = signal data w/o stream ID, 1 = with stream ID)
    27      C   class ID present
    26      T   trailer present
    25      Nd0 "not a V49.0 packet" (uses 49.2-only features)
    24      S   spectrum (1) or time (0) data
    23..22  TSI integer timestamp type
    21..20  TSF fractional timestamp type
    19..16  packet count (mod 16)
    15..0   packet size in 32-bit words, including header and trailer

All fields on the wire are big-endian (network byte order).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

PKT_TYPE_SIGNAL = 0
PKT_TYPE_SIGNAL_SID = 1

TSI_NONE, TSI_UTC, TSI_GPS, TSI_OTHER = 0, 1, 2, 3
TSF_NONE, TSF_SAMPLE_COUNT, TSF_REAL_TIME, TSF_FREE_RUNNING = 0, 1, 2, 3

_U32 = struct.Struct(">I")
_U64 = struct.Struct(">Q")


class Vita49Error(ValueError):
    """Raised for packets that are malformed or not signal data packets."""


@dataclass(slots=True)
class SignalHeader:
    packet_type: int
    has_class_id: bool
    has_trailer: bool
    not_v49_0: bool
    spectrum: bool
    tsi_type: int
    tsf_type: int
    packet_count: int
    packet_size_bytes: int
    stream_id: int  # 0 when the packet carries no stream ID
    class_id: int | None
    tsi: int
    tsf: int
    payload_offset: int
    payload_length: int
    trailer: int | None


def parse_signal_header(buf, length: int | None = None) -> SignalHeader:
    """Parse the header (and trailer) of a signal data packet in ``buf``.

    ``length`` is the number of valid bytes received; it defaults to ``len(buf)``.
    The payload is not copied: use ``payload_offset``/``payload_length``.
    """
    if length is None:
        length = len(buf)
    if length < 4:
        raise Vita49Error(f"packet too short ({length} bytes)")
    (w0,) = _U32.unpack_from(buf, 0)
    ptype = w0 >> 28
    if ptype > PKT_TYPE_SIGNAL_SID:
        raise Vita49Error(f"not a signal data packet (type {ptype})")
    size_bytes = (w0 & 0xFFFF) * 4
    if size_bytes == 0 or size_bytes > length:
        raise Vita49Error(f"header packet size {size_bytes} B but {length} B received")

    off = 4
    stream_id = 0
    if ptype == PKT_TYPE_SIGNAL_SID:
        (stream_id,) = _U32.unpack_from(buf, off)
        off += 4
    has_class = bool(w0 & (1 << 27))
    class_id = None
    if has_class:
        (class_id,) = _U64.unpack_from(buf, off)
        off += 8
    tsi_type = (w0 >> 22) & 0x3
    tsf_type = (w0 >> 20) & 0x3
    tsi = 0
    if tsi_type:
        (tsi,) = _U32.unpack_from(buf, off)
        off += 4
    tsf = 0
    if tsf_type:
        (tsf,) = _U64.unpack_from(buf, off)
        off += 8

    end = size_bytes
    has_trailer = bool(w0 & (1 << 26))
    trailer = None
    if has_trailer:
        end -= 4
        if end < off:
            raise Vita49Error("packet too short for trailer")
        (trailer,) = _U32.unpack_from(buf, end)
    if end < off:
        raise Vita49Error("packet size smaller than its header")

    return SignalHeader(
        packet_type=ptype,
        has_class_id=has_class,
        has_trailer=has_trailer,
        not_v49_0=bool(w0 & (1 << 25)),
        spectrum=bool(w0 & (1 << 24)),
        tsi_type=tsi_type,
        tsf_type=tsf_type,
        packet_count=(w0 >> 16) & 0xF,
        packet_size_bytes=size_bytes,
        stream_id=stream_id,
        class_id=class_id,
        tsi=tsi,
        tsf=tsf,
        payload_offset=off,
        payload_length=end - off,
        trailer=trailer,
    )


def build_signal_packet(
    payload: bytes,
    *,
    stream_id: int | None = None,
    packet_count: int = 0,
    tsi_type: int = TSI_NONE,
    tsi: int = 0,
    tsf_type: int = TSF_NONE,
    tsf: int = 0,
    class_id: int | None = None,
    trailer: int | None = None,
    not_v49_0: bool = False,
    spectrum: bool = False,
) -> bytes:
    """Build a signal data packet. ``payload`` must be a multiple of 4 bytes."""
    if len(payload) % 4:
        raise ValueError("payload length must be a multiple of 4 bytes")
    parts: list[bytes] = []
    if stream_id is not None:
        parts.append(_U32.pack(stream_id))
    if class_id is not None:
        parts.append(_U64.pack(class_id))
    if tsi_type:
        parts.append(_U32.pack(tsi))
    if tsf_type:
        parts.append(_U64.pack(tsf))
    parts.append(payload)
    if trailer is not None:
        parts.append(_U32.pack(trailer))
    body = b"".join(parts)
    size_words = 1 + len(body) // 4
    if size_words > 0xFFFF:
        raise ValueError("packet too large")
    w0 = (
        ((PKT_TYPE_SIGNAL_SID if stream_id is not None else PKT_TYPE_SIGNAL) << 28)
        | ((class_id is not None) << 27)
        | ((trailer is not None) << 26)
        | (not_v49_0 << 25)
        | (spectrum << 24)
        | ((tsi_type & 3) << 22)
        | ((tsf_type & 3) << 20)
        | ((packet_count & 0xF) << 16)
        | size_words
    )
    return _U32.pack(w0) + body
