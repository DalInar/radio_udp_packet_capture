import struct

import pytest

from vrtcap.vita49 import (
    TSF_REAL_TIME,
    TSI_UTC,
    HeaderFormat,
    NotSignalPacket,
    Vita49Error,
    build_signal_packet,
    class_id_word,
    parse_signal_header,
)


def test_roundtrip_all_fields():
    payload = bytes(range(16)) * 4
    pkt = build_signal_packet(
        payload,
        stream_id=0xDEADBEEF,
        packet_count=13,
        tsi_type=TSI_UTC,
        tsi=1_700_000_000,
        tsf_type=TSF_REAL_TIME,
        tsf=123_456_789_012,
        class_id=0x0012_3456_0001_0002,
        trailer=0x4000_0000,
        not_v49_0=True,
    )
    h = parse_signal_header(pkt)
    assert h.packet_type == 1
    assert h.stream_id == 0xDEADBEEF
    assert h.packet_count == 13
    assert h.tsi == 1_700_000_000 and h.tsi_type == TSI_UTC
    assert h.tsf == 123_456_789_012 and h.tsf_type == TSF_REAL_TIME
    assert h.class_id == 0x0012_3456_0001_0002
    assert h.trailer == 0x4000_0000
    assert h.not_v49_0 and not h.spectrum
    assert h.packet_size_bytes == len(pkt)
    assert pkt[h.payload_offset : h.payload_offset + h.payload_length] == payload


def test_minimal_packet():
    pkt = build_signal_packet(b"\x00\x01\x00\x02")
    h = parse_signal_header(pkt)
    assert h.packet_type == 0 and h.stream_id == 0 and h.class_id is None
    assert h.payload_offset == 4 and h.payload_length == 4


def test_length_from_buffer_with_slack():
    pkt = build_signal_packet(b"\x00" * 8, stream_id=1)
    buf = bytearray(pkt + b"\xff" * 100)
    h = parse_signal_header(memoryview(buf), len(pkt))
    assert h.payload_length == 8


def test_rejects_context_packet():
    pkt = bytearray(build_signal_packet(b"\x00" * 8, stream_id=1))
    pkt[0] = (4 << 4) | (pkt[0] & 0x0F)
    with pytest.raises(Vita49Error, match="not a signal"):
        parse_signal_header(pkt)


def test_rejects_truncated():
    pkt = build_signal_packet(b"\x00" * 64, stream_id=1)
    with pytest.raises(Vita49Error):
        parse_signal_header(pkt, len(pkt) - 4)


FORMATS = [
    HeaderFormat("big", True),  # VITA 49 standard
    HeaderFormat("little", True),  # each 32-bit word byte-swapped
    HeaderFormat("little", False),  # true little-endian 64-bit fields
    HeaderFormat("big", False),
]


@pytest.mark.parametrize("fmt", FORMATS, ids=str)
def test_roundtrip_each_header_format(fmt):
    payload = bytes(range(32))
    pkt = build_signal_packet(
        payload,
        stream_id=0x01020304,
        packet_count=5,
        tsi_type=TSI_UTC,
        tsi=1_700_000_000,
        tsf_type=TSF_REAL_TIME,
        tsf=0x0000_00E8_D4A5_0FFF,
        class_id=0x00AB_CDEF_1234_5678,
        trailer=0x8000_0001,
        fmt=fmt,
    )
    h = parse_signal_header(pkt, fmt=fmt)
    assert (h.stream_id, h.tsi, h.tsf) == (0x01020304, 1_700_000_000, 0x0000_00E8_D4A5_0FFF)
    assert (h.class_id, h.trailer, h.packet_count) == (0x00AB_CDEF_1234_5678, 0x8000_0001, 5)
    assert pkt[h.payload_offset : h.payload_offset + h.payload_length] == payload


def test_little_endian_wire_layout():
    """Pin down exactly what each format puts on the wire."""
    kw = dict(stream_id=0x11223344, tsf_type=TSF_REAL_TIME, tsf=0x0102030405060708)
    be = build_signal_packet(b"", **kw)
    le = build_signal_packet(b"", fmt=HeaderFormat("little", True), **kw)
    le64 = build_signal_packet(b"", fmt=HeaderFormat("little", False), **kw)
    assert be[4:8] == bytes.fromhex("11223344")
    assert le[4:8] == bytes.fromhex("44332211")
    assert be[8:16] == bytes.fromhex("0102030405060708")
    assert le[8:16] == bytes.fromhex("0403020108070605")  # MS word first, each word swapped
    assert le64[8:16] == bytes.fromhex("0807060504030201")  # plain little-endian u64
    # Every 32-bit word of the "little" packet is the big-endian word reversed.
    assert all(le[i : i + 4] == be[i : i + 4][::-1] for i in range(0, len(be), 4))


@pytest.mark.parametrize("count", range(16))
def test_wrong_byte_order_is_rejected(count):
    """A timestamped jumbo packet read with the wrong byte order is always rejected:
    the TSI/TSF bits land in the size field and claim >= 16 KB."""
    for wire, assumed in (("little", "big"), ("big", "little")):
        pkt = build_signal_packet(
            b"\x00" * 8800,
            stream_id=1,
            packet_count=count,
            tsi_type=TSI_UTC,
            tsi=1,
            tsf_type=TSF_REAL_TIME,
            tsf=1,
            fmt=HeaderFormat(wire),
        )
        with pytest.raises(Vita49Error):
            parse_signal_header(pkt, fmt=HeaderFormat(assumed))


def test_context_packet_is_not_signal_in_either_order():
    for fmt in (HeaderFormat("big"), HeaderFormat("little")):
        pkt = bytearray(build_signal_packet(b"\x00" * 8, stream_id=1, fmt=fmt))
        hdr = struct.unpack_from(">I" if fmt.byte_order == "big" else "<I", pkt)[0]
        struct.pack_into(
            ">I" if fmt.byte_order == "big" else "<I", pkt, 0, (hdr & 0x0FFFFFFF) | (4 << 28)
        )
        with pytest.raises(NotSignalPacket):
            parse_signal_header(pkt, fmt=fmt)


def test_pad_bits_from_class_id():
    cid = class_id_word(oui=0x123456, info_class=7, packet_class=9, pad_bits=16)
    assert cid == (16 << 59) | (0x123456 << 32) | (7 << 16) | 9
    for fmt in (HeaderFormat("big"), HeaderFormat("little", False)):
        h = parse_signal_header(build_signal_packet(b"\x00" * 8, class_id=cid, fmt=fmt), fmt=fmt)
        assert h.pad_bits == 16 and h.class_id == cid
    assert parse_signal_header(build_signal_packet(b"\x00" * 8)).pad_bits == 0
