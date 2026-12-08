# radio_udp_packet_capture (`vrtcap`)

Multi-process capture of VITA 49.2 signal data packets arriving on several UDP
ports (one per radio channel), with a rolling in-memory history and an API for
pulling the last *N* seconds of samples, time-aligned across channels.

Target load: 8 ports × 10,000 jumbo packets/s (~720 MB/s, ~5.8 Gb/s).

## Architecture

```
          NIC
           │  UDP, one port per channel
 ┌─────────▼─────────┐
 │ receiver procs    │  pluggable backend: "socket" today; io_uring / AF_XDP later
 │ (1 per port)      │  recv_into() straight into shared memory, stamps host rx time
 └─────────┬─────────┘
           │  RawRing per port: SPSC ring of raw datagrams (shared memory)   <-- backend contract
 ┌─────────▼─────────┐
 │ parser procs      │  parses every VITA 49.2 header/trailer on arrival,
 │ (1 per 4 ports)   │  converts payload to int16 I/Q, flags packet-count gaps
 └─────────┬─────────┘
           │  HistoryStore per channel: index + samples (shared memory, rolling)
 ┌─────────▼─────────┐
 │ query server proc │  aligns channels on a common sample grid from VITA timestamps
 └─────────┬─────────┘
           │  Unix socket (JSON control) + shared-memory result (zero-copy bulk data)
      user application  (vrtcap.query.VrtCapClient)
```

* **Processes, not threads**, so the stages don't share Python's GIL.
* **No pickling or queues on the data path.** Every hand-off is a shared-memory
  ring with one writer and one reader, so no locks are needed.
* **The receiver is swappable.** Receivers write datagrams into the `RawRing`
  (`src/vrtcap/shm_ring.py`) and nothing else; the parser and query layers only
  see the ring. Add a backend by subclassing `vrtcap.receivers.Receiver` and
  decorating it with `@register`.
* **Parsing happens on arrival.** Every packet's header is decoded and its
  payload converted into the channel's history as it comes in.
* **Queries are time-aligned.** "The last 2 seconds" ends at the latest
  instant that *all* requested channels have data for. Every packet is placed
  at `round((t_packet - t_start) * fs)` on a shared sample grid, so sample *k*
  is the same instant on every channel, even though packet boundaries differ
  between ports. Missing data (dropped packets, or history overwritten during
  the copy) is zero-filled and reported per channel in `meta.gaps`.

## Quick start

```bash
uv sync                                  # create .venv with dependencies
uv run pytest                            # unit + multi-process end-to-end tests

# Full pipeline with generated packets, no network needed:
uv run vrtcap run -c config/synthetic.toml

# ...or the real socket path, fed by the UDP simulator (two terminals):
uv run vrtcap run                         # defaults: ports 50000-50007
uv run vrtcap sim                         # 8 x 10k packets/s to 127.0.0.1

# Query from another terminal:
uv run vrtcap status
uv run vrtcap get -s 2 -o last2s.npz
```

From Python:

```python
from vrtcap.query import VrtCapClient

with VrtCapClient("/tmp/vrtcap.sock") as client:
    with client.get_last(2.0) as cap:  # or channels=[0, 3]
        cap.samples  # int16, zero-copy view: (channels, samples, 2) complex I/Q,
        #              or (channels, samples) for real data
        cap.is_complex  # which of the two you got
        x = cap.values(0)  # copy of the first returned channel:
        #                    complex64 (complex data) or float32 (real data)
        cap.meta.sample_rate_hz, cap.meta.start_s, cap.meta.start_frac_ps
        cap.meta.gaps  # per channel: [(start, stop), ...] zero-filled ranges
```

`cap.samples` maps the server's result buffer directly and is only valid
inside the `with` block. Use `.copy()` or `.values()` to keep data beyond that.
`cap.iq()` also returns complex64, but raises `TypeError` on a real capture,
so code that expects I/Q fails loudly instead of misreading real data.

## Configuration

See `config/example.toml`. The key settings:

| key | default | notes |
|---|---|---|
| `ports` | 50000–50007 | channel index = position in this list |
| `receiver` | `socket` | or `synthetic` |
| `ports_per_receiver` / `ports_per_parser` | 1 / 4 | → 8 receiver + 2 parser processes |
| `history_seconds` | 4.0 | ~360 MB per channel per second at 9 KB packets |
| `header_byte_order` | `big` | `little` for radios that send header words little-endian |
| `word64_order` | `msw_first` | order of the two 32-bit words in TSF / class ID |
| `payload_format` | `int16_iq_be` | complex: `int16_iq_be`, `int16_iq_le`, `int16_qi_le`, `int16_qi_be`; real: `int16_real_be`, `int16_real_le` |
| `sample_rate_hz` | estimated | set it explicitly once known (required for sample-count TSF) |

### Byte order

The VITA 49 standard sends everything big-endian. A radio that claims to be
"little-endian" can mean either of two things, and the difference matters:

* **Each 32-bit word byte-swapped** (typical of a little-endian CPU or FPGA
  writing whole words). Use `header_byte_order = "little"` and keep
  `word64_order = "msw_first"`. A 32-bit sample word holding I in its high
  half then arrives as Q first: `payload_format = "int16_qi_le"`.
* **True little-endian fields.** 64-bit timestamps arrive with the low word
  first (`word64_order = "lsw_first"`), and 16-bit samples arrive I first
  (`payload_format = "int16_iq_le"`).

How to tell which you have, with the radio streaming:

* **Header byte order.** If it's wrong, every packet is counted as a parse
  error, and the parser logs a warning naming the setting that would work.
* **Word order.** With real-time timestamps (TSF in picoseconds), `vrtcap
  status` should show `latest_tsf` below 10^12 and increasing by about
  `samples_per_packet / fs` × 10^12 per packet. Values near 2^32 × 10^12
  mean the word order is backwards.
* **I/Q order.** Feed in a tone above the centre frequency and check that it
  shows up at +f, not −f, in an FFT of `cap.iq(0)`. Swapping I and Q mirrors
  the spectrum.

### Real or complex samples

The sample format is global: every channel is real or every channel is
complex, set by `payload_format`. Real formats store one int16 per sample
instead of two, so a packet of the same size holds twice as many samples.
Memory per packet, and therefore per second of `history_seconds`, stays the
same. Each history store records its format in its header, and the query
server refuses to start if they disagree.

VITA 49 pads payloads to whole 32-bit words, so a real packet with an odd
number of samples ends with 16 bits of padding. The parser reads the pad bit
count from the packet's class ID when there is one. Without a class ID it
can't tell padding from data, and assumes there is no padding. If your radio
sends odd-length real packets *without* a class ID, every packet would gain
one bogus zero sample, which also skews the estimated sample rate. In that
case set `sample_rate_hz` explicitly and ask for a config override of the pad
size. Even sample counts, or packets with a class ID, are unaffected.

### Shared memory and `vrtcap cleanup`

History lives in `/dev/shm`, so make sure it is large enough. Docker's default
is only 64 MB (`--shm-size`).

A normal shutdown removes every segment. If the capture is killed hard
(`kill -9`, the out-of-memory killer), its segments can stay in `/dev/shm`,
holding RAM until reboot. A new run won't reuse them, but it warns at start-up
if it finds any. To free them:

```bash
uv run vrtcap cleanup --dry-run   # list vrtcap segments and whether their owner is alive
uv run vrtcap cleanup             # remove the ones whose owning process is gone
```

Segments are named `<shm_prefix>_<pid>_...`, and only those whose process
has exited are removed, so it's safe to run while a capture is running.

## Host tuning for the real radio

```bash
sudo sysctl -w net.core.rmem_max=268435456 net.core.rmem_default=67108864
sudo sysctl -w net.core.netdev_max_backlog=250000
sudo ip link set <nic> mtu 9000
sudo ethtool -G <nic> rx 4096        # bigger NIC ring, if supported
```

Also consider pinning receiver processes to the cores on the NIC's NUMA node,
and steering NIC interrupts (IRQ affinity) away from those cores. The receiver
logs a warning if `SO_RCVBUF` was capped by `rmem_max`. `vrtcap run` prints
per-port rates every `stats_interval_s` along with every loss counter:
**kernel drops** (socket buffer overflow, from `/proc/net/udp`), **ring drops**
(the parser fell behind), and **seq gaps** (VITA packet-count discontinuities:
loss on the wire or at the sender).

## Measured here

Measured on a 4-core cloud VM over loopback, with the simulator running on the
same cores:

* 8 × 10k packets/s sustained through socket receivers → parsers with 0 kernel
  drops, 0 ring drops and 0 sequence gaps; raw rings stay nearly empty.
* An aligned 1.9 s, 8-channel query (1.3 GB) out of 2 s of history returns in
  ~1 s with no gaps. All 8 channels come back sample-identical, even though the
  simulator offsets each channel's packet boundaries.

Real NIC traffic will behave differently, so watch the kernel-drop counter on
the target machine.

## Status and next steps

* Only signal data packets (types 0/1) are stored. Context packets are counted
  (`non_signal_packets`) and skipped; `vita49.py` is the place to add them.
  They could also provide the sample rate instead of estimating it.
* Payload samples are 16-bit, real or complex. Confirm the Quartz data packet
  format (real or complex, byte order, word order, packing) and set
  `header_byte_order`, `word64_order` and `payload_format` (see "Byte order"
  above). Once context packets are parsed, their payload-format field could
  set these automatically.
* If the socket receiver starts dropping packets, the next steps are
  `recvmmsg` through a small C extension, then io_uring or AF_XDP, each as a
  new receiver backend.
* The shared-memory rings rely on x86-64 store ordering. A native backend on
  ARM should use release/acquire atomics for the index updates.
