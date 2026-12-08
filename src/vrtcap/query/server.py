"""Query server: answers client requests from the shared-memory history.

Protocol: newline-delimited JSON over a Unix domain socket.

    -> {"cmd": "status"}
    <- {"ok": true, "status": {...}}

    -> {"cmd": "get_aligned", "seconds": 2.0, "channels": [0, 1, ...]}   # channels optional
    <- {"ok": true, "shm": "<name>", "shape": [n_ch, n, 2], "dtype": "int16", "meta": {...}}
    -> {"cmd": "ack"}          # client has mapped the result; server unlinks it

Bulk sample data never goes through the socket: the server writes the result
into a fresh shared-memory segment and the client maps it (zero copy). The
segment is unlinked as soon as the client acks (or disconnects, or times
out); the client's mapping stays valid until it closes it.
"""

from __future__ import annotations

import json
import logging
import os
import socketserver
import threading
import uuid
from multiprocessing import shared_memory

import numpy as np

from ..history import H_NOT_SIGNAL, H_PARSE_ERRORS, H_SEQ_GAPS, H_TRUNCATED, HistoryStore
from .engine import QueryEngine

log = logging.getLogger(__name__)

ACK_TIMEOUT_S = 30.0


class _Handler(socketserver.StreamRequestHandler):
    server: _Server

    def handle(self) -> None:
        for line in self.rfile:
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "get_aligned":
                    self._get_aligned(req)
                    continue
                if cmd == "status":
                    resp = {"ok": True, "status": self.server.query.status()}
                elif cmd == "ping":
                    resp = {"ok": True}
                else:
                    resp = {"ok": False, "error": f"unknown command {cmd!r}"}
            except Exception as e:  # report every failure to the client
                log.exception("request failed")
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self._send(resp)

    def _send(self, obj: dict) -> None:
        self.wfile.write(json.dumps(obj).encode() + b"\n")
        self.wfile.flush()

    def _get_aligned(self, req: dict) -> None:
        q = self.server.query
        try:
            plan = q.engine.plan_aligned(float(req["seconds"]), req.get("channels"))
        except Exception as e:
            self._send({"ok": False, "error": f"{type(e).__name__}: {e}"})
            return
        nbytes = max(1, int(np.prod(plan.shape)) * 2)
        # The PID in the name lets `vrtcap cleanup` spot results orphaned by a crash.
        name = f"{q.prefix}_{os.getpid()}_res_{uuid.uuid4().hex[:12]}"
        shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes, track=False)
        q._track_result(name)
        try:
            out = np.ndarray(plan.shape, dtype=np.int16, buffer=shm.buf)
            meta = q.engine.fill_aligned(plan, out)
            del out
            self._send(
                {
                    "ok": True,
                    "shm": name,
                    "shape": list(plan.shape),
                    "dtype": "int16",
                    "meta": meta.to_dict(),
                }
            )
            self.connection.settimeout(ACK_TIMEOUT_S)
            try:
                self.rfile.readline()  # the ack (content doesn't matter)
            except OSError:
                pass
            finally:
                self.connection.settimeout(None)
        finally:
            shm.close()
            q._release_result(name)


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    query: QueryServer


class QueryServer:
    def __init__(
        self,
        socket_path: str,
        store_names: dict[int, str],
        *,
        sample_rate_hz: float | None = None,
        prefix: str = "vrtcap",
        ports: dict[int, int] | None = None,
    ):
        self.socket_path = socket_path
        self.prefix = prefix
        # Result segments handed to clients but not yet unlinked. Handler threads
        # are daemons, so if the server shuts down right after a query, a handler
        # may never reach its own unlink; close() unlinks whatever is left here.
        self._results: set[str] = set()
        self._results_lock = threading.Lock()
        self.stores = {ch: HistoryStore.attach(n) for ch, n in store_names.items()}
        self.engine = QueryEngine(self.stores, sample_rate_hz)
        self.ports = ports or {}
        if os.path.exists(socket_path):
            os.unlink(socket_path)
        self._server = _Server(socket_path, _Handler)
        self._server.query = self

    def status(self) -> dict:
        chans = []
        for ch, s in sorted(self.stores.items()):
            rows = s.snapshot_index()
            info = {
                "channel": ch,
                "port": s.port,
                "packets": s.write_count,
                "seq_gaps": s.counter(H_SEQ_GAPS),
                "parse_errors": s.counter(H_PARSE_ERRORS),
                "non_signal_packets": s.counter(H_NOT_SIGNAL),
                "truncated": s.counter(H_TRUNCATED),
                "packets_in_history": int(len(rows)),
            }
            if len(rows):
                info["history_span_s"] = (int(rows["rx_ns"][-1]) - int(rows["rx_ns"][0])) / 1e9
                info["latest_tsi"] = int(rows["tsi"][-1])
                info["latest_tsf"] = int(rows["tsf"][-1])
                info["stream_id"] = int(rows["stream_id"][-1])
            chans.append(info)
        return {
            "channels": chans,
            "sample_rate_hz": self.engine.sample_rate_hz,
            "is_complex": self.engine.is_complex,
        }

    def serve(self, stop_event, ready_event=None) -> None:
        t = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        t.start()
        if ready_event is not None:
            ready_event.set()
        try:
            stop_event.wait()
        finally:
            self._server.shutdown()
            t.join()
            self.close()

    def _track_result(self, name: str) -> None:
        with self._results_lock:
            self._results.add(name)

    def _release_result(self, name: str) -> None:
        """Unlink a result segment, exactly once (handler and close() may race)."""
        with self._results_lock:
            if name not in self._results:
                return
            self._results.discard(name)
        try:
            os.unlink(f"/dev/shm/{name}")
        except FileNotFoundError:
            pass

    def close(self) -> None:
        self._server.server_close()
        for name in list(self._results):
            self._release_result(name)
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        for s in self.stores.values():
            s.close()
