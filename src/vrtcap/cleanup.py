"""Find and remove shared memory left behind by vrtcap processes that died.

Every segment vrtcap creates is named ``<prefix>_<pid>_<kind>``: the
supervisor's raw rings (``raw3``) and history stores (``hist3``), and the
query server's per-request results (``res_<hex>``). A segment is *stale* when
the process whose PID is in its name is no longer running. Stale segments are
never reused by a new run (it uses its own PID), but they keep holding RAM in
/dev/shm until they are removed or the machine reboots.

Removing a segment only deletes its name: any process that still has it
mapped keeps a valid mapping until it closes it, so this is safe even if a
client is in the middle of reading an orphaned result.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

SHM_DIR = "/dev/shm"


@dataclass
class Segment:
    name: str
    pid: int
    kind: str  # "raw", "hist" or "res"
    size: int  # bytes
    alive: bool  # owning process is still running


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, but belongs to another user
        return True
    return True


def find_segments(prefix: str = "vrtcap", shm_dir: str = SHM_DIR) -> list[Segment]:
    """vrtcap segments in ``shm_dir`` (Linux exposes POSIX shared memory there)."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_(raw|hist|res)(?:\d+|_[0-9a-f]+)$")
    found = []
    try:
        names = sorted(os.listdir(shm_dir))
    except FileNotFoundError:
        return []
    for name in names:
        m = pattern.match(name)
        if not m:
            continue
        try:
            size = os.stat(os.path.join(shm_dir, name)).st_size
        except FileNotFoundError:  # removed while we were looking
            continue
        pid = int(m.group(1))
        found.append(Segment(name, pid, m.group(2), size, pid_alive(pid)))
    return found


def stale_segments(prefix: str = "vrtcap", shm_dir: str = SHM_DIR) -> list[Segment]:
    return [s for s in find_segments(prefix, shm_dir) if not s.alive]


def remove_segments(segments: list[Segment], shm_dir: str = SHM_DIR) -> list[Segment]:
    """Unlink ``segments``; returns the ones actually removed."""
    removed = []
    for seg in segments:
        try:
            os.unlink(os.path.join(shm_dir, seg.name))
        except FileNotFoundError:
            continue
        removed.append(seg)
    return removed
