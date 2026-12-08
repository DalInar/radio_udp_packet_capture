import os
import subprocess
import sys
from multiprocessing import shared_memory

from vrtcap.cleanup import find_segments, remove_segments, stale_segments


def dead_pid():
    p = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(p.stdout)


def make(name, size=4096):
    shm = shared_memory.SharedMemory(name=name, create=True, size=size, track=False)
    shm.close()
    return name


def test_finds_and_removes_only_stale_segments(shm_name):
    prefix = shm_name  # unique per test, so real vrtcap segments are never touched
    gone = dead_pid()
    me = os.getpid()
    stale = [
        make(f"{prefix}_{gone}_raw0"),
        make(f"{prefix}_{gone}_hist12"),
        make(f"{prefix}_{gone}_res_0123abcd"),
    ]
    live = [make(f"{prefix}_{me}_hist0")]
    unrelated = [make(f"{prefix}_{gone}_something"), make(f"{prefix}x_{gone}_raw0")]
    try:
        found = {s.name: s for s in find_segments(prefix)}
        assert set(found) == set(stale + live)
        assert found[f"{prefix}_{gone}_hist12"].kind == "hist"
        assert found[f"{prefix}_{me}_hist0"].alive and found[stale[0]].size >= 4096
        assert {s.name for s in stale_segments(prefix)} == set(stale)

        removed = remove_segments(stale_segments(prefix))
        assert {s.name for s in removed} == set(stale)
        assert [s.name for s in find_segments(prefix)] == live
        assert remove_segments(removed) == []  # already gone: no error
    finally:
        for name in stale + live + unrelated:
            try:
                os.unlink(f"/dev/shm/{name}")
            except FileNotFoundError:
                pass


def test_cli_dry_run_then_remove(shm_name, capsys):
    from vrtcap.cli import main

    name = make(f"{shm_name}_{dead_pid()}_raw3")
    try:
        assert main(["cleanup", "--prefix", shm_name, "--dry-run"]) == 0
        assert "1 stale segment" in capsys.readouterr().out
        assert os.path.exists(f"/dev/shm/{name}")
        assert main(["cleanup", "--prefix", shm_name]) == 0
        assert "removed 1 stale segment" in capsys.readouterr().out
        assert not os.path.exists(f"/dev/shm/{name}")
    finally:
        if os.path.exists(f"/dev/shm/{name}"):
            os.unlink(f"/dev/shm/{name}")
