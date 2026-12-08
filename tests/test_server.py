import os
from multiprocessing import shared_memory

from vrtcap.history import HistoryStore
from vrtcap.query.server import QueryServer


def test_close_unlinks_results_a_handler_never_released(tmp_path, shm_name):
    store = HistoryStore.create(f"{shm_name}_h0", 8, 8, 0, 1)
    server = QueryServer(str(tmp_path / "q.sock"), {0: store.name}, prefix=shm_name)
    name = f"{shm_name}_{os.getpid()}_res_abc123"
    shm = shared_memory.SharedMemory(name=name, create=True, size=4096, track=False)
    shm.close()
    try:
        server._track_result(name)  # as a handler would, before being cut off
        server.close()
        assert not os.path.exists(f"/dev/shm/{name}")
        assert not os.path.exists(tmp_path / "q.sock")
        server._release_result(name)  # a late handler finishing: no error, no double unlink
    finally:
        store.close()
        if os.path.exists(f"/dev/shm/{name}"):
            os.unlink(f"/dev/shm/{name}")
