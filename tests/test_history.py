import numpy as np

from vrtcap.history import HistoryStore


def _append(store, k, n=4):
    iq = (np.arange(2 * n) + k).astype(">i2").tobytes()
    return store.append(
        iq,
        0,
        n,
        ">i2",
        rx_ns=k,
        tsi=100,
        tsf=k,
        tsi_type=1,
        tsf_type=2,
        stream_id=7,
        pkt_count=k & 0xF,
    )


def test_append_snapshot_and_wrap(shm_name):
    store = HistoryStore.create(shm_name, capacity=8, max_samples=4, channel=3, port=5000)
    reader = HistoryStore.attach(shm_name)
    try:
        for k in range(20):
            assert _append(store, k) == k
        rows = reader.snapshot_index(margin=1)
        assert list(rows["seq"]) == list(range(13, 20))
        assert reader.channel == 3 and reader.port == 5000
        for r in rows:
            slot = int(r["seq"]) % reader.capacity
            expected = (np.arange(8) + int(r["seq"])).reshape(4, 2)
            assert np.array_equal(reader.samples[slot], expected)
    finally:
        reader.close()
        store.close()


def test_truncation(shm_name):
    store = HistoryStore.create(shm_name, capacity=4, max_samples=2, channel=0, port=1)
    try:
        _append(store, 0, n=4)
        rows = store.snapshot_index(margin=1)
        assert rows["n_samples"][0] == 2 and rows["flags"][0] & 2
    finally:
        store.close()


def test_real_store(shm_name):
    store = HistoryStore.create(
        shm_name, capacity=4, max_samples=6, channel=0, port=1, components=1
    )
    reader = HistoryStore.attach(shm_name)
    try:
        assert reader.components == 1 and reader.samples.shape == (4, 6, 1)
        assert HistoryStore.nbytes(4, 6, 1) < HistoryStore.nbytes(4, 6, 2)
        vals = np.array([1, -2, 3, -4, 5], dtype=">i2")
        store.append(
            vals.tobytes(),
            0,
            5,
            ">i2",
            rx_ns=0,
            tsi=0,
            tsf=0,
            tsi_type=0,
            tsf_type=0,
            stream_id=0,
            pkt_count=0,
            swap_iq=True,
        )  # ignored: real
        assert reader.samples[0, :5, 0].tolist() == [1, -2, 3, -4, 5]
    finally:
        reader.close()
        store.close()
