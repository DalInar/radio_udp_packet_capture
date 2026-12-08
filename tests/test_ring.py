from vrtcap.shm_ring import RawRing


def test_produce_consume_wrap_and_drop(shm_name):
    ring = RawRing.create(shm_name, n_slots=4, slot_payload=64)
    consumer = RawRing.attach(shm_name)
    try:
        for rnd in range(3):  # wraps around several times
            for i in range(4):
                slot = ring.try_acquire()
                assert slot >= 0
                data = bytes([rnd * 10 + i]) * 8
                ring.payload_views[slot][:8] = data
                ring.commit(8, i, 1000 + i)
            assert ring.try_acquire() == -1  # full
            ring.count_drop()
            assert consumer.pending() == 4
            for k in range(4):
                length, port, rx, view = consumer.entry(k)
                assert (length, port, rx) == (8, k, 1000 + k)
                assert bytes(view[:8]) == bytes([rnd * 10 + k]) * 8
            consumer.release(4)
            assert consumer.pending() == 0
        assert consumer.drops == 3
        assert ring.write_index == 12 and ring.read_index == 12
    finally:
        consumer.close()
        ring.close()
