import numpy as np

from sar.mix import FrameReader, apply_effects, make_effects_chain, mix_readers


def test_frame_reader_rechunks_blocks_exactly():
    blocks = [np.full((n, 2), i, dtype=np.float32) for i, n in enumerate([2, 3, 1])]
    reader = FrameReader(blocks, channels=2)

    assert reader.read(4).shape == (4, 2)
    assert reader.read(4).shape == (2, 2)
    assert reader.read(4).shape == (0, 2)


def test_mix_sums_with_gains_and_pads_shorter_track():
    a = FrameReader([np.ones((5, 2), dtype=np.float32)], channels=2)
    b = FrameReader([np.ones((3, 2), dtype=np.float32)], channels=2)

    out = np.concatenate(list(mix_readers([a, b], [0.0, -20.0], channels=2, chunk_frames=4)))

    assert out.shape == (5, 2)
    assert np.allclose(out[:3], 1.1, atol=1e-5)
    assert np.allclose(out[3:], 1.0, atol=1e-5)


def test_mix_of_empty_readers_yields_nothing():
    readers = [FrameReader([], channels=2)]

    assert list(mix_readers(readers, [0.0], channels=2, chunk_frames=4)) == []


def test_effects_chain_preserves_shape_and_dtype():
    block = np.zeros((1024, 2), dtype=np.float32)
    block[100:200] = 0.5

    out = apply_effects(make_effects_chain(), block, 44100)

    assert out.shape == (1024, 2)
    assert out.dtype == np.float32
