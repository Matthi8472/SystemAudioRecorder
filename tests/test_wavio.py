import wave

import numpy as np

from sar.wavio import WavWriter, read_wav_blocks


def _signal(frames: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.uniform(-0.9, 0.9, size=(frames, 2)).astype(np.float32)


def test_pcm16_round_trip(tmp_path):
    path = tmp_path / "t16.wav"
    data = _signal(10000)
    writer = WavWriter(path, 2, 44100, bit_depth=16)
    writer.write(data)
    writer.close()

    back = np.concatenate(list(read_wav_blocks(path, 3000)))

    assert back.shape == data.shape
    assert np.max(np.abs(back - data)) <= 1 / 32767 + 1e-7


def test_pcm24_writes_three_byte_samples(tmp_path):
    path = tmp_path / "t24.wav"
    data = _signal(5000)
    writer = WavWriter(path, 2, 48000, bit_depth=24)
    writer.write(data)
    writer.close()

    with wave.open(str(path), "rb") as wav:
        assert wav.getsampwidth() == 3
        assert wav.getframerate() == 48000
        assert wav.getnframes() == 5000
        raw = np.frombuffer(wav.readframes(5000), dtype=np.uint8).reshape(-1, 3)
    values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
    values = np.where(values >= 2**23, values - 2**24, values).reshape(-1, 2)

    assert np.max(np.abs(values / 8388607 - data)) <= 1 / 8388607 + 1e-7


def test_read_blocks_respects_block_size(tmp_path):
    path = tmp_path / "blocks.wav"
    writer = WavWriter(path, 2, 44100)
    writer.write(_signal(2500))
    writer.close()

    sizes = [len(b) for b in read_wav_blocks(path, 1000)]

    assert sizes == [1000, 1000, 500]
