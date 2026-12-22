import struct

import numpy as np

from sar.wavio import WavWriter, append_info_tags, read_wav_blocks


def test_info_tags_keep_samples_readable_and_riff_size_valid(tmp_path):
    path = tmp_path / "out.wav"
    samples = np.linspace(-0.5, 0.5, 2000, dtype=np.float32).reshape(-1, 2)
    writer = WavWriter(path, 2, 48000, bit_depth=16)
    writer.write(samples)
    writer.close()

    append_info_tags(path, {b"INAM": "title", b"IART": "artist"})

    raw = path.read_bytes()
    assert b"LIST" in raw and b"INFO" in raw and b"INAM" in raw
    assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8
    read_back = np.concatenate(list(read_wav_blocks(path, 500)))
    assert read_back.shape == samples.shape
    assert np.allclose(read_back, samples, atol=1 / 32767)
