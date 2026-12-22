import os
from pathlib import Path

import numpy as np

from sar.estimate import estimate_bytes, format_size
from sar.mp3 import Mp3Writer
from sar.wavio import WavWriter

RATE = 48000


def test_wav_estimate_matches_written_file_exactly(tmp_path):
    path = tmp_path / "out.wav"
    writer = WavWriter(path, 2, RATE, bit_depth=24)
    writer.write(np.zeros((RATE * 2, 2), dtype=np.float32))
    writer.close()

    assert estimate_bytes("wav", RATE, 24, 2.0) == os.path.getsize(path)


def test_mp3_estimate_is_within_two_percent_of_written_file(tmp_path):
    path = tmp_path / "out.mp3"
    t = np.arange(RATE * 5) / RATE
    tone = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32)
    writer = Mp3Writer(path, 2, RATE)
    writer.write(tone)
    writer.close()

    estimate = estimate_bytes("mp3", RATE, 16, 5.0)
    assert abs(estimate - os.path.getsize(path)) / os.path.getsize(path) < 0.02


def test_mp3_estimate_ignores_bit_depth():
    assert estimate_bytes("mp3", RATE, 16, 10) == estimate_bytes("mp3", RATE, 24, 10)


def test_unknown_format_is_rejected():
    try:
        estimate_bytes("ogg", RATE, 16, 1)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_format_size_units():
    assert format_size(512) == "512 B"
    assert format_size(12 * 1024 * 1024 + 300 * 1024) == "12.3 MB"
    assert format_size(2 * 1024**3) == "2.0 GB"
