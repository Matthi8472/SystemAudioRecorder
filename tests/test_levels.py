import numpy as np
import pytest

from sar.levels import SILENCE_DB, measure, to_db


def test_sine_rms_and_peak_per_channel():
    t = np.arange(48000) / 48000
    left = np.sin(2 * np.pi * 1000 * t)
    right = 0.5 * left
    block = np.stack([left, right], axis=1).astype(np.float32)

    levels = measure(block)

    assert levels.peak[0] == pytest.approx(1.0, abs=1e-3)
    assert levels.peak[1] == pytest.approx(0.5, abs=1e-3)
    assert levels.rms[0] == pytest.approx(1 / np.sqrt(2), abs=1e-3)
    assert levels.rms[1] == pytest.approx(0.5 / np.sqrt(2), abs=1e-3)


def test_empty_block_is_silent():
    levels = measure(np.zeros((0, 2), dtype=np.float32))

    assert levels.rms == (0.0, 0.0)
    assert levels.peak == (0.0, 0.0)


def test_scaled_applies_gain_in_db():
    block = np.full((100, 2), 0.25, dtype=np.float32)

    levels = measure(block).scaled(-6.0206)

    assert levels.peak[0] == pytest.approx(0.125, rel=1e-3)
    assert levels.rms[1] == pytest.approx(0.125, rel=1e-3)


def test_to_db_floors_silence():
    assert to_db(0.0) == SILENCE_DB
    assert to_db(1e-30) == SILENCE_DB
    assert to_db(1.0) == pytest.approx(0.0)
    assert to_db(0.1) == pytest.approx(-20.0)
