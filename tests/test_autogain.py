import numpy as np

from sar.autogain import AutoGain

RATE = 48000
CEILING = 10 ** (-0.3 / 20)


def _run(gain: AutoGain, x: np.ndarray, block_sizes: list[int]) -> np.ndarray:
    outs = []
    pos = 0
    sizes = iter(block_sizes * (len(x) // sum(block_sizes) + 2))
    while pos < len(x):
        n = min(next(sizes), len(x) - pos)
        outs.append(gain.process(x[pos : pos + n]))
        pos += n
    outs.append(gain.flush())
    return np.concatenate(outs)


def _sine(seconds: float, amplitude: float, freq: float = 440.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return np.stack([amplitude * np.sin(2 * np.pi * freq * t)] * 2, axis=1).astype(np.float32)


def test_minus_40_dbfs_tone_is_raised_to_about_minus_1_dbfs():
    x = _sine(4.0, 0.01)
    gain = AutoGain(RATE, 2, enabled=True)

    out = _run(gain, x, [960])

    tail = out[-RATE:]
    peak_db = 20 * np.log10(np.abs(tail).max())
    assert abs(peak_db - (-1.0)) < 0.5
    assert gain.gain_db > 30


def test_no_sample_exceeds_the_ceiling_on_quiet_to_full_scale_jump():
    quiet = _sine(3.0, 0.01)
    loud = _sine(1.0, 1.0, freq=1000.0)
    x = np.concatenate([quiet, loud])
    gain = AutoGain(RATE, 2, enabled=True)

    out = _run(gain, x, [137, 960, 1, 2049, 480])

    assert np.abs(out).max() <= CEILING + 1e-6
    assert np.abs(out[len(quiet) + gain.latency_frames :]).max() > 0.9 * CEILING


def test_no_sample_exceeds_the_ceiling_with_odd_block_sizes():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((RATE, 2)) * 0.5).astype(np.float32)
    x[RATE // 2 :] *= 0.01
    gain = AutoGain(RATE, 2, enabled=True)

    out = _run(gain, x, [1, 7, 241, 960, 333])

    assert np.abs(out).max() <= CEILING + 1e-6


def test_noise_below_the_gate_is_not_boosted():
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((RATE * 3, 2)) * 1e-4).astype(np.float32)
    gain = AutoGain(RATE, 2, enabled=True)

    out = _run(gain, x, [960])

    assert gain.gain_db == 0.0
    assert np.array_equal(out[gain.latency_frames :], x)


def test_disabled_is_bit_exact_after_latency():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((RATE, 2)) * 2.0).astype(np.float32)
    gain = AutoGain(RATE, 2, enabled=False)

    out = _run(gain, x, [1, 333, 960, 4096])

    assert np.array_equal(out[gain.latency_frames :], x)
    assert gain.gain_db == 0.0


def test_output_length_is_input_plus_latency_and_flush_returns_latency():
    x = _sine(0.5, 0.2)
    gain = AutoGain(RATE, 2, enabled=True)
    head = []
    for start in range(0, len(x), 777):
        head.append(gain.process(x[start : start + 777]))
    tail = gain.flush()

    assert len(tail) == gain.latency_frames
    assert sum(len(b) for b in head) + len(tail) == len(x) + gain.latency_frames
    assert np.all(np.concatenate(head)[: gain.latency_frames] == 0)


def test_process_returns_same_shape_as_input():
    gain = AutoGain(44100, 2, enabled=True)
    for n in (1, 19, 220, 4411):
        block = np.full((n, 2), 0.1, dtype=np.float32)
        assert gain.process(block).shape == (n, 2)
