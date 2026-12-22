import numpy as np

from sar.timing import fit_clock

NOMINAL = 44100
BLOCK = 8820


def make_timeline(true_rate: float, start: float, seconds: float, jitter: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    blocks = int(seconds * NOMINAL / BLOCK)
    timeline = []
    for n in range(1, blocks + 1):
        frames = n * BLOCK
        arrived = start + frames / true_rate + rng.normal(0.0, jitter)
        timeline.append((frames, arrived))
    return timeline


def test_recovers_drift_and_start_time():
    true_rate = NOMINAL * (1 + 50e-6)
    timeline = make_timeline(true_rate, start=1000.0, seconds=600, jitter=0.001)

    fit = fit_clock(timeline, NOMINAL)

    assert fit.reliable
    assert abs(fit.rate - true_rate) / true_rate < 1e-5
    assert abs(fit.start - 1000.0) < 0.005


def test_single_block_falls_back_to_nominal_rate():
    fit = fit_clock([(BLOCK, 50.0)], NOMINAL)

    assert not fit.reliable
    assert fit.rate == NOMINAL
    assert abs(fit.start - (50.0 - BLOCK / NOMINAL)) < 1e-9


def test_implausible_rate_falls_back_to_nominal():
    timeline = make_timeline(NOMINAL * 1.5, start=0.0, seconds=10)

    fit = fit_clock(timeline, NOMINAL)

    assert not fit.reliable
    assert fit.rate == NOMINAL


def test_empty_timeline_is_rejected():
    try:
        fit_clock([], NOMINAL)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
