import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

MAX_RELATIVE_RATE_ERROR = 0.01


@dataclass(frozen=True)
class ClockFit:
    rate: float
    start: float
    reliable: bool


def fit_clock(timeline: Sequence[tuple[int, float]], nominal_rate: int) -> ClockFit:
    """Fit the true sample rate and the wall-clock time of frame 0.

    timeline holds (frames_captured_so_far, perf_counter_at_block_arrival) pairs.
    """
    if not timeline:
        raise ValueError("timeline is empty")
    frames_end, t_end = timeline[0][0], timeline[0][1]
    fallback = ClockFit(float(nominal_rate), t_end - frames_end / nominal_rate, reliable=False)
    if len(timeline) < 2:
        return fallback

    frames = np.array([f for f, _ in timeline], dtype=np.float64)
    times = np.array([t for _, t in timeline], dtype=np.float64)
    f0, t0 = frames[0], times[0]
    slope, intercept = np.polyfit(frames - f0, times - t0, 1)
    if slope <= 0:
        log.warning("Clock fit produced a non-positive slope; using nominal rate")
        return fallback

    rate = 1.0 / slope
    if abs(rate / nominal_rate - 1.0) > MAX_RELATIVE_RATE_ERROR:
        log.warning("Measured rate %.1f Hz is far from nominal %d Hz; using nominal rate", rate, nominal_rate)
        return fallback

    start = t0 + intercept - slope * f0
    return ClockFit(float(rate), float(start), reliable=True)
