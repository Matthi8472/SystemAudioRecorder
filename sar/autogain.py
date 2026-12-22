import math
from collections import deque

import numpy as np

NEG_INF = float("-inf")
POS_INF = float("inf")
FAST_SMOOTHING_MS = 100.0
RELAX_MS = 1000.0


def _to_db(value: float) -> float:
    return 20.0 * math.log10(value) if value > 0.0 else NEG_INF


def _alpha(hop_ms: float, time_constant_ms: float) -> float:
    return 1.0 - math.exp(-hop_ms / time_constant_ms)


class AutoGain:
    """Real-time level normaliser with a peak limiter, delayed by two hops.

    Each hop (hop_ms) is measured by its peak. A one-pole envelope follower drives
    a smoothed gain in dB toward target_db. A hop boundary gain is clamped so that
    the linear gain never lifts any sample of the hop above ceiling_db. Gains are
    interpolated linearly per sample between boundaries.
    """

    def __init__(
        self,
        samplerate: int,
        channels: int = 2,
        *,
        target_db: float = -1.0,
        ceiling_db: float = -0.3,
        silence_db: float = -55.0,
        max_gain_db: float = 40.0,
        attack_ms: float = 10.0,
        release_ms: float = 400.0,
        env_release_ms: float = 1500.0,
        hold_ms: float = 500.0,
        hop_ms: float = 5.0,
        enabled: bool = False,
    ) -> None:
        self.enabled = enabled
        self._channels = channels
        self._target_db = target_db
        self._ceiling_db = ceiling_db
        self._silence_db = silence_db
        self._max_gain_db = max_gain_db
        self._hold_ms = hold_ms
        self._hop_ms = hop_ms
        self._hop = max(1, round(samplerate * hop_ms / 1000.0))
        self._env_decay = math.exp(-hop_ms / env_release_ms)
        self._attack = _alpha(hop_ms, attack_ms)
        self._release = _alpha(hop_ms, release_ms)
        self._relax = _alpha(hop_ms, RELAX_MS)
        self._fast = _alpha(hop_ms, FAST_SMOOTHING_MS)
        self._env = 0.0
        self._gain_db = 0.0
        self._silent_ms = 0.0
        self._last_limit_db = POS_INF
        self._boundaries: deque[float] = deque()
        self._pending = np.zeros((0, channels), dtype=np.float32)
        self._out = np.zeros((2 * self._hop, channels), dtype=np.float32)

    @property
    def gain_db(self) -> float:
        return self._gain_db

    @property
    def latency_frames(self) -> int:
        return 2 * self._hop

    def process(self, block: np.ndarray) -> np.ndarray:
        """Return the same number of frames as block, delayed by latency_frames."""
        block = np.asarray(block, dtype=np.float32)
        self._out = np.concatenate([self._out, self._run(block)])
        count = len(block)
        result = self._out[:count]
        self._out = self._out[count:]
        return result

    def flush(self) -> np.ndarray:
        """Return the last latency_frames delayed frames. Call once, after the final process()."""
        pending = len(self._pending)
        hops = -(-pending // self._hop) + 1
        pad = hops * self._hop - pending
        self._out = np.concatenate([self._out, self._run(np.zeros((pad, self._channels), dtype=np.float32))])
        return self._out[: self.latency_frames]

    def _run(self, block: np.ndarray) -> np.ndarray:
        hop = self._hop
        self._pending = np.concatenate([self._pending, block])
        done = len(self._boundaries)
        complete = len(self._pending) // hop
        if complete > done:
            fresh = self._pending[done * hop : complete * hop].reshape(complete - done, hop, self._channels)
            for peak in np.abs(fresh).max(axis=(1, 2)).tolist():
                self._boundaries.append(self._advance(float(peak)))

        emit = len(self._boundaries) - 1
        if emit <= 0:
            return np.zeros((0, self._channels), dtype=np.float32)
        edges = 10.0 ** (np.fromiter(self._boundaries, dtype=np.float64, count=len(self._boundaries)) / 20.0)
        for _ in range(emit):
            self._boundaries.popleft()
        starts, ends = edges[:emit], edges[1:]
        ramp = np.arange(hop, dtype=np.float64) / hop
        gains = (starts[:, None] + (ends - starts)[:, None] * ramp).reshape(-1, 1)
        span = emit * hop
        out = (self._pending[:span] * gains).astype(np.float32)
        self._pending = self._pending[span:]
        return out

    def _advance(self, peak: float) -> float:
        """Update the state for one hop and return the gain (dB) at the hop's start boundary."""
        peak_db = _to_db(peak)
        self._env = max(peak, self._env * self._env_decay)
        silent = peak_db < self._silence_db
        self._silent_ms = self._silent_ms + self._hop_ms if silent else 0.0

        if not self.enabled:
            target, rate = 0.0, self._fast
        elif silent and self._silent_ms >= self._hold_ms:
            self._env = 0.0
            target, rate = 0.0, self._relax
        else:
            target = self._desired_db()
            if silent:
                target = min(target, self._gain_db)
            rate = self._attack if target < self._gain_db else self._release
        self._gain_db += (target - self._gain_db) * rate

        limit_db = self._ceiling_db - peak_db
        if not self.enabled:
            limit_db = max(0.0, limit_db)
        boundary = min(self._gain_db, self._last_limit_db, limit_db)
        self._last_limit_db = limit_db
        return boundary

    def _desired_db(self) -> float:
        return min(self._target_db - _to_db(self._env), self._max_gain_db)
