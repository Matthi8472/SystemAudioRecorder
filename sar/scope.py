import numpy as np

SPECTRUM_LOW_HZ = 20.0
SPECTRUM_HIGH_HZ = 20000.0
FLOOR_DB = -90.0


class Ring:
    """Fixed-size ring of the newest frames. One producer writes; readers copy with latest().

    Not locked: a read that races a write may mix old and new frames, which is acceptable for display.
    """

    def __init__(self, capacity_frames: int, channels: int = 2) -> None:
        self._buf = np.zeros((capacity_frames, channels), dtype=np.float32)
        self._capacity = capacity_frames
        self._pos = 0
        self._total = 0

    def write(self, block: np.ndarray) -> None:
        n = len(block)
        if n == 0:
            return
        if n >= self._capacity:
            self._buf[:] = block[n - self._capacity :]
            self._pos = 0
        else:
            end = self._pos + n
            if end <= self._capacity:
                self._buf[self._pos : end] = block
            else:
                first = self._capacity - self._pos
                self._buf[self._pos :] = block[:first]
                self._buf[: n - first] = block[first:]
            self._pos = end % self._capacity
        self._total += n

    def latest(self, n: int) -> np.ndarray:
        out = np.zeros((n, self._buf.shape[1]), dtype=np.float32)
        count = min(n, self._total, self._capacity)
        if count:
            idx = (self._pos - count + np.arange(count)) % self._capacity
            out[n - count :] = self._buf[idx]
        return out


def _mono(samples: np.ndarray) -> np.ndarray:
    return samples.mean(axis=1) if samples.ndim == 2 else samples


def spectrum(samples: np.ndarray, samplerate: int, bands: int = 48) -> np.ndarray:
    """Log-spaced band levels in dBFS (Hann window; a full-scale sine reads about 0 dB)."""
    mono = _mono(np.asarray(samples, dtype=np.float64))
    high = min(SPECTRUM_HIGH_HZ, samplerate / 2)
    edges = np.geomspace(SPECTRUM_LOW_HZ, high, bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    n = len(mono)
    if n < 2:
        return np.full(bands, FLOOR_DB)
    window = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1.0 / samplerate)
    amps = np.abs(np.fft.rfft(mono * window)) * 2.0 / window.sum()

    valid = (freqs >= SPECTRUM_LOW_HZ) & (freqs <= high)
    band_of = np.searchsorted(edges, freqs[valid], side="right") - 1
    inside = (band_of >= 0) & (band_of < bands)
    peaks = np.zeros(bands)
    np.maximum.at(peaks, band_of[inside], amps[valid][inside])
    empty = np.ones(bands, dtype=bool)
    empty[band_of[inside]] = False
    peaks[empty] = np.interp(centers[empty], freqs, amps)

    db = 20.0 * np.log10(np.maximum(peaks, 1e-12))
    return np.maximum(db, FLOOR_DB)


def waveform(samples: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column (mins, maxs) of the mono signal, each of length columns."""
    mono = _mono(np.asarray(samples, dtype=np.float32))
    if len(mono) < columns:
        mono = np.concatenate([np.zeros(columns - len(mono), dtype=np.float32), mono])
    starts = (np.arange(columns) * len(mono)) // columns
    return np.minimum.reduceat(mono, starts), np.maximum.reduceat(mono, starts)
