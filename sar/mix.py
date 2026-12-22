from collections.abc import Iterable, Iterator, Sequence

import numpy as np
import pedalboard


class FrameReader:
    """Re-chunks a stream of arbitrary-sized blocks into exact frame counts."""

    def __init__(self, blocks: Iterable[np.ndarray], channels: int) -> None:
        self._blocks = iter(blocks)
        self._buffer = np.zeros((0, channels), dtype=np.float32)
        self._done = False

    def read(self, frames: int) -> np.ndarray:
        while len(self._buffer) < frames and not self._done:
            block = next(self._blocks, None)
            if block is None:
                self._done = True
            else:
                self._buffer = np.concatenate([self._buffer, block])
        out = self._buffer[:frames]
        self._buffer = self._buffer[frames:]
        return out


def mix_readers(
    readers: Sequence[FrameReader],
    gains_db: Sequence[float],
    channels: int,
    chunk_frames: int,
) -> Iterator[np.ndarray]:
    gains = [10 ** (g / 20) for g in gains_db]
    while True:
        chunks = [r.read(chunk_frames) for r in readers]
        length = max((len(c) for c in chunks), default=0)
        if length == 0:
            return
        mixed = np.zeros((length, channels), dtype=np.float32)
        for chunk, gain in zip(chunks, gains):
            mixed[: len(chunk)] += chunk * gain
        yield mixed


def make_effects_chain() -> pedalboard.Pedalboard:
    return pedalboard.Pedalboard([
        pedalboard.Gain(gain_db=0.0),
        pedalboard.Compressor(threshold_db=-12, ratio=4),
        pedalboard.Limiter(threshold_db=-0.5, release_ms=50),
    ])


def apply_effects(board: pedalboard.Pedalboard, block: np.ndarray, sample_rate: int) -> np.ndarray:
    processed = board(np.ascontiguousarray(block.T), sample_rate, reset=False)
    return np.ascontiguousarray(processed.T)
