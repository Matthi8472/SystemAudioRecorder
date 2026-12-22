from dataclasses import dataclass

import numpy as np

SILENCE_DB = -120.0


@dataclass(frozen=True)
class Levels:
    rms: tuple[float, float]
    peak: tuple[float, float]

    def scaled(self, gain_db: float) -> "Levels":
        factor = 10 ** (gain_db / 20)
        return Levels(
            rms=(self.rms[0] * factor, self.rms[1] * factor),
            peak=(self.peak[0] * factor, self.peak[1] * factor),
        )


def measure(block: np.ndarray) -> Levels:
    if len(block) == 0:
        return Levels(rms=(0.0, 0.0), peak=(0.0, 0.0))
    samples = block.astype(np.float64, copy=False)
    rms = np.sqrt(np.mean(samples * samples, axis=0))
    peak = np.max(np.abs(samples), axis=0)
    return Levels(rms=(float(rms[0]), float(rms[1])), peak=(float(peak[0]), float(peak[1])))


def to_db(value: float) -> float:
    if value <= 0:
        return SILENCE_DB
    return max(SILENCE_DB, 20 * float(np.log10(value)))
