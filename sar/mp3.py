from pathlib import Path

import numpy as np
from pedalboard.io import AudioFile

MP3_QUALITY = "192k"


class Mp3Writer:
    def __init__(self, path: Path, channels: int, sample_rate: int) -> None:
        self._file = AudioFile(str(path), "w", samplerate=sample_rate, num_channels=channels, quality=MP3_QUALITY)

    def write(self, samples: np.ndarray) -> None:
        self._file.write(np.ascontiguousarray(samples.T, dtype=np.float32))

    def close(self) -> None:
        self._file.close()
