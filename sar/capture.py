import logging
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from sar.autogain import AutoGain
from sar.devices import DeviceError
from sar.wavio import WavWriter

log = logging.getLogger(__name__)

CHANNELS = 2
READ_SECONDS = 0.02


class CaptureSource:
    """Holds one device open on a daemon thread and writes a track only while recording."""

    def __init__(
        self,
        label: str,
        device: Any,
        sample_rate: int,
        block_seconds: float = 0.2,
        on_block: Callable[[np.ndarray], None] | None = None,
        auto_gain: bool = False,
    ) -> None:
        self.label = label
        self.sample_rate = sample_rate
        self.error: BaseException | None = None
        self.timeline: list[tuple[int, float]] = []
        self.auto_gain = AutoGain(sample_rate, CHANNELS, enabled=auto_gain)
        self._device = device
        self._on_block = on_block
        self._block_frames = max(1, round(sample_rate * block_seconds))
        self._read_frames = max(1, round(sample_rate * READ_SECONDS))
        self._lock = threading.Lock()
        self._writer: WavWriter | None = None
        self._frames = 0
        self._stop_requested = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"capture-{label}", daemon=True)

    def start(self) -> None:
        self._thread.start()
        self._ready.wait()
        if self.error is not None:
            raise DeviceError(f"Could not open {self.label} device: {self.error}") from self.error

    def record_to(self, track_path: Path) -> None:
        with self._lock:
            if self._writer is not None:
                raise RuntimeError(f"{self.label} is already recording")
            self._writer = WavWriter(track_path, CHANNELS, self.sample_rate, bit_depth=16)
            self._frames = 0
            self.timeline = []

    def stop_recording(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_requested.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            log.warning("%s capture thread did not stop within %.1f s", self.label, timeout)
        self.stop_recording()

    def _run(self) -> None:
        try:
            with self._device.recorder(
                samplerate=self.sample_rate, channels=CHANNELS, blocksize=self._block_frames
            ) as recorder:
                self._ready.set()
                while not self._stop_requested.is_set():
                    data = self.auto_gain.process(recorder.record(numframes=self._read_frames))
                    arrived = time.perf_counter()
                    with self._lock:
                        if self._writer is not None:
                            self._writer.write(data)
                            self._frames += len(data)
                            self.timeline.append((self._frames, arrived))
                    if self._on_block is not None:
                        self._on_block(data)
        except Exception as exc:
            self.error = exc
            log.error("%s capture failed: %s", self.label, exc)
        finally:
            self._ready.set()


def capture_errors(sources: Mapping[str, CaptureSource]) -> list[str]:
    return [f"{label} capture failed: {s.error}" for label, s in sources.items() if s.error is not None]
