from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from sar import devices
from sar.capture import CaptureSource
from sar.config import RecordingConfig

BlockCallback = Callable[[str, np.ndarray], None]


def resolve_devices(config: RecordingConfig) -> dict[str, Any]:
    found: dict[str, Any] = {"system": devices.default_system_device(config.system_device)}
    if config.include_mic:
        found["mic"] = devices.default_microphone(config.mic_device)
    return found


class LiveInputs:
    """Keeps the selected devices open for metering and lends the same streams to a recording."""

    def __init__(self, on_block: BlockCallback | None = None) -> None:
        self._on_block = on_block
        self._sample_rate = 0
        self._auto_gain = False
        self._open: dict[str, tuple[str, CaptureSource]] = {}

    @property
    def sources(self) -> dict[str, CaptureSource]:
        return {label: source for label, (_, source) in self._open.items()}

    def set_auto_gain(self, enabled: bool) -> None:
        self._auto_gain = enabled
        for _, source in self._open.values():
            source.auto_gain.enabled = enabled

    def gain_db(self, label: str) -> float | None:
        if label not in self._open:
            return None
        return self._open[label][1].auto_gain.gain_db

    def configure(self, config: RecordingConfig) -> None:
        found = resolve_devices(config)
        if config.sample_rate != self._sample_rate:
            self.close()
        self._sample_rate = config.sample_rate
        for label in list(self._open):
            device_id, source = self._open[label]
            if label not in found or found[label].id != device_id or source.error is not None:
                self._release(label)
        for label, device in found.items():
            if label not in self._open:
                self._open[label] = (device.id, self._open_source(label, device, config.sample_rate))

    def close(self) -> None:
        for label in list(self._open):
            self._release(label)

    def _release(self, label: str) -> None:
        _, source = self._open.pop(label)
        source.stop()

    def _open_source(self, label: str, device: Any, sample_rate: int) -> CaptureSource:
        on_block = partial(self._on_block, label) if self._on_block is not None else None
        source = CaptureSource(label, device, sample_rate, on_block=on_block, auto_gain=self._auto_gain)
        source.start()
        return source
