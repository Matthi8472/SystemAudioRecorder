import time

import numpy as np
import pytest

from sar import monitor
from sar.config import RecordingConfig
from sar.monitor import LiveInputs
from sar.session import RecordingSession


class FakeRecorder:
    def __init__(self, device: "FakeDevice", fail_after: int | None):
        self._device = device
        self._fail_after = fail_after
        self._calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._device.closed += 1
        return False

    def record(self, numframes: int) -> np.ndarray:
        self._calls += 1
        if self._fail_after is not None and self._calls > self._fail_after:
            raise OSError("device removed")
        time.sleep(0.01)
        return np.full((numframes, 2), 0.25, dtype=np.float32)


class FakeDevice:
    def __init__(self, device_id: str, fail_first_after: int | None = None):
        self.id = device_id
        self.name = device_id
        self.opened = 0
        self.closed = 0
        self._fail_first_after = fail_first_after

    def recorder(self, samplerate: int, channels: int, blocksize: int) -> FakeRecorder:
        self.opened += 1
        fail_after = self._fail_first_after if self.opened == 1 else None
        return FakeRecorder(self, fail_after)


@pytest.fixture
def lookup(monkeypatch):
    found = {"system": FakeDevice("loop-a"), "mic": FakeDevice("mic-a")}
    monkeypatch.setattr(monitor.devices, "default_system_device", lambda query=None: found["system"])
    monkeypatch.setattr(monitor.devices, "default_microphone", lambda query=None: found["mic"])
    return found


def _config(**overrides) -> RecordingConfig:
    return RecordingConfig(sample_rate=8000, **overrides)


def test_meters_run_before_recording_without_writing(lookup, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen: list[str] = []
    inputs = LiveInputs(on_block=lambda label, block: seen.append(label))

    inputs.configure(_config())
    time.sleep(0.1)
    source = inputs.sources["system"]
    inputs.close()

    assert "system" in seen
    assert source.timeline == []
    assert list(tmp_path.iterdir()) == []


def test_recording_reuses_the_open_device(lookup, tmp_path):
    inputs = LiveInputs()
    config = _config(include_mic=True)
    inputs.configure(config)

    inputs.configure(config)
    session = RecordingSession(config, inputs.sources, temp_root=tmp_path)
    session.start()
    time.sleep(0.15)
    session.stop_capture()
    result = session.finalize(tmp_path / "out.wav")
    still_open = lookup["system"].closed == 0
    inputs.close()

    assert result.frames > 0
    assert lookup["system"].opened == 1
    assert lookup["mic"].opened == 1
    assert still_open
    assert lookup["system"].closed == 1
    assert lookup["mic"].closed == 1


def test_mic_toggle_keeps_system_device_open(lookup):
    inputs = LiveInputs()
    inputs.configure(_config(include_mic=False))
    inputs.configure(_config(include_mic=True))
    inputs.configure(_config(include_mic=False))
    inputs.close()

    assert lookup["system"].opened == 1
    assert lookup["system"].closed == 1
    assert lookup["mic"].opened == 1
    assert lookup["mic"].closed == 1


def test_device_change_releases_old_device(lookup, monkeypatch):
    inputs = LiveInputs()
    inputs.configure(_config())
    replacement = FakeDevice("loop-b")
    monkeypatch.setattr(monitor.devices, "default_system_device", lambda query=None: replacement)

    inputs.configure(_config())
    inputs.close()

    assert lookup["system"].closed == 1
    assert replacement.opened == 1
    assert replacement.closed == 1


def test_sample_rate_change_reopens_devices(lookup):
    inputs = LiveInputs()
    inputs.configure(_config())
    inputs.configure(RecordingConfig(sample_rate=16000))
    inputs.close()

    assert lookup["system"].opened == 2
    assert lookup["system"].closed == 2


def test_auto_gain_applies_to_open_sources_and_reports_gain(lookup):
    inputs = LiveInputs()
    inputs.configure(_config())
    assert inputs.gain_db("system") == 0.0
    inputs.set_auto_gain(True)
    time.sleep(0.5)
    boosted = inputs.gain_db("system")
    inputs.configure(_config(include_mic=True))
    inputs.set_auto_gain(False)
    inputs.close()

    assert boosted is not None and boosted > 2.0
    assert inputs.gain_db("system") is None


def test_failed_source_is_reopened_on_next_configure(monkeypatch):
    device = FakeDevice("loop-a", fail_first_after=2)
    monkeypatch.setattr(monitor.devices, "default_system_device", lambda query=None: device)
    inputs = LiveInputs()
    inputs.configure(_config())
    time.sleep(0.1)
    assert inputs.sources["system"].error is not None

    inputs.configure(_config())
    inputs.close()

    assert device.opened == 2
    assert device.closed == 2
