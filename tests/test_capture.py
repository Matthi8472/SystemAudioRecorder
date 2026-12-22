import time

import numpy as np
import pytest

from sar.capture import CaptureSource
from sar.devices import DeviceError
from sar.wavio import read_wav_blocks


class FakeRecorder:
    def __init__(self, fail_after: int | None):
        self._calls = 0
        self._fail_after = fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes: int) -> np.ndarray:
        self._calls += 1
        if self._fail_after is not None and self._calls > self._fail_after:
            raise OSError("device removed")
        time.sleep(0.01)
        return np.full((numframes, 2), 0.25, dtype=np.float32)


class FakeDevice:
    def __init__(self, fail_after: int | None = None, open_error: Exception | None = None):
        self._fail_after = fail_after
        self._open_error = open_error

    def recorder(self, samplerate: int, channels: int, blocksize: int):
        if self._open_error is not None:
            raise self._open_error
        return FakeRecorder(self._fail_after)


def test_records_track_and_timeline_consistently(tmp_path):
    path = tmp_path / "system.wav"
    source = CaptureSource("system", FakeDevice(), 8000, block_seconds=0.1)

    source.start()
    source.record_to(path)
    time.sleep(0.35)
    source.stop()

    assert source.error is None
    assert len(source.timeline) >= 2
    written = sum(len(b) for b in read_wav_blocks(path, 4000))
    assert written == source.timeline[-1][0]
    arrivals = [t for _, t in source.timeline]
    assert arrivals == sorted(arrivals)


def test_writes_only_while_recording_and_keeps_metering(tmp_path):
    seen: list[int] = []
    source = CaptureSource(
        "system", FakeDevice(), 8000, block_seconds=0.1,
        on_block=lambda block: seen.append(len(block)),
    )

    source.start()
    time.sleep(0.1)
    source.record_to(tmp_path / "system.wav")
    time.sleep(0.15)
    source.stop_recording()
    recorded = len(source.timeline)
    time.sleep(0.15)
    source.stop()

    assert recorded >= 1
    assert len(source.timeline) == recorded
    assert len(seen) > recorded


def test_on_block_receives_every_block(tmp_path):
    seen: list[int] = []
    source = CaptureSource(
        "system", FakeDevice(), 8000, block_seconds=0.1,
        on_block=lambda block: seen.append(len(block)),
    )

    source.start()
    source.record_to(tmp_path / "system.wav")
    time.sleep(0.25)
    source.stop()

    assert len(seen) >= len(source.timeline) >= 2
    assert set(seen) == {160}  # 0.02 s reads at 8 kHz


def test_open_failure_raises_device_error():
    source = CaptureSource("mic", FakeDevice(open_error=RuntimeError("no device")), 8000)

    with pytest.raises(DeviceError, match="Could not open mic"):
        source.start()


def test_mid_stream_failure_is_recorded_and_track_kept(tmp_path):
    path = tmp_path / "system.wav"
    source = CaptureSource("system", FakeDevice(fail_after=3), 8000, block_seconds=0.05)

    source.start()
    source.record_to(path)
    time.sleep(0.3)
    source.stop()

    assert isinstance(source.error, OSError)
    frames = [count for count, _ in source.timeline]
    assert frames == [160 * (i + 1) for i in range(len(frames))]
    assert 1 <= len(frames) <= 3
    assert sum(len(b) for b in read_wav_blocks(path, 4000)) == frames[-1]
