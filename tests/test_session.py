import time
from pathlib import Path

import numpy as np
import pytest

from sar.capture import CaptureSource
from sar.config import RecordingConfig
from sar.session import RecordingSession, TrackSpec, finalize
from sar.wavio import WavWriter, read_wav_blocks

RATE = 44100
BLOCK = 4410
EVENT_WALL_TIME = 150.0
SYSTEM_START = 100.0
MIC_START = 100.5
MIC_DEVICE_RATE = RATE * (1 + 500e-6)


def _write_track(path: Path, frames: int, click_at: int) -> None:
    samples = np.zeros((frames, 2), dtype=np.float32)
    samples[click_at] = 0.5
    writer = WavWriter(path, 2, RATE, bit_depth=16)
    for start in range(0, frames, BLOCK):
        writer.write(samples[start : start + BLOCK])
    writer.close()


def _timeline(start_wall: float, rate: float, blocks: int):
    return tuple((n * BLOCK, start_wall + n * BLOCK / rate) for n in range(1, blocks + 1))


def test_mic_is_aligned_by_wall_clock_and_drift(tmp_path):
    blocks = 600
    system_frames = blocks * BLOCK
    mic_frames = blocks * BLOCK
    system_click = round((EVENT_WALL_TIME - SYSTEM_START) * RATE)
    mic_click = round((EVENT_WALL_TIME - MIC_START) * MIC_DEVICE_RATE)
    system_path = tmp_path / "system.wav"
    mic_path = tmp_path / "mic.wav"
    _write_track(system_path, system_frames, system_click)
    _write_track(mic_path, mic_frames, mic_click)

    tracks = [
        TrackSpec("system", system_path, RATE, _timeline(SYSTEM_START, RATE, blocks), 0.0, 0.0),
        TrackSpec("mic", mic_path, RATE, _timeline(MIC_START, MIC_DEVICE_RATE, blocks), 0.0, 0.0),
    ]
    out_path = tmp_path / "out.wav"

    result = finalize(tracks, out_path, RATE, 16)

    assert result.warnings == ()
    mixed = np.concatenate(list(read_wav_blocks(out_path, 8192)))
    expected_frames = round((max(MIC_START + mic_frames / MIC_DEVICE_RATE, SYSTEM_START + system_frames / RATE) - SYSTEM_START) * RATE)
    assert abs(len(mixed) - expected_frames) <= 4
    expected_event = round((EVENT_WALL_TIME - SYSTEM_START) * RATE)
    window = slice(expected_event - 200, expected_event + 200)
    peak_index = expected_event - 200 + int(np.argmax(np.abs(mixed[window, 0])))
    assert abs(peak_index - expected_event) <= 3


def test_mic_offset_shifts_mic_relative_to_system(tmp_path):
    blocks = 10
    frames = blocks * BLOCK
    click = 20000
    system_path = tmp_path / "system.wav"
    mic_path = tmp_path / "mic.wav"
    _write_track(system_path, frames, click)
    _write_track(mic_path, frames, click)
    timeline = _timeline(SYSTEM_START, RATE, blocks)
    tracks = [
        TrackSpec("system", system_path, RATE, timeline, 0.0, 0.0),
        TrackSpec("mic", mic_path, RATE, timeline, 0.0, 100.0),
    ]
    out_path = tmp_path / "out.wav"

    finalize(tracks, out_path, RATE, 16)

    mixed = np.concatenate(list(read_wav_blocks(out_path, 8192)))[:, 0]
    system_index = int(np.argmax(np.abs(mixed[:click + 2000])))
    mic_index = int(np.argmax(np.abs(mixed[click + 2000 :]))) + click + 2000
    assert abs((mic_index - system_index) - round(0.1 * RATE)) <= 4


def test_finalize_without_any_audio_raises(tmp_path):
    track = TrackSpec("system", tmp_path / "missing.wav", RATE, (), 0.0, 0.0)

    with pytest.raises(RuntimeError, match="No audio was captured"):
        finalize([track], tmp_path / "out.wav", RATE, 16)


class _FakeRecorder:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        time.sleep(0.01)
        return np.full((numframes, 2), 0.1, dtype=np.float32)


class _FakeDevice:
    def recorder(self, samplerate, channels, blocksize):
        return _FakeRecorder()


def test_session_auto_gain_flag_comes_from_config(tmp_path):
    on = RecordingSession(RecordingConfig(sample_rate=8000, auto_gain=True), {}, temp_root=tmp_path)
    off = RecordingSession(RecordingConfig(sample_rate=8000), {}, temp_root=tmp_path)

    assert on.auto_gain_used is True
    assert off.auto_gain_used is False


def test_finalize_with_auto_gain_limits_peaks_and_keeps_duration(tmp_path):
    frames = BLOCK * 20
    samples = np.stack([np.sin(2 * np.pi * 440 * np.arange(frames) / RATE)] * 2, axis=1).astype(np.float32)
    track = tmp_path / "system.wav"
    writer = WavWriter(track, 2, RATE, bit_depth=16)
    for start in range(0, frames, BLOCK):
        writer.write(samples[start : start + BLOCK])
    writer.close()
    out = tmp_path / "out.wav"

    timeline = tuple((n * BLOCK, 100.0 + n * BLOCK / RATE) for n in range(1, 21))
    spec = TrackSpec("system", track, RATE, timeline, 0.0, 0.0)

    result = finalize([spec], out, RATE, 16, "wav", auto_gain=True)

    assert result.frames == frames
    written = np.concatenate(list(read_wav_blocks(out, 8192)))
    assert len(written) == frames
    assert np.abs(written).max() <= 10 ** (-0.3 / 20) + 1e-3


def test_session_stop_then_finalize_writes_output_and_cleans_work_dir(tmp_path):
    source = CaptureSource("system", _FakeDevice(), 8000, block_seconds=0.1)
    source.start()
    session = RecordingSession(RecordingConfig(sample_rate=8000), {"system": source}, temp_root=tmp_path)

    session.start()
    time.sleep(0.3)
    session.stop_capture()
    result = session.finalize(tmp_path / "out.wav")
    source.stop()

    assert result.frames > 0
    assert (tmp_path / "out.wav").exists()
    assert not session.work_dir.exists()
