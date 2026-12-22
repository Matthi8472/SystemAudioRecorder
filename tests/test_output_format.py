from pathlib import Path

import numpy as np
import pytest
from pedalboard.io import AudioFile

from sar.config import RecordingConfig
from sar.session import TrackSpec, finalize
from sar.wavio import WavWriter, read_wav_blocks

RATE = 44100
BLOCK = 4410


def _sine_track(path: Path, seconds: float = 1.0, freq: float = 440.0) -> int:
    t = np.arange(int(RATE * seconds)) / RATE
    samples = np.stack([0.3 * np.sin(2 * np.pi * freq * t)] * 2, axis=1).astype(np.float32)
    writer = WavWriter(path, 2, RATE, bit_depth=16)
    for start in range(0, len(samples), BLOCK):
        writer.write(samples[start : start + BLOCK])
    writer.close()
    return len(samples)


def _track(path: Path, frames: int) -> TrackSpec:
    timeline = tuple((n * BLOCK, 100.0 + n * BLOCK / RATE) for n in range(1, frames // BLOCK + 1))
    return TrackSpec("system", path, RATE, timeline, 0.0, 0.0)


def test_output_format_defaults_to_wav_and_rejects_unknown_values():
    assert RecordingConfig().output_format == "wav"
    with pytest.raises(ValueError, match="output_format"):
        RecordingConfig(output_format="ogg")


def test_wav_export_is_unchanged(tmp_path):
    frames = _sine_track(tmp_path / "system.wav")
    out = tmp_path / "out.wav"

    result = finalize([_track(tmp_path / "system.wav", frames)], out, RATE, 16, "wav")

    assert result.frames == frames
    assert out.read_bytes()[:4] == b"RIFF"
    assert sum(len(b) for b in read_wav_blocks(out, 8192)) == frames


def test_mp3_export_produces_playable_file_with_test_tone(tmp_path):
    frames = _sine_track(tmp_path / "system.wav")
    out = tmp_path / "out.mp3"

    result = finalize([_track(tmp_path / "system.wav", frames)], out, RATE, 16, "mp3")

    assert result.warnings == ()
    assert result.frames == frames
    header = out.read_bytes()[:2]
    assert header[:3] == b"ID3" or (header[0] == 0xFF and header[1] & 0xE0 == 0xE0)
    with AudioFile(str(out)) as decoded:
        assert decoded.samplerate == RATE
        assert decoded.num_channels == 2
        audio = decoded.read(decoded.frames)
    assert abs(audio.shape[1] - frames) <= 4000
    window = audio[0, 10000:30000]
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    peak_hz = np.argmax(spectrum) * RATE / len(window)
    assert abs(peak_hz - 440) < 5
