import numpy as np

from sar.align import aligned_blocks


def _run(blocks, src, dst, lead, channels=2):
    return np.concatenate(list(aligned_blocks(blocks, src, dst, lead, channels)))


def test_lead_frames_are_silence_before_the_track():
    track = [np.ones((4410, 2), dtype=np.float32)]

    out = _run(track, 44100, 44100, lead=1000)

    assert out.shape[0] == 1000 + 4410
    assert np.all(out[:1000] == 0)
    assert np.all(out[1000 + 10 : 1000 + 4400] > 0.9)


def test_rate_conversion_changes_length_by_ratio():
    track = [np.zeros((44100, 2), dtype=np.float32)]

    out = _run(track, 44100, 48000, lead=0)

    assert abs(out.shape[0] - 48000) <= 2


def test_drift_ratio_stretches_track():
    src = 44100 * (1 - 1e-3)
    track = [np.zeros((44100, 2), dtype=np.float32)]

    out = _run(track, src, 44100, lead=0)

    assert abs(out.shape[0] - 44100 * 44100 / src) <= 2


def test_tone_frequency_is_preserved():
    rate_in, rate_out, freq = 44100, 48000, 1000.0
    t = np.arange(rate_in) / rate_in
    tone = np.sin(2 * np.pi * freq * t).astype(np.float32)
    track = [np.stack([tone, tone], axis=1)]

    out = _run(track, rate_in, rate_out, lead=0)

    spectrum = np.abs(np.fft.rfft(out[:rate_out, 0]))
    peak_hz = int(np.argmax(spectrum))
    assert abs(peak_hz - freq) <= 1
