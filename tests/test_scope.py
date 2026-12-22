import numpy as np

from sar.scope import Ring, spectrum, waveform

RATE = 48000


def test_ring_returns_newest_frames_zero_padded_at_front():
    ring = Ring(4, channels=1)
    ring.write(np.arange(3, dtype=np.float32).reshape(3, 1))

    assert ring.latest(5)[:, 0].tolist() == [0, 0, 0, 1, 2]


def test_ring_wraps_around_and_handles_blocks_larger_than_capacity():
    ring = Ring(4, channels=1)
    ring.write(np.arange(0, 3, dtype=np.float32).reshape(3, 1))
    ring.write(np.arange(3, 6, dtype=np.float32).reshape(3, 1))
    assert ring.latest(4)[:, 0].tolist() == [2, 3, 4, 5]

    ring.write(np.arange(10, 20, dtype=np.float32).reshape(10, 1))
    assert ring.latest(4)[:, 0].tolist() == [16, 17, 18, 19]


def test_ring_latest_is_a_copy():
    ring = Ring(4, channels=2)
    ring.write(np.ones((4, 2), dtype=np.float32))
    snapshot = ring.latest(4)
    snapshot[:] = 9

    assert np.all(ring.latest(4) == 1)


def test_spectrum_full_scale_sine_reads_about_zero_dbfs():
    n = 4800
    t = np.arange(n) / RATE
    tone = (np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

    levels = spectrum(tone, RATE)

    assert abs(levels.max()) < 0.5
    assert levels.min() >= -90.0


def test_spectrum_peak_band_contains_the_tone():
    n = 4800
    t = np.arange(n) / RATE
    tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)

    levels = spectrum(stereo, RATE, bands=48)

    edges = np.geomspace(20.0, 20000.0, 49)
    band = int(np.argmax(levels))
    assert edges[band] <= 1000 < edges[band + 1]


def test_spectrum_low_frequency_tone_has_no_empty_bands_below_it():
    n = 16384
    t = np.arange(n) / RATE
    tone = (np.sin(2 * np.pi * 40 * t)).astype(np.float32)

    levels = spectrum(tone, RATE)

    edges = np.geomspace(20.0, 20000.0, 49)
    band = int(np.argmax(levels))
    assert edges[band] <= 40 < edges[band + 1]
    assert np.all(np.isfinite(levels))


def test_waveform_reports_min_and_max_per_column():
    samples = np.array([0.0, 1.0, -1.0, 0.5, 0.25, -0.5, 0.0, 0.1], dtype=np.float32)

    mins, maxs = waveform(samples, 4)

    assert np.allclose(mins, [0.0, -1.0, -0.5, 0.0])
    assert np.allclose(maxs, [1.0, 0.5, 0.25, 0.1])


def test_waveform_with_fewer_samples_than_columns_pads_front():
    mins, maxs = waveform(np.array([0.5, -0.5], dtype=np.float32), 8)

    assert len(mins) == len(maxs) == 8
    assert maxs.max() == 0.5
    assert mins.min() == -0.5
