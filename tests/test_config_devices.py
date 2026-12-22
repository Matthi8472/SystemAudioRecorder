from types import SimpleNamespace

import pytest

from sar.config import RecordingConfig
from sar.devices import DeviceError, pick_device


def _dev(name, dev_id):
    return SimpleNamespace(name=name, id=dev_id)


DEVICES = [
    _dev("Speakers (Realtek)", "id-1"),
    _dev("Headset Microphone (USB)", "id-2"),
    _dev("Microphone Array", "id-3"),
]


def test_exact_name_or_id_wins_over_substring():
    assert pick_device(DEVICES, "Microphone Array") is DEVICES[2]
    assert pick_device(DEVICES, "id-2") is DEVICES[1]


def test_unique_case_insensitive_substring_is_accepted():
    assert pick_device(DEVICES, "usb") is DEVICES[1]


def test_ambiguous_query_is_rejected():
    with pytest.raises(DeviceError, match="several devices"):
        pick_device(DEVICES, "microphone")


def test_unknown_query_is_rejected():
    with pytest.raises(DeviceError, match="No device matches"):
        pick_device(DEVICES, "nothing")


def test_config_defaults_are_system_only():
    config = RecordingConfig()

    assert config.include_mic is False
    assert config.sample_rate == 48000
    assert config.bit_depth == 16
    assert config.system_gain_db == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 4000},
        {"bit_depth": 8},
        {"system_gain_db": 60.0},
        {"mic_gain_db": 60.0},
        {"mic_offset_ms": 5000.0},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RecordingConfig(**kwargs)
