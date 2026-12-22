import pytest

from sar.cli import build_parser


def test_record_defaults_to_system_only():
    args = build_parser().parse_args(["record"])

    assert args.mic is False
    assert args.sample_rate == 48000
    assert args.bit_depth == 16
    assert args.duration is None


def test_record_accepts_mic_and_sync_options():
    args = build_parser().parse_args([
        "record", "--mic", "--mic-device", "USB", "--mic-gain-db", "-3", "--mic-offset-ms", "12.5",
        "--bit-depth", "24", "--duration", "2",
    ])

    assert args.mic is True
    assert args.mic_device == "USB"
    assert args.mic_gain_db == -3.0
    assert args.mic_offset_ms == 12.5
    assert args.bit_depth == 24
    assert args.duration == 2.0


def test_record_auto_gain_flag_is_off_by_default():
    assert build_parser().parse_args(["record"]).auto_gain is False
    assert build_parser().parse_args(["record", "--auto-gain"]).auto_gain is True


def test_unsupported_bit_depth_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["record", "--bit-depth", "8"])


def test_list_devices_command_parses():
    assert build_parser().parse_args(["list-devices"]).command == "list-devices"
