import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from sar import devices
from sar.config import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, SUPPORTED_BIT_DEPTHS, RecordingConfig
from sar.devices import DeviceError
from sar.monitor import LiveInputs
from sar.session import RecordingSession


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sar", description="Record system audio, optionally with microphone.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list-devices", help="List playback loopbacks and microphones")

    record = commands.add_parser("record", help="Record system audio (and optionally microphone)")
    record.add_argument("-o", "--output", type=Path, help="Output WAV path (default: recording_<timestamp>.wav)")
    record.add_argument("--mic", action="store_true", help="Also record the default or selected microphone")
    record.add_argument("--system-device", help="Loopback device name or id (default: default playback device)")
    record.add_argument("--mic-device", help="Microphone name or id (default: default microphone)")
    record.add_argument("--sample-rate", type=int, default=48000, help=f"{MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz")
    record.add_argument("--bit-depth", type=int, choices=SUPPORTED_BIT_DEPTHS, default=16)
    record.add_argument("--mic-gain-db", type=float, default=0.0, help="Microphone gain in dB (+/-40)")
    record.add_argument("--mic-offset-ms", type=float, default=0.0,
                        help="Shift the microphone later (+) or earlier (-) to fine-tune sync")
    record.add_argument("--auto-gain", action="store_true",
                        help="Normalize the audio toward 0 dBFS in real time, with a peak limiter")
    record.add_argument("--duration", type=float, help="Stop after this many seconds (default: Enter or Ctrl+C)")
    return parser


def _list_devices() -> None:
    print("Loopback (system audio):")
    for device in devices.list_loopbacks():
        print(f"  {device.name}  [id={device.id}]")
    print("Microphones:")
    for device in devices.list_microphones():
        print(f"  {device.name}  [id={device.id}]")


def _record(args: argparse.Namespace) -> int:
    output = args.output or Path(datetime.now().strftime("recording_%Y%m%d_%H%M%S.wav"))
    config = RecordingConfig(
        sample_rate=args.sample_rate,
        bit_depth=args.bit_depth,
        include_mic=args.mic,
        system_device=args.system_device,
        mic_device=args.mic_device,
        mic_gain_db=args.mic_gain_db,
        mic_offset_ms=args.mic_offset_ms,
        auto_gain=args.auto_gain,
    )
    inputs = LiveInputs()
    inputs.set_auto_gain(args.auto_gain)
    try:
        inputs.configure(config)
        session = RecordingSession(config, inputs.sources)
        session.start()
        print(f"Recording to {output} ({'system + mic' if args.mic else 'system only'}). "
              "Press Enter or Ctrl+C to stop.")
        try:
            if args.duration is not None:
                time.sleep(args.duration)
            else:
                input()
        except KeyboardInterrupt:
            pass
        session.stop_capture()
        result = session.finalize(output)
    finally:
        inputs.close()
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    print(f"Saved {result.frames / config.sample_rate:.1f} s to {result.output_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list-devices":
            _list_devices()
            return 0
        return _record(args)
    except (DeviceError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
