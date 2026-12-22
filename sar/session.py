import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from sar.align import aligned_blocks
from sar.autogain import AutoGain
from sar.capture import CHANNELS, CaptureSource, capture_errors
from sar.config import RecordingConfig
from sar.mix import FrameReader, make_effects_chain, apply_effects, mix_readers
from sar.mp3 import Mp3Writer
from sar.timing import fit_clock
from sar.wavio import WavWriter, append_info_tags, read_wav_blocks

log = logging.getLogger(__name__)

BLOCK_FRAMES = 65536
WAV_LIMIT_DB = -0.3
MP3_LIMIT_DB = -1.0


@dataclass(frozen=True)
class TrackSpec:
    label: str
    track_path: Path
    sample_rate: int
    timeline: tuple[tuple[int, float], ...]
    gain_db: float
    offset_ms: float


@dataclass(frozen=True)
class RecordingResult:
    output_path: Path
    frames: int
    warnings: tuple[str, ...]


def finalize(
    tracks: Sequence[TrackSpec],
    output_path: Path,
    sample_rate: int,
    bit_depth: int,
    output_format: str = "wav",
    auto_gain: bool = False,
) -> RecordingResult:
    warnings: list[str] = []
    usable: list[tuple[TrackSpec, float, float]] = []
    for track in tracks:
        if not track.timeline:
            warnings.append(f"{track.label}: no audio was captured")
            continue
        fit = fit_clock(track.timeline, track.sample_rate)
        if not fit.reliable:
            warnings.append(f"{track.label}: clock fit unreliable, nominal rate used")
        usable.append((track, fit.rate, fit.start + track.offset_ms / 1000))

    if not usable:
        raise RuntimeError("No audio was captured from any source")

    origin = min(start for _, _, start in usable)
    readers = []
    gains = []
    for track, rate, start in usable:
        lead = round((start - origin) * sample_rate)
        blocks = aligned_blocks(
            read_wav_blocks(track.track_path, BLOCK_FRAMES), rate, sample_rate, lead, CHANNELS
        )
        readers.append(FrameReader(blocks, CHANNELS))
        gains.append(track.gain_db)

    mixed_blocks = mix_readers(readers, gains, CHANNELS, BLOCK_FRAMES)
    if auto_gain:
        limit_db = MP3_LIMIT_DB if output_format == "mp3" else WAV_LIMIT_DB
        chain = "Gain -> Auto-gain limiter"
        blocks: Iterable[np.ndarray] = _peak_limited(mixed_blocks, sample_rate, limit_db)
    else:
        board = make_effects_chain()
        chain = "Gain -> Compressor -> Limiter"
        blocks = (apply_effects(board, mixed, sample_rate) for mixed in mixed_blocks)
    frames = 0
    writer = _open_writer(output_path, sample_rate, bit_depth, output_format)
    try:
        for block in blocks:
            writer.write(block)
            frames += len(block)
    finally:
        writer.close()

    if output_format == "wav":
        append_info_tags(output_path, _info_tags(datetime.now(), output_path.stat().st_size, chain))
    return RecordingResult(output_path=output_path, frames=frames, warnings=tuple(warnings))


def _peak_limited(blocks: Iterable[np.ndarray], sample_rate: int, limit_db: float) -> Iterator[np.ndarray]:
    """Transparent peak limiter: no boost, ceiling at limit_db, duration unchanged."""
    limiter = AutoGain(
        sample_rate, CHANNELS, enabled=True, max_gain_db=0.0,
        target_db=limit_db, ceiling_db=limit_db,
    )
    skip = limiter.latency_frames
    for block in blocks:
        out = limiter.process(block)
        dropped = min(skip, len(out))
        skip -= dropped
        out = out[dropped:]
        if len(out):
            yield out
    tail = limiter.flush()
    if len(tail):
        yield tail


def _open_writer(path: Path, sample_rate: int, bit_depth: int, output_format: str) -> WavWriter | Mp3Writer:
    if output_format == "mp3":
        return Mp3Writer(path, CHANNELS, sample_rate)
    return WavWriter(path, CHANNELS, sample_rate, bit_depth)


def _info_tags(recorded_at: datetime, size_bytes: int, chain: str) -> dict[bytes, str]:
    year = recorded_at.year
    return {
        b"INAM": f"SAR recording [{recorded_at:%d.%m.%Y}] [{size_bytes / 1_048_576:.1f} MB]",
        b"IART": "System Audio Recorder",
        b"IPRD": f"Audio Recordings {year}",
        b"ICMT": f"Recorded with System Audio Recorder ({chain})",
        b"ICOP": f"© {year}",
        b"ISFT": "System Audio Recorder",
    }


class RecordingSession:
    """Records from sources that are already open; the caller owns and closes them."""

    def __init__(
        self,
        config: RecordingConfig,
        sources: Mapping[str, CaptureSource],
        temp_root: Path | None = None,
    ) -> None:
        self._config = config
        self._sources = dict(sources)
        self.auto_gain_used = config.auto_gain
        root = temp_root or Path(tempfile.gettempdir()) / "SystemAudioRecorder"
        self._work_dir = root / f"sar_{int(time.time())}_{os.getpid()}"

    @property
    def work_dir(self) -> Path:
        return self._work_dir

    def start(self) -> None:
        self._work_dir.mkdir(parents=True, exist_ok=True)
        attached: list[CaptureSource] = []
        try:
            for label, source in self._sources.items():
                source.record_to(self._track_path(label))
                attached.append(source)
        except Exception:
            for source in attached:
                source.stop_recording()
            shutil.rmtree(self._work_dir, ignore_errors=True)
            raise
        log.info("Recording started: %s", ", ".join(self._sources))

    def _track_path(self, label: str) -> Path:
        return self._work_dir / f"{label}.wav"

    def stop_capture(self) -> None:
        for source in self._sources.values():
            source.stop_recording()

    def finalize(self, output_path: Path) -> RecordingResult:
        config = self._config
        gains = {"system": config.system_gain_db, "mic": config.mic_gain_db}
        offsets = {"system": 0.0, "mic": config.mic_offset_ms}
        tracks = [
            TrackSpec(
                label=label,
                track_path=self._track_path(label),
                sample_rate=source.sample_rate,
                timeline=tuple(source.timeline),
                gain_db=gains[label],
                offset_ms=offsets[label],
            )
            for label, source in self._sources.items()
        ]
        result = finalize(
            tracks, output_path, config.sample_rate, config.bit_depth, config.output_format,
            auto_gain=self.auto_gain_used,
        )
        self.discard()
        return RecordingResult(
            result.output_path,
            result.frames,
            tuple(capture_errors(self._sources) + list(result.warnings)),
        )

    def discard(self) -> None:
        shutil.rmtree(self._work_dir, ignore_errors=True)
