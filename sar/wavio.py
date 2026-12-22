import os
import struct
import wave
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

PCM16_SCALE = 32767
PCM24_SCALE = 8388607


def _to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * PCM16_SCALE).round().astype("<i2").tobytes()


def _to_pcm24_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    values = (clipped * PCM24_SCALE).round().astype("<i4")
    return values.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


class WavWriter:
    def __init__(self, path: Path, channels: int, sample_rate: int, bit_depth: int = 16) -> None:
        self._pack = _to_pcm24_bytes if bit_depth == 24 else _to_pcm16_bytes
        self._wav = wave.open(str(path), "wb")
        self._wav.setnchannels(channels)
        self._wav.setsampwidth(bit_depth // 8)
        self._wav.setframerate(sample_rate)

    def write(self, samples: np.ndarray) -> None:
        self._wav.writeframes(self._pack(samples))

    def close(self) -> None:
        self._wav.close()


def append_info_tags(path: Path, tags: Mapping[bytes, str]) -> None:
    payload = b"INFO"
    for tag, value in tags.items():
        data = value.encode("latin-1", errors="replace") + b"\x00"
        if len(data) % 2:
            data += b"\x00"
        payload += tag + struct.pack("<I", len(data)) + data
    chunk = b"LIST" + struct.pack("<I", len(payload)) + payload
    with open(path, "r+b") as f:
        f.seek(4)
        riff_size = struct.unpack("<I", f.read(4))[0]
        f.seek(0, os.SEEK_END)
        f.write(chunk)
        f.seek(4)
        f.write(struct.pack("<I", riff_size + len(chunk)))


def read_wav_blocks(path: Path, block_frames: int) -> Iterator[np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path} is not 16-bit PCM")
        while True:
            raw = wav.readframes(block_frames)
            if not raw:
                return
            pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
            yield pcm.astype(np.float32) / PCM16_SCALE
