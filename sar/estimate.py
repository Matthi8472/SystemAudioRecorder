from sar.capture import CHANNELS
from sar.mp3 import MP3_QUALITY

WAV_HEADER_BYTES = 44
SIZE_UNITS = ("B", "KB", "MB", "GB", "TB")


def estimate_bytes(output_format: str, sample_rate: int, bit_depth: int, seconds: float) -> int:
    if output_format == "wav":
        pcm_bytes = sample_rate * CHANNELS * (bit_depth // 8) * seconds
        return WAV_HEADER_BYTES + round(pcm_bytes)
    if output_format == "mp3":
        bits_per_second = int(MP3_QUALITY.rstrip("kK")) * 1000
        return round(bits_per_second * seconds / 8)
    raise ValueError(f"unknown output_format: {output_format}")


def format_size(n: int) -> str:
    size = float(n)
    unit = 0
    while size >= 1024 and unit < len(SIZE_UNITS) - 1:
        size /= 1024
        unit += 1
    if unit == 0:
        return f"{n} B"
    return f"{size:.1f} {SIZE_UNITS[unit]}"
