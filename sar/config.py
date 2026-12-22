from dataclasses import dataclass

MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
SUPPORTED_BIT_DEPTHS = (16, 24)
SUPPORTED_FORMATS = ("wav", "mp3")


@dataclass(frozen=True)
class RecordingConfig:
    sample_rate: int = 48000
    bit_depth: int = 16
    output_format: str = "wav"
    include_mic: bool = False
    system_device: str | None = None
    system_gain_db: float = 0.0
    mic_device: str | None = None
    mic_gain_db: float = 0.0
    mic_offset_ms: float = 0.0
    auto_gain: bool = False

    def __post_init__(self) -> None:
        if not MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE:
            raise ValueError(f"sample_rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE}")
        if self.bit_depth not in SUPPORTED_BIT_DEPTHS:
            raise ValueError(f"bit_depth must be one of {SUPPORTED_BIT_DEPTHS}")
        if self.output_format not in SUPPORTED_FORMATS:
            raise ValueError(f"output_format must be one of {SUPPORTED_FORMATS}")
        if abs(self.system_gain_db) > 40:
            raise ValueError("system_gain_db must be within +/-40 dB")
        if abs(self.mic_gain_db) > 40:
            raise ValueError("mic_gain_db must be within +/-40 dB")
        if abs(self.mic_offset_ms) > 1000:
            raise ValueError("mic_offset_ms must be within +/-1000 ms")
