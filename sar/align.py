from collections.abc import Iterable, Iterator

import numpy as np
import soxr

LEAD_CHUNK_FRAMES = 65536


def aligned_blocks(
    blocks: Iterable[np.ndarray],
    src_rate: float,
    dst_rate: int,
    lead_frames: int,
    channels: int,
) -> Iterator[np.ndarray]:
    """Yield a track at dst_rate, prefixed with lead_frames of silence.

    src_rate is the measured rate of the track, so the ratio absorbs clock drift.
    """
    for start in range(0, lead_frames, LEAD_CHUNK_FRAMES):
        size = min(LEAD_CHUNK_FRAMES, lead_frames - start)
        yield np.zeros((size, channels), dtype=np.float32)

    stream = soxr.ResampleStream(float(src_rate), float(dst_rate), channels, dtype="float32")
    for block in blocks:
        out = stream.resample_chunk(block)
        if len(out):
            yield out
    tail = stream.resample_chunk(np.zeros((0, channels), dtype=np.float32), last=True)
    if len(tail):
        yield tail
