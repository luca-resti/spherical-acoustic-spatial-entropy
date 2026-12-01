from typing import Iterator, Tuple

import numpy as np


def iter_frames(signal: np.ndarray, sample_rate: int,
                 window_size: int, hop_length: int,
                 start_ms: float = 0.0) -> Iterator[Tuple[float, np.ndarray]]:
    """yields (timestamp_ms, frame) tuples from overlapping fixed-size windows over signal."""
    n_samples = signal.shape[0]
    num_frames = (n_samples - window_size) // hop_length + 1

    for i in range(max(0, num_frames)):
        start = i * hop_length
        end = start + window_size
        timestamp_ms = start_ms + (start + window_size / 2) / sample_rate * 1000
        yield timestamp_ms, signal[start:end]


def ms_to_samples(ms: float, sample_rate: int) -> int:
    return int(round(ms / 1000.0 * sample_rate))
