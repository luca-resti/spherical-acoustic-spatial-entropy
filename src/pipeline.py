from typing import Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .energy import compute_energy_entropy_batch
from .spectral import compute_spectral_entropy_batch

MERGE_TOLERANCE_MS = 16.67  # tolerance for aligning SASE metadata timestamps to audio frames
_FRAME_CHUNK_SIZE = 2048


def compute_timeseries(mono_signal: np.ndarray, sample_rate: int,
                        window_size: int, hop_length: int,
                        ee_subframes: int = 10,
                        se_freq_range: tuple = (80, 10000),
                        se_use_power: bool = True,
                        sase_df: Optional[pd.DataFrame] = None,
                        start_ms: float = 0.0) -> pd.DataFrame:
    """EE and SE time series for a mono signal, merged with sase_df if given."""
    n_samples = mono_signal.shape[0]
    num_frames = max(0, (n_samples - window_size) // hop_length + 1)

    if num_frames == 0:
        df = pd.DataFrame({
            'timestamp_ms': [],
            'energy_entropy': [],
            'spectral_entropy': [],
        })
    else:
        timestamps = start_ms + (np.arange(num_frames, dtype=np.float64) * hop_length + window_size / 2.0) / sample_rate * 1000.0
        ee_values = np.empty(num_frames, dtype=np.float64)
        se_values = np.empty(num_frames, dtype=np.float64)
        window_length_sec = window_size / sample_rate

        for frame_start in range(0, num_frames, _FRAME_CHUNK_SIZE):
            frame_end = min(num_frames, frame_start + _FRAME_CHUNK_SIZE)
            sample_start = frame_start * hop_length
            sample_end = (frame_end - 1) * hop_length + window_size

            frames = sliding_window_view(mono_signal[sample_start:sample_end], window_size)[::hop_length]
            ee_values[frame_start:frame_end] = compute_energy_entropy_batch(frames, num_subframes=ee_subframes)
            se_values[frame_start:frame_end] = compute_spectral_entropy_batch(
                frames, sample_rate=sample_rate, window_length=window_length_sec,
                freq_range=se_freq_range, use_power=se_use_power,
            )

        df = pd.DataFrame({
            'timestamp_ms': timestamps,
            'energy_entropy': ee_values,
            'spectral_entropy': se_values,
        })

    if sase_df is not None:
        df = pd.merge_asof(
            df.sort_values('timestamp_ms'),
            sase_df.sort_values('timestamp_ms'),
            on='timestamp_ms',
            direction='nearest',
            tolerance=MERGE_TOLERANCE_MS,
        )

    return df
