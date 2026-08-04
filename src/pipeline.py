from typing import Optional

import numpy as np
import pandas as pd

from .energy import compute_energy_entropy
from .spectral import compute_spectral_entropy
from .windowing import iter_frames

MERGE_TOLERANCE_MS = 16.67  # tolerance for aligning SASE metadata timestamps to audio frames


def compute_timeseries(mono_signal: np.ndarray, sample_rate: int,
                        window_size: int, hop_length: int,
                        ee_subframes: int = 10,
                        se_freq_range: tuple = (80, 10000),
                        se_use_power: bool = True,
                        sase_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """EE and SE time series for a mono signal, merged with sase_df if given."""
    timestamps = []
    ee_values = []
    se_values = []

    for timestamp_ms, frame in iter_frames(mono_signal, sample_rate, window_size, hop_length):
        timestamps.append(timestamp_ms)
        ee_values.append(compute_energy_entropy(frame, num_subframes=ee_subframes))
        se_values.append(compute_spectral_entropy(
            frame, sample_rate=sample_rate, window_length=window_size / sample_rate,
            freq_range=se_freq_range, use_power=se_use_power,
        ))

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
