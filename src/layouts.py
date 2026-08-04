"""Fixed ITU-R BS.775 loudspeaker layouts, used as a SASE source model for channel-based (non object-based) audio."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .spatial import LeopardiPartitioner, compute_sase_simple
from .windowing import iter_frames

# Each layout: ordered list of (channel_name, azimuth_deg, elevation_deg),
# in default file channel order.
LOUDSPEAKER_LAYOUTS: Dict[str, List[Tuple[str, float, float]]] = {
    "5.1": [
        ("FL", -30.0, 0.0),
        ("FR", 30.0, 0.0),
        ("FC", 0.0, 0.0),
        ("LFE", 0.0, 0.0),
        ("BL", -110.0, 0.0),
        ("BR", 110.0, 0.0),
    ],
    "7.1": [
        ("FL", -30.0, 0.0),
        ("FR", 30.0, 0.0),
        ("FC", 0.0, 0.0),
        ("LFE", 0.0, 0.0),
        ("BL", -135.0, 0.0),
        ("BR", 135.0, 0.0),
        ("SL", -90.0, 0.0),
        ("SR", 90.0, 0.0),
    ],
}


def compute_sase_from_layout(multichannel_signal: np.ndarray, sample_rate: int,
                              layout: str, window_size: int, hop_length: int,
                              num_bins: int = 64, include_lfe: bool = False,
                              channel_order: Optional[List[str]] = None) -> pd.DataFrame:
    """SASE time series for a channel-based signal, using each channel's fixed layout position as its source."""
    if layout not in LOUDSPEAKER_LAYOUTS:
        raise ValueError(f"Unknown layout '{layout}'. Available: {list(LOUDSPEAKER_LAYOUTS)}")

    layout_channels = LOUDSPEAKER_LAYOUTS[layout]
    positions_by_name = {name: (az, el) for name, az, el in layout_channels}

    if channel_order is None:
        channel_order = [name for name, _, _ in layout_channels]

    n_channels_expected = len(channel_order)
    if multichannel_signal.shape[1] != n_channels_expected:
        raise ValueError(
            f"Signal has {multichannel_signal.shape[1]} channels, "
            f"but layout '{layout}' with this channel_order expects {n_channels_expected}"
        )

    active_indices = []
    active_positions = []
    for idx, name in enumerate(channel_order):
        if name == "LFE" and not include_lfe:
            continue
        if name not in positions_by_name:
            raise ValueError(f"Channel name '{name}' not found in layout '{layout}'")
        active_indices.append(idx)
        active_positions.append(positions_by_name[name])

    active_positions = np.array(active_positions)
    partitioner = LeopardiPartitioner(num_bins)

    timestamps = []
    sase_values = []

    for timestamp_ms, frame in iter_frames(multichannel_signal, sample_rate, window_size, hop_length):
        channel_power = np.sum(frame[:, active_indices] ** 2, axis=0)
        sase = compute_sase_simple(active_positions, channel_power, partitioner=partitioner)
        timestamps.append(timestamp_ms)
        sase_values.append(sase)

    return pd.DataFrame({
        'timestamp_ms': timestamps,
        'sase': sase_values,
    })
