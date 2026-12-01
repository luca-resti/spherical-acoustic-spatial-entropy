"""Fixed ITU-R BS.775 loudspeaker layouts, used as a SASE source model for channel-based (non object-based) audio."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .spatial import LeopardiPartitioner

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

SUPPORTED_LAYOUTS = tuple(sorted(list(LOUDSPEAKER_LAYOUTS.keys()) + ["foa-ambix"]))

_FRAME_CHUNK_SIZE = 1024


def _build_foa_to_7_1_matrix_t() -> np.ndarray:
    channels_7_1 = LOUDSPEAKER_LAYOUTS["7.1"]
    n_speakers = len(channels_7_1)
    a0 = 1.0
    a1 = 1.0 / np.sqrt(2.0)

    D = np.zeros((n_speakers, 4), dtype=np.float64)
    for i, (name, az_deg, _) in enumerate(channels_7_1):
        if name == "LFE":
            continue
        az_rad = np.deg2rad(az_deg)
        D[i, 0] = a0
        D[i, 1] = -a1 * np.sin(az_rad)
        D[i, 2] = 0.0
        D[i, 3] = a1 * np.cos(az_rad)
    return np.ascontiguousarray(D.T)


_FOA_TO_7_1_MATRIX_T = _build_foa_to_7_1_matrix_t()


def decode_foa_to_7_1(foa_signal: np.ndarray) -> np.ndarray:
    """Decode a 4-channel First-Order Ambisonics (FOA) Ambix (ACN/SN3D) signal to 7.1 layout.

    Uses a 2D max-rE weighted sampling decoder onto the 7.1 loudspeaker layout:
    FL (-30 deg), FR (+30 deg), FC (0 deg), LFE (0), BL (-135 deg), BR (+135 deg),
    SL (-90 deg), SR (+90 deg).

    Ambix ACN channel order:
        0: W (omnidirectional)
        1: Y (left-right, positive left)
        2: Z (up-down)
        3: X (front-back)

    Azimuth convention: 0 = front, positive = right.
    """
    if foa_signal.ndim != 2 or foa_signal.shape[1] != 4:
        raise ValueError(
            f"Ambix FOA input signal must have 4 channels (W, Y, Z, X). Got shape {foa_signal.shape}"
        )

    return np.asarray(foa_signal, dtype=np.float64) @ _FOA_TO_7_1_MATRIX_T


def compute_sase_from_layout(multichannel_signal: np.ndarray, sample_rate: int,
                              layout: str, window_size: int, hop_length: int,
                              num_bins: int = 64, include_lfe: bool = False,
                              channel_order: Optional[List[str]] = None,
                              start_ms: float = 0.0) -> pd.DataFrame:
    """SASE time series for a channel-based signal, using each channel's fixed layout position as its source."""
    if layout == "foa-ambix":
        multichannel_signal = decode_foa_to_7_1(multichannel_signal)
        layout = "7.1"
        channel_order = None

    if layout not in LOUDSPEAKER_LAYOUTS:
        raise ValueError(f"Unknown layout '{layout}'. Available: {list(SUPPORTED_LAYOUTS)}")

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

    n_samples = multichannel_signal.shape[0]
    num_frames = max(0, (n_samples - window_size) // hop_length + 1)
    if num_frames == 0:
        return pd.DataFrame({'timestamp_ms': [], 'sase': []})

    partitioner = LeopardiPartitioner(num_bins)
    active_bin_ids = np.array(
        [partitioner.find_bin_for_point(az, el) for az, el in active_positions],
        dtype=np.intp,
    )
    unique_bins, inverse_idx = np.unique(active_bin_ids, return_inverse=True)
    needs_bin_merge = unique_bins.size != active_bin_ids.size
    if needs_bin_merge:
        agg_matrix = np.zeros((active_bin_ids.size, unique_bins.size), dtype=np.float64)
        agg_matrix[np.arange(active_bin_ids.size), inverse_idx] = 1.0

    timestamps = start_ms + (np.arange(num_frames, dtype=np.float64) * hop_length + window_size / 2.0) / sample_rate * 1000.0
    sase_values = np.zeros(num_frames, dtype=np.float64)

    for frame_start in range(0, num_frames, _FRAME_CHUNK_SIZE):
        frame_end = min(num_frames, frame_start + _FRAME_CHUNK_SIZE)
        sample_start = frame_start * hop_length
        sample_end = (frame_end - 1) * hop_length + window_size

        active_chunk = np.array(multichannel_signal[sample_start:sample_end, active_indices], dtype=np.float64, copy=True)
        np.square(active_chunk, out=active_chunk)

        win_view = sliding_window_view(active_chunk, window_size, axis=0)[::hop_length]
        channel_powers = np.sum(win_view, axis=2)

        bin_powers = channel_powers @ agg_matrix if needs_bin_merge else channel_powers
        total_power = np.sum(bin_powers, axis=1, keepdims=True)

        nonzero_rows = total_power[:, 0] > 0.0
        if np.any(nonzero_rows):
            probs = bin_powers[nonzero_rows] / total_power[nonzero_rows]
            with np.errstate(divide='ignore', invalid='ignore'):
                log_probs = np.where(probs > 0.0, np.log2(probs), 0.0)
            sase_values[frame_start:frame_end][nonzero_rows] = np.maximum(
                0.0, -np.sum(probs * log_probs, axis=1)
            )

    return pd.DataFrame({
        'timestamp_ms': timestamps,
        'sase': sase_values,
    })
