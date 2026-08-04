import numpy as np


def compute_energy_entropy(audio_signal: np.ndarray, num_subframes: int = 10) -> float:
    """Shannon entropy of energy spread across num_subframes contiguous sub-frames."""
    total_frame_power = np.sum(audio_signal ** 2)

    subframe_length = len(audio_signal) // num_subframes

    if subframe_length == 0:
        return 0.0

    if len(audio_signal) >= subframe_length * num_subframes:
        frame = audio_signal[:subframe_length * num_subframes]
    else:
        frame = audio_signal

    sub_frames = frame.reshape(subframe_length, num_subframes, order='F')

    eps = np.finfo(float).eps
    s = np.sum(sub_frames ** 2, axis=0) / (total_frame_power + eps)

    entropy = -np.sum(s * np.log2(s + eps))

    return entropy
