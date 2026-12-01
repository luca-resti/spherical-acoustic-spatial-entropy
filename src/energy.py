import numpy as np

_EPS = float(np.finfo(float).eps)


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

    s = np.sum(sub_frames ** 2, axis=0) / (total_frame_power + _EPS)

    entropy = -np.sum(s * np.log2(s + _EPS))

    return entropy


def compute_energy_entropy_batch(frames: np.ndarray, num_subframes: int = 10) -> np.ndarray:
    """Vectorized energy entropy over a 2D array of shape (n_frames, n_samples)."""
    n_frames, n_samples = frames.shape
    subframe_length = n_samples // num_subframes
    if subframe_length == 0 or n_frames == 0:
        return np.zeros(n_frames, dtype=np.float64)

    total_frame_power = np.sum(frames ** 2, axis=1, keepdims=True)
    usable = subframe_length * num_subframes
    sub_frames = frames[:, :usable].reshape(n_frames, num_subframes, subframe_length)

    s = np.sum(sub_frames ** 2, axis=2) / (total_frame_power + _EPS)
    return -np.sum(s * np.log2(s + _EPS), axis=1)
