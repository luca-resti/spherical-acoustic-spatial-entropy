from functools import lru_cache

import numpy as np
from scipy import signal

_ALLCLOSE_ATOL = 1e-8
_EPS = float(np.finfo(float).eps)


@lru_cache(maxsize=32)
def _spectral_params(window_length_samples: int, sample_rate: int, freq_range: tuple):
    window_func = signal.windows.hamming(window_length_samples)
    window_func.flags.writeable = False

    freqs = np.fft.fftfreq(window_length_samples, d=1 / sample_rate)
    freq_bins = freqs[:window_length_samples // 2 + 1]
    freq_low, freq_high = freq_range
    freq_indices = np.where((freq_bins >= freq_low) & (freq_bins <= freq_high))[0]
    freq_indices.flags.writeable = False
    return window_func, freq_indices


def compute_spectral_entropy(audio_signal: np.ndarray, sample_rate: int = 48000,
                              window_length: float = 0.03, freq_range: tuple = (80, 10000),
                              use_power: bool = True) -> float:
    """Shannon entropy of the windowed FFT spectrum within freq_range."""
    window_length_samples = int(window_length * sample_rate)

    if window_length_samples <= 0 or len(audio_signal) < window_length_samples:
        return 0.0

    window_func, freq_indices = _spectral_params(window_length_samples, sample_rate, tuple(freq_range))
    if freq_indices.size == 0:
        return 0.0

    windowed_signal = audio_signal[:window_length_samples] * window_func
    if np.max(np.abs(windowed_signal)) <= _ALLCLOSE_ATOL:
        return 0.0

    fft_result = np.fft.rfft(windowed_signal, n=window_length_samples)
    selected_magnitudes = np.abs(fft_result[freq_indices])

    if np.max(selected_magnitudes) <= _ALLCLOSE_ATOL:
        return 0.0

    spectral_values = selected_magnitudes ** 2 if use_power else selected_magnitudes
    total = np.sum(spectral_values)
    probabilities = spectral_values / total

    entropy = -np.sum(probabilities * np.log2(probabilities + _EPS))
    return entropy


def compute_spectral_entropy_batch(frames: np.ndarray, sample_rate: int,
                                   window_length: float, freq_range: tuple = (80, 10000),
                                   use_power: bool = True) -> np.ndarray:
    """Vectorized spectral entropy over a 2D array of shape (n_frames, n_samples)."""
    n_frames = frames.shape[0]
    out = np.zeros(n_frames, dtype=np.float64)
    window_length_samples = int(window_length * sample_rate)

    if n_frames == 0 or window_length_samples <= 0 or frames.shape[1] < window_length_samples:
        return out

    window_func, freq_indices = _spectral_params(window_length_samples, sample_rate, tuple(freq_range))
    if freq_indices.size == 0:
        return out

    windowed = frames[:, :window_length_samples] * window_func
    active_time = np.max(np.abs(windowed), axis=1) > _ALLCLOSE_ATOL
    if not np.any(active_time):
        return out

    fft_result = np.fft.rfft(windowed[active_time], n=window_length_samples, axis=1)
    selected_magnitudes = np.abs(fft_result[:, freq_indices])
    active_freq = np.max(selected_magnitudes, axis=1) > _ALLCLOSE_ATOL
    if not np.any(active_freq):
        return out

    selected_magnitudes = selected_magnitudes[active_freq]
    spectral_values = selected_magnitudes ** 2 if use_power else selected_magnitudes
    totals = np.sum(spectral_values, axis=1, keepdims=True)
    probabilities = spectral_values / totals
    entropies = -np.sum(probabilities * np.log2(probabilities + _EPS), axis=1)

    active_indices = np.flatnonzero(active_time)[active_freq]
    out[active_indices] = entropies
    return out


def spectral_entropy_num_bins(sample_rate: int, window_length: float, freq_range: tuple) -> int:
    """Number of FFT bins inside freq_range, i.e. the entropy ceiling log2(n"""
    fft_size = int(window_length * sample_rate)
    if fft_size <= 0:
        return 1
    freqs = np.fft.fftfreq(fft_size, d=1 / sample_rate)
    freq_bins = freqs[:fft_size // 2 + 1]
    low, high = freq_range
    return max(1, int(np.sum((freq_bins >= low) & (freq_bins <= high))))
