import numpy as np
from scipy import signal


def compute_spectral_entropy(audio_signal: np.ndarray, sample_rate: int = 48000,
                              window_length: float = 0.03, freq_range: tuple = (80, 10000),
                              use_power: bool = True) -> float:
    """Shannon entropy of the windowed FFT spectrum within freq_range."""
    window_length_samples = int(window_length * sample_rate)

    if len(audio_signal) < window_length_samples:
        return 0.0

    window_func = signal.windows.hamming(window_length_samples)
    windowed_signal = audio_signal[:window_length_samples] * window_func

    signal_power = np.sum(windowed_signal ** 2)
    if signal_power == 0.0 or np.allclose(windowed_signal, 0.0):
        return 0.0

    fft_size = window_length_samples
    fft_result = np.fft.fft(windowed_signal, n=fft_size)
    magnitude_spectrum = np.abs(fft_result[:fft_size // 2 + 1])

    freqs = np.fft.fftfreq(fft_size, d=1 / sample_rate)
    freq_bins = freqs[:fft_size // 2 + 1]

    freq_low, freq_high = freq_range
    freq_indices = np.where((freq_bins >= freq_low) & (freq_bins <= freq_high))[0]

    if len(freq_indices) == 0:
        return 0.0

    selected_magnitudes = magnitude_spectrum[freq_indices]

    if np.allclose(selected_magnitudes, 0.0):
        return 0.0

    spectral_values = selected_magnitudes ** 2 if use_power else selected_magnitudes
    total = np.sum(spectral_values)
    probabilities = spectral_values / total

    eps = np.finfo(float).eps
    entropy = -np.sum(probabilities * np.log2(probabilities + eps))

    return entropy


def spectral_entropy_num_bins(sample_rate: int, window_length: float, freq_range: tuple) -> int:
    """Number of FFT bins inside freq_range, i.e. the entropy ceiling log2(n"""
    fft_size = int(window_length * sample_rate)
    if fft_size <= 0:
        return 1
    freqs = np.fft.fftfreq(fft_size, d=1 / sample_rate)
    freq_bins = freqs[:fft_size // 2 + 1]
    low, high = freq_range
    return max(1, int(np.sum((freq_bins >= low) & (freq_bins <= high))))
