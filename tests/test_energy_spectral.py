import numpy as np

from src.energy import compute_energy_entropy
from src.spectral import compute_spectral_entropy, spectral_entropy_num_bins


def test_energy_entropy_impulse_is_low():
    frame = np.zeros(1440)
    frame[0:10] = 1.0
    ee = compute_energy_entropy(frame, num_subframes=10)
    assert ee < 0.1


def test_energy_entropy_uniform_is_high():
    rng = np.random.default_rng(0)
    frame = rng.normal(0, 1.0, 1440)
    ee = compute_energy_entropy(frame, num_subframes=10)
    assert ee > np.log2(10) * 0.8


def test_energy_entropy_within_bounds():
    rng = np.random.default_rng(1)
    frame = rng.normal(0, 1.0, 1440)
    ee = compute_energy_entropy(frame, num_subframes=10)
    assert 0.0 <= ee <= np.log2(10) + 1e-9


def test_spectral_entropy_silence():
    frame = np.zeros(1440)
    se = compute_spectral_entropy(frame, sample_rate=48000)
    assert se == 0.0


def test_spectral_entropy_tone_is_low():
    sr = 48000
    t = np.arange(1440) / sr
    frame = np.sin(2 * np.pi * 1000 * t)
    se = compute_spectral_entropy(frame, sample_rate=sr)
    num_bins = spectral_entropy_num_bins(sr, 0.03, (80, 10000))
    assert se < np.log2(num_bins) * 0.3


def test_spectral_entropy_noise_is_high():
    rng = np.random.default_rng(2)
    frame = rng.normal(0, 1.0, 1440)
    se = compute_spectral_entropy(frame, sample_rate=48000)
    num_bins = spectral_entropy_num_bins(48000, 0.03, (80, 10000))
    assert se > np.log2(num_bins) * 0.6


def test_spectral_entropy_power_differs_from_magnitude():
    rng = np.random.default_rng(3)
    frame = rng.normal(0, 1.0, 1440)
    se_power = compute_spectral_entropy(frame, sample_rate=48000, use_power=True)
    se_mag = compute_spectral_entropy(frame, sample_rate=48000, use_power=False)
    assert se_power != se_mag
