import numpy as np
import pytest

from src.layouts import LOUDSPEAKER_LAYOUTS, compute_sase_from_layout


def test_sase_low_when_energy_in_one_channel():
    sr = 48000
    n_samples = sr
    signal = np.zeros((n_samples, 6))
    rng = np.random.default_rng(0)
    signal[:, 0] = rng.normal(0, 1.0, n_samples)  # all energy in FL

    df = compute_sase_from_layout(signal, sr, "5.1", window_size=1440, hop_length=480)
    assert (df['sase'] < 0.3).all()


def test_sase_high_when_energy_spread():
    sr = 48000
    n_samples = sr
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 1.0, (n_samples, 6))

    df = compute_sase_from_layout(signal, sr, "5.1", window_size=1440, hop_length=480)
    assert df['sase'].mean() > 1.0


def test_sase_lfe_excluded_by_default():
    sr = 48000
    n_samples = sr
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 1.0, (n_samples, 6))
    signal[:, 3] *= 100  # boost LFE massively

    df_no_lfe = compute_sase_from_layout(signal, sr, "5.1", 1440, 480, include_lfe=False)
    df_lfe = compute_sase_from_layout(signal, sr, "5.1", 1440, 480, include_lfe=True)

    # With LFE dominating and included, entropy should collapse toward the
    # LFE's single bin; without it, entropy reflects the other 4 channels.
    assert df_lfe['sase'].mean() < df_no_lfe['sase'].mean()


def test_sase_channel_count_mismatch_raises():
    sr = 48000
    signal = np.zeros((sr, 4))
    with pytest.raises(ValueError):
        compute_sase_from_layout(signal, sr, "5.1", 1440, 480)


def test_sase_unknown_layout_raises():
    sr = 48000
    signal = np.zeros((sr, 6))
    with pytest.raises(ValueError):
        compute_sase_from_layout(signal, sr, "9.1", 1440, 480)


def test_sase_layouts_defined():
    assert "5.1" in LOUDSPEAKER_LAYOUTS
    assert "7.1" in LOUDSPEAKER_LAYOUTS
    assert len(LOUDSPEAKER_LAYOUTS["5.1"]) == 6
    assert len(LOUDSPEAKER_LAYOUTS["7.1"]) == 8
