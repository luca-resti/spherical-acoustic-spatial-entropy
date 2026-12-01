import numpy as np
import pytest

from src.layouts import decode_foa_to_7_1


def test_decode_foa_to_7_1_invalid_channels_raises():
    invalid_signal = np.zeros((100, 2))
    with pytest.raises(ValueError, match="Ambix.*4"):
        decode_foa_to_7_1(invalid_signal)


def test_decode_foa_to_7_1_shape_and_lfe_zero():
    signal = np.ones((50, 4))
    decoded = decode_foa_to_7_1(signal)
    assert decoded.shape == (50, 8)
    # Channel 3 is LFE in 7.1 layout
    assert np.allclose(decoded[:, 3], 0.0)


def test_decode_foa_to_7_1_front_source():
    # Source at front (azimuth 0): W=1, Y=0, Z=0, X=1
    # Channel layout: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), SL(6), SR(7)
    signal = np.zeros((10, 4))
    signal[:, 0] = 1.0  # W
    signal[:, 3] = 1.0  # X
    decoded = decode_foa_to_7_1(signal)

    # FC should have the highest power
    power = np.sum(decoded ** 2, axis=0)
    assert np.argmax(power) == 2  # FC
    # Rear speakers should have much lower power than FC
    assert power[4] < power[2]  # BL < FC
    assert power[5] < power[2]  # BR < FC


def test_decode_foa_to_7_1_right_source():
    # Source at right (+90 deg): W=1, Y=-1, Z=0, X=0
    signal = np.zeros((10, 4))
    signal[:, 0] = 1.0  # W
    signal[:, 1] = -1.0  # Y = -sin(90) = -1
    decoded = decode_foa_to_7_1(signal)

    power = np.sum(decoded ** 2, axis=0)
    # SR (index 7) should have higher power than SL (index 6)
    assert power[7] > power[6]
    assert np.argmax(power) == 7


def test_decode_foa_to_7_1_left_source():
    # Source at left (-90 deg): W=1, Y=+1, Z=0, X=0
    signal = np.zeros((10, 4))
    signal[:, 0] = 1.0  # W
    signal[:, 1] = 1.0   # Y = -sin(-90) = +1
    decoded = decode_foa_to_7_1(signal)

    power = np.sum(decoded ** 2, axis=0)
    # SL (index 6) should have higher power than SR (index 7)
    assert power[6] > power[7]
    assert np.argmax(power) == 6


def test_compute_sase_from_layout_foa_ambix():
    from src.layouts import compute_sase_from_layout

    sr = 48000
    n_samples = sr
    signal = np.zeros((n_samples, 4))
    signal[:, 0] = 1.0  # W
    signal[:, 3] = 1.0  # X (front)

    df = compute_sase_from_layout(signal, sr, "foa-ambix", window_size=1440, hop_length=480)
    assert "sase" in df.columns
    assert "timestamp_ms" in df.columns
    assert len(df) > 0


def test_compute_sase_from_layout_foa_ambix_invalid_channels():
    from src.layouts import compute_sase_from_layout

    sr = 48000
    signal = np.zeros((sr, 2))
    with pytest.raises(ValueError):
        compute_sase_from_layout(signal, sr, "foa-ambix", window_size=1440, hop_length=480)


def test_cli_foa_ambix_processing(tmp_path):
    import soundfile as sf
    import pandas as pd
    from src.cli import main

    sr = 48000
    n_samples = sr // 2  # 0.5 sec
    signal = np.zeros((n_samples, 4), dtype=np.float32)
    signal[:, 0] = 0.5  # W
    signal[:, 3] = 0.5  # X

    wav_path = tmp_path / "foa_input.wav"
    sf.write(str(wav_path), signal, sr)

    out_csv = tmp_path / "output.csv"
    ret = main([str(wav_path), "--layout", "foa-ambix", "-o", str(out_csv)])
    assert ret == 0
    assert out_csv.exists()

    df = pd.read_csv(out_csv)
    for col in ["timestamp_ms", "energy_entropy", "spectral_entropy", "sase"]:
        assert col in df.columns
    assert len(df) > 0
    assert not df["sase"].isna().all()
