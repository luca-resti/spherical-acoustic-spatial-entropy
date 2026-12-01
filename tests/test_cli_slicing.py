import json
import subprocess

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.cli import main
from src.io import load_audio, load_multichannel


def test_load_audio_start_and_duration_wav(tmp_path):
    sr = 48000
    signal = np.concatenate([
        np.full(sr // 2, 0.1, dtype=np.float32),
        np.full(sr, 0.5, dtype=np.float32),
        np.full(sr // 2, 0.9, dtype=np.float32),
    ])
    wav_path = tmp_path / "test.wav"
    sf.write(str(wav_path), signal, sr)

    chunk, out_sr = load_audio(str(wav_path), target_sr=sr, start_sec=0.5, duration_sec=1.0)
    assert out_sr == sr
    assert chunk.shape == (sr,)
    assert np.allclose(chunk, 0.5, atol=1e-4)


def test_load_multichannel_start_and_duration_with_resampling(tmp_path):
    native_sr = 24000
    target_sr = 48000
    n_half = native_sr // 2
    ch0 = np.concatenate([np.full(n_half, 0.1), np.full(n_half, 0.4), np.full(n_half, 0.8)])
    ch1 = np.concatenate([np.full(n_half, -0.1), np.full(n_half, -0.4), np.full(n_half, -0.8)])
    signal = np.column_stack([ch0, ch1]).astype(np.float32)

    wav_path = tmp_path / "stereo_24k.wav"
    sf.write(str(wav_path), signal, native_sr)

    chunk, out_sr = load_multichannel(
        str(wav_path), target_sr=target_sr, start_sec=0.5, duration_sec=0.5
    )
    assert out_sr == target_sr
    assert chunk.shape == (target_sr // 2, 2)
    # Interior samples avoid resample_poly edge transients
    assert np.allclose(chunk[100:-100, 0], 0.4, atol=1e-3)
    assert np.allclose(chunk[100:-100, 1], -0.4, atol=1e-3)


def test_load_audio_start_past_eof_returns_empty(tmp_path):
    sr = 48000
    wav_path = tmp_path / "short.wav"
    sf.write(str(wav_path), np.zeros(sr, dtype=np.float32), sr)

    chunk, out_sr = load_audio(str(wav_path), target_sr=sr, start_sec=5.0, duration_sec=1.0)
    assert out_sr == sr
    assert chunk.shape == (0,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_sec": -0.5},
        {"duration_sec": 0.0},
        {"duration_sec": -1.0},
    ],
)
def test_load_audio_invalid_start_or_duration_raises(tmp_path, kwargs):
    wav_path = tmp_path / "short.wav"
    sf.write(str(wav_path), np.zeros(4800, dtype=np.float32), 48000)

    with pytest.raises(ValueError):
        load_audio(str(wav_path), **kwargs)


def test_load_audio_mp4_start_and_duration(tmp_path):
    sr = 48000
    t_first = np.zeros(sr, dtype=np.float32)
    t_second = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(sr) / sr).astype(np.float32)
    wav_path = tmp_path / "src.wav"
    mp4_path = tmp_path / "src.mp4"
    sf.write(str(wav_path), np.concatenate([t_first, t_second]), sr)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-c:a", "aac", str(mp4_path)],
        capture_output=True,
        check=True,
    )

    chunk, out_sr = load_audio(str(mp4_path), target_sr=sr, start_sec=1.0, duration_sec=0.5)
    assert out_sr == sr
    assert abs(len(chunk) - sr // 2) <= 2048  # AAC frame rounding tolerance
    assert np.sqrt(np.mean(chunk ** 2)) > 0.2


def test_cli_ss_and_t_slices_audio_and_offsets_timestamps(tmp_path):
    sr = 48000
    rng = np.random.default_rng(42)
    silence = np.zeros(sr, dtype=np.float32)
    noise = rng.normal(0, 0.2, sr).astype(np.float32)
    wav_path = tmp_path / "two_sec.wav"
    sf.write(str(wav_path), np.concatenate([silence, noise]), sr)

    out_csv = tmp_path / "slice.csv"
    ret = main([str(wav_path), "-ss", "1.0", "-t", "0.5", "-o", str(out_csv)])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert df["timestamp_ms"].iloc[0] == pytest.approx(1015.0)
    assert df["timestamp_ms"].iloc[-1] == pytest.approx(1485.0)
    assert (df["spectral_entropy"] > 0.0).all()


def test_cli_ss_hhmmss_and_foa_layout(tmp_path):
    sr = 48000
    signal = np.zeros((2 * sr, 4), dtype=np.float32)
    signal[:, 0] = 0.5
    signal[:, 3] = 0.5
    wav_path = tmp_path / "foa_2s.wav"
    sf.write(str(wav_path), signal, sr)

    out_csv = tmp_path / "foa_slice.csv"
    ret = main([
        str(wav_path),
        "--layout", "foa-ambix",
        "-ss", "00:00:01",
        "-t", "0.5",
        "-o", str(out_csv),
    ])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert df["timestamp_ms"].iloc[0] == pytest.approx(1015.0)
    assert not df["sase"].isna().any()


def test_cli_ss_aligns_with_metadata_timestamps(tmp_path):
    sr = 48000
    wav_path = tmp_path / "mono_2s.wav"
    sf.write(str(wav_path), np.ones(2 * sr, dtype=np.float32) * 0.1, sr)

    entries = []
    for t_ms in range(0, 2001, 10):
        if t_ms < 1000:
            sources = [{"azimuth_deg": 0.0, "elevation_deg": 0.0, "dry_power_distance_weighted": 1.0}]
        else:
            sources = [
                {"azimuth_deg": 0.0, "elevation_deg": 0.0, "dry_power_distance_weighted": 1.0},
                {"azimuth_deg": 180.0, "elevation_deg": 0.0, "dry_power_distance_weighted": 1.0},
            ]
        entries.append({"timestamp_ms": float(t_ms), "sources": sources})

    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps({"sase_compliant": True, "entries": entries}))

    out_csv = tmp_path / "meta_slice.csv"
    ret = main([
        str(wav_path),
        "--metadata", str(meta_path),
        "-ss", "1",
        "-t", "0.5",
        "-o", str(out_csv),
    ])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert (df["sase"] > 0.5).all()


@pytest.mark.parametrize(
    "bad_args",
    [["-ss", "-1"], ["--ss", "-1"], ["-t", "0"], ["-t", "-2.5"], ["-ss", "bad"], ["--ss", "bad"], ["-ss", "nan"], ["-t", "1:2:3:4"]],
)
def test_cli_invalid_ss_or_t_exits_nonzero(tmp_path, capsys, bad_args):
    wav_path = tmp_path / "short.wav"
    sf.write(str(wav_path), np.zeros(4800, dtype=np.float32), 48000)

    with pytest.raises(SystemExit) as exc_info:
        main([str(wav_path), *bad_args])
    assert exc_info.value.code != 0
    err = capsys.readouterr().err
    assert "unrecognized arguments" not in err


@pytest.mark.parametrize("ss_flag", ["-ss", "--ss"])
def test_cli_ss_only_reads_until_eof(tmp_path, ss_flag):
    sr = 48000
    wav_path = tmp_path / "two_sec.wav"
    sf.write(str(wav_path), np.ones(2 * sr, dtype=np.float32) * 0.2, sr)

    out_csv = tmp_path / "ss_only.csv"
    ret = main([str(wav_path), ss_flag, "1.5", "-o", str(out_csv)])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert df["timestamp_ms"].iloc[0] == pytest.approx(1515.0)
    assert df["timestamp_ms"].iloc[-1] == pytest.approx(1985.0)


def test_cli_t_only_reads_from_start(tmp_path):
    sr = 48000
    wav_path = tmp_path / "two_sec.wav"
    sf.write(str(wav_path), np.ones(2 * sr, dtype=np.float32) * 0.2, sr)

    out_csv = tmp_path / "t_only.csv"
    ret = main([str(wav_path), "-t", "0.5", "-o", str(out_csv)])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert df["timestamp_ms"].iloc[0] == pytest.approx(15.0)
    assert df["timestamp_ms"].iloc[-1] == pytest.approx(485.0)


def test_cli_ss_and_t_with_5_1_layout(tmp_path):
    sr = 48000
    rng = np.random.default_rng(7)
    signal = rng.normal(0, 0.2, (2 * sr, 6)).astype(np.float32)
    wav_path = tmp_path / "five_one.wav"
    sf.write(str(wav_path), signal, sr)

    out_csv = tmp_path / "5_1_slice.csv"
    ret = main([str(wav_path), "--layout", "5.1", "-ss", "0.5", "-t", "0.5", "-o", str(out_csv)])
    assert ret == 0

    df = pd.read_csv(out_csv)
    assert len(df) == 48
    assert df["timestamp_ms"].iloc[0] == pytest.approx(515.0)
    assert not df["sase"].isna().any()
