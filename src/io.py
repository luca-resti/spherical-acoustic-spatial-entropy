import math
import os
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _validate_slice_args(start_sec: float, duration_sec: Optional[float]) -> None:
    if start_sec < 0:
        raise ValueError(f"start_sec must be >= 0, got {start_sec}")
    if duration_sec is not None and duration_sec <= 0:
        raise ValueError(f"duration_sec must be > 0, got {duration_sec}")


def _read_and_resample(
    audio_path: str,
    target_sr: int,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    _validate_slice_args(start_sec, duration_sec)

    if audio_path.lower().endswith('.mp4'):
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_audio = tmp.name
        try:
            cmd = ['ffmpeg', '-y']
            if start_sec > 0:
                cmd.extend(['-ss', str(start_sec)])
            cmd.extend(['-i', audio_path])
            if duration_sec is not None:
                cmd.extend(['-t', str(duration_sec)])
            cmd.extend(['-vn', '-acodec', 'pcm_s16le', '-ar', str(target_sr), tmp_audio])
            subprocess.run(cmd, capture_output=True, check=True)
            signal, sr = sf.read(tmp_audio, always_2d=True)
        finally:
            os.unlink(tmp_audio)
    else:
        with sf.SoundFile(audio_path) as f:
            sr = f.samplerate
            start_frame = int(round(start_sec * sr))
            if start_frame >= f.frames:
                signal = np.empty((0, f.channels), dtype=np.float64)
            else:
                if start_frame > 0:
                    f.seek(start_frame)
                if duration_sec is not None:
                    frames_to_read = int(round(duration_sec * sr))
                    signal = f.read(frames=frames_to_read, always_2d=True)
                else:
                    signal = f.read(always_2d=True)

    if sr != target_sr:
        if signal.shape[0] > 0:
            g = math.gcd(sr, target_sr)
            signal = resample_poly(signal, target_sr // g, sr // g, axis=0)
        sr = target_sr

    return signal, sr


def load_audio(
    audio_path: str,
    target_sr: int = 48000,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Load an audio file, fold to mono and resample to target_sr."""
    signal, sr = _read_and_resample(
        audio_path, target_sr, start_sec=start_sec, duration_sec=duration_sec
    )

    if signal.shape[1] == 1:
        mono = signal[:, 0]
    else:
        mono = np.mean(signal, axis=1)

    return np.asarray(mono, dtype=np.float64), sr


def load_multichannel(
    audio_path: str,
    target_sr: int = 48000,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Load an audio file with all channels intact, resampled to target_sr."""
    signal, sr = _read_and_resample(
        audio_path, target_sr, start_sec=start_sec, duration_sec=duration_sec
    )
    return np.asarray(signal, dtype=np.float64), sr
