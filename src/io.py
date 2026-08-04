import math
import os
import subprocess
import tempfile
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _read_and_resample(audio_path: str, target_sr: int) -> Tuple[np.ndarray, int]:
    if audio_path.lower().endswith('.mp4'):
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_audio = tmp.name
        try:
            subprocess.run([
                'ffmpeg', '-y', '-i', audio_path,
                '-vn', '-acodec', 'pcm_s16le', '-ar', str(target_sr),
                tmp_audio
            ], capture_output=True, check=True)
            signal, sr = sf.read(tmp_audio, always_2d=True)
        finally:
            os.unlink(tmp_audio)
    else:
        signal, sr = sf.read(audio_path, always_2d=True)

    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        signal = resample_poly(signal, target_sr // g, sr // g, axis=0).astype(np.float32)
        sr = target_sr

    return signal, sr


def load_audio(audio_path: str, target_sr: int = 48000) -> Tuple[np.ndarray, int]:
    """Load an audio file, fold to mono and resample to target_sr."""
    signal, sr = _read_and_resample(audio_path, target_sr)

    if signal.shape[1] == 1:
        mono = signal[:, 0]
    else:
        mono = np.mean(signal, axis=1)

    return mono.astype(np.float64), sr


def load_multichannel(audio_path: str, target_sr: int = 48000) -> Tuple[np.ndarray, int]:
    """Load an audio file with all channels intact, resampled to target_sr."""
    signal, sr = _read_and_resample(audio_path, target_sr)
    return signal.astype(np.float64), sr
