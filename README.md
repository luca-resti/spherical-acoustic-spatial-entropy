Command-line interface for computing acoustic scene complexity proxy metrics: energy entropy (EE), spectral entropy (SE), and spherical acoustic spatial entropy (SASE).

This repository complements the IEEE Open Journal of Signal Processing paper "Spherical Acoustic Spatial Entropy: Predicting Acoustic Scene Complexity in Virtual Environments". The EE and SE implementations match Erik Jorgensen's reference MATLAB code. See "Acoustic Complexity in Real-World Noise and Effects on Speech Perception for Listeners with Normal Hearing and Hearing Loss" (2022) for details.

## Citation

If you use this code in your work, please cite:

Plain text:

```
L. Resti, A. Gully, M. McLoughlin, G. Kearney and A. Denisova, "Spherical Acoustic Spatial Entropy: Predicting Acoustic Scene Complexity in Virtual Environments," in IEEE Open Journal of Signal Processing, vol. 7, pp. 144-153, 2026, doi: 10.1109/OJSP.2026.3657297.
```

BibTeX:
```bibtex
@article{resti2026spherical,
  title={Spherical Acoustic Spatial Entropy: Predicting Acoustic Scene Complexity in Virtual Environments},
  author={Resti, Luca and Gully, Amelia and McLoughlin, Michael and Kearney, Gavin and Denisova, Alena},
  journal={IEEE Open Journal of Signal Processing},
  year={2026},
  publisher={IEEE}
}
```

## Setup

Requires Python 3.9+ and `pip`. To read `.mp4` files you also need `ffmpeg` in your PATH variable.

```bash
pip install -r requirements.txt
pip install -e .
```

Check the install:

```bash
python -m pytest tests/ -q
sase --help
```

You can also run the CLI without installing the `sase` command:

```bash
python -m src --help
```

## Metrics

metrics use a 30 ms analysis window with a 10 ms hop (which is configurable). Output values are in bits.

- Energy entropy (EE) (`src/energy.py`): entropy of energy across 10 sub-frames inside each window. Range `[0, log2(10)]`.
- Spectral entropy (SE) (`src/spectral.py`): entropy of the power spectrum inside a frequency band (default 80 Hz - 10 kHz). Range `[0, log2(N_bins)]`.
- SPherical Acoustic Spatial Entropy (SASE) (`src/spatial.py`): entropy of source power across equal-area bins on a listener-centered sphere. Range `[0, log2(num_bins)]`.

## SASE input

SASE needs spatial information in the form of source trajectory logs as metadata. Alternatively, provide a fixed loudspeaker layout.

Metadata file (`--metadata trajectory.json`):

```json
{
  "sase_compliant": true,
  "entries": [
    {
      "timestamp_ms": 0.0,
      "sources": [
        {"azimuth_deg": 0.0, "elevation_deg": 0.0, "dry_power_distance_weighted": 1.0}
      ]
    }
  ]
}
```

- `azimuth_deg`: 0 = front, positive = right.
- `elevation_deg`: 0 = ear level, +90 = zenith.
- `dry_power_distance_weighted`: non-negative power per source per timestamp.

Channel-based layouts: (`--layout 5.1`, `--layout 7.1`, or `--layout foa-ambix` for 4-channel First-Order Ambisonics in Ambix ACN/SN3D format decoded internally to 7.1 using a max-rE decoder). Each loudspeaker is treated as a fixed source at its ITU-R BS.775 position. LFE excluded by default. Use `--channel-order` if your file features custom channel ordering.

When `--metadata` or `--layout` are not given, only EE and SE are computed.

## CLI usage

By default, output CSVs are written to `data/outputs/<input_stem>_asc.csv`. `-o` to use a different directory or a specific file path.

Some examples:

```bash
sase input.wav
sase input.wav -o my_output.csv
sase input.wav -o results/
sase input.wav --metadata trajectory.json
sase input_5.1.wav --layout 5.1
sase input_7.1.wav --layout 7.1 --channel-order FL,FR,FC,LFE,SL,SR,BL,BR
sase input_foa.wav --layout foa-ambix
sase input.wav --window-ms 25 --hop-ms 10 --se-freq-low 20 --se-freq-high 8000
sase input.wav -ss 10 -t 5

# process every supported audio file in a directory
sase path/to/audio_files/ --layout 5.1 -o results/
```

Run `sase --help` for the full parameter list.

## Programmatic usage

```python
from src.io import load_audio
from src.pipeline import compute_timeseries
from src.spatial import compute_sase_from_metadata

mono, sr = load_audio("input.wav")
sase_df = compute_sase_from_metadata("trajectory.json")
df = compute_timeseries(mono, sr, window_size=1440, hop_length=480, sase_df=sase_df)
```

## Notes about parameter values

Defaults match Erik Jorgensen's reference implementation of 30 ms window, 10 ms hop, 10 EE sub-frames, 80 Hz-10 kHz SE band.

A few useful considerations:

- Longer windows trade time resolution for frequency resolution.
- More EE sub-frames raise the ceiling (`log2(K)`) but make each sub-frame shorter. too many can add noise.
- A narrower SE band excludes more content and lowers `log2(N_bins)`.
- The default SE ceiling (10 kHz) is suitable for speech-heavy material. For non-speech/environmental audio, increasing `--se-freq-high` toward Nyquist can make more sense.
