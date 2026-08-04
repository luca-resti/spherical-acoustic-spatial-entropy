import argparse
import sys
from pathlib import Path

from .io import load_audio, load_multichannel
from .layouts import LOUDSPEAKER_LAYOUTS, compute_sase_from_layout
from .pipeline import compute_timeseries
from .spatial import compute_sase_from_metadata
from .windowing import ms_to_samples

SUPPORTED_EXTS = (".wav", ".mp4", ".flac", ".ogg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sase",
        description="Compute acoustic scene complexity proxy time series with the following metrics: "
                     "energy entropy, spectral entropy, and SASE.",
    )
    parser.add_argument("input", help="Path to input audio file or directory")
    parser.add_argument("-o", "--output", default="data/outputs",
                         help="Output CSV path or directory")

    parser.add_argument("--sample-rate", type=int, default=48000,
                         help="Target sample rate in Hz")
    parser.add_argument("--window-ms", type=float, default=30.0,
                         help="Analysis window length in ms")
    parser.add_argument("--hop-ms", type=float, default=10.0,
                         help="hop length in ms")

    parser.add_argument("--ee-subframes", type=int, default=10,
                         help="Number of sub-frames for energy entropy")

    parser.add_argument("--se-freq-low", type=float, default=80.0,
                         help="Spectral entropy band lower cutoff in Hz")
    parser.add_argument("--se-freq-high", type=float, default=10000.0,
                         help="Spectral entropy band higher cutoff in Hz (default is 10000 "
                              "consider increasing towards Nyquist for non-speech dominated/environmental audio)")
    parser.add_argument("--se-magnitude", action="store_true",
                         help="Use magnitude spectrum instead of power spectrum for SE")

    sase_group = parser.add_mutually_exclusive_group()
    sase_group.add_argument("--metadata", default=None,
                             help="Path to SASE source-trajectory metadata JSON")
    sase_group.add_argument("--layout", choices=sorted(LOUDSPEAKER_LAYOUTS), default=None,
                             help="Compute SASE from a fixed loudspeaker layout instead "
                                  "of source metadata (designed for channel-based audio compatibility)")

    parser.add_argument("--include-lfe", action="store_true",
                         help="Include the LFE channel at front-centre when using --layout")
    parser.add_argument("--channel-order", default=None,
                         help="Comma-separated channel names in file order, if the input "
                              "file does not use the default layout channel order "
                              "e.g. FL,FR,FC,LFE,SL,SR,BL,BR")
    parser.add_argument("--sase-bins", type=int, default=64,
                         help="Number of Leopardi spherical partition bins for SASE")

    return parser


def _resolve_input_paths(input_path: str):
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
        if not files:
            raise ValueError(f"No supported audio files found in {input_path}")
        return files
    raise FileNotFoundError(f"Input not found: {input_path}")


def _resolve_output_path(input_path: Path, output_arg: str) -> Path:
    output = Path(output_arg)
    if output.exists() and output.is_dir():
        return output / (input_path.stem + "_asc.csv")
    if output.suffix.lower() == ".csv":
        output.parent.mkdir(parents=True, exist_ok=True)
        return output
    output.mkdir(parents=True, exist_ok=True)
    return output / (input_path.stem + "_asc.csv")


def _process_file(input_path: Path, output_path: Path, args, window_size: int, hop_length: int) -> None:
    if args.metadata:
        sase_df = compute_sase_from_metadata(args.metadata, num_bins=args.sase_bins)
    elif args.layout:
        channel_order = args.channel_order.split(",") if args.channel_order else None
        multichannel_signal, sr = load_multichannel(str(input_path), target_sr=args.sample_rate)
        sase_df = compute_sase_from_layout(
            multichannel_signal, sr, args.layout, window_size, hop_length,
            num_bins=args.sase_bins, include_lfe=args.include_lfe,
            channel_order=channel_order,
        )
    else:
        sase_df = None

    mono_signal, sr = load_audio(str(input_path), target_sr=args.sample_rate)

    df = compute_timeseries(
        mono_signal, sr, window_size, hop_length,
        ee_subframes=args.ee_subframes,
        se_freq_range=(args.se_freq_low, args.se_freq_high),
        se_use_power=not args.se_magnitude,
        sase_df=sase_df,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Wrote {len(df)} frames to {output_path}", file=sys.stderr)
    print(f"  energy_entropy:   [{df['energy_entropy'].min():.3f}, {df['energy_entropy'].max():.3f}]", file=sys.stderr)
    print(f"  spectral_entropy: [{df['spectral_entropy'].min():.3f}, {df['spectral_entropy'].max():.3f}]", file=sys.stderr)
    if 'sase' in df.columns:
        print(f"  sase:             [{df['sase'].min():.3f}, {df['sase'].max():.3f}]", file=sys.stderr)
    elif args.metadata is None and args.layout is None:
        print("  sase: not computed (pass --metadata or --layout params)", file=sys.stderr)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    window_size = ms_to_samples(args.window_ms, args.sample_rate)
    hop_length = ms_to_samples(args.hop_ms, args.sample_rate)

    input_paths = _resolve_input_paths(args.input)

    output_arg_path = Path(args.output)
    single_file_override = (
        output_arg_path.suffix.lower() == ".csv"
        and not (output_arg_path.exists() and output_arg_path.is_dir())
    )
    if single_file_override and len(input_paths) > 1:
        print("Error: a single output CSV file cannot be used with multiple input files", file=sys.stderr)
        return 2

    for input_path in input_paths:
        output_path = _resolve_output_path(input_path, args.output)
        _process_file(input_path, output_path, args, window_size, hop_length)

    return 0


if __name__ == "__main__":
    sys.exit(main())
