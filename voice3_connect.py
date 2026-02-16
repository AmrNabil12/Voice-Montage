from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Map common file extensions to libsndfile format names.
AUDIO_EXTENSION_TO_FORMAT = {
    ".wav": "WAV",
    ".flac": "FLAC",
    ".ogg": "OGG",
    ".oga": "OGG",
    ".opus": "OGG",
    ".aif": "AIFF",
    ".aiff": "AIFF",
    ".au": "AU",
    ".caf": "CAF",
    ".w64": "W64",
    ".rf64": "RF64",
    ".raw": "RAW",
    ".mp3": "MP3",
}


@dataclass(frozen=True)
class Region:
    """Half-open sample interval [start, end)."""

    start: int
    end: int

    @property
    def length(self) -> int:
        """Return interval length in samples."""
        return self.end - self.start


def format_timestamp(seconds: float) -> str:
    """Format seconds as M:SS.mmm (or H:MM:SS.mmm when needed)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - (hours * 3600 + minutes * 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes}:{secs:06.3f}"


def safe_console_text(value: object) -> str:
    """Convert text to an ASCII-safe representation for non-UTF terminals."""
    text = str(value)
    return text.encode("unicode_escape", errors="backslashreplace").decode("ascii")


def find_true_runs(mask: np.ndarray) -> list[Region]:
    """Return all contiguous True regions from a 1D boolean mask."""
    if mask.ndim != 1:
        raise ValueError("Mask must be a 1D array.")
    if mask.size == 0:
        return []

    padded = np.concatenate(([False], mask, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [Region(int(s), int(e)) for s, e in zip(starts, ends)]


def detect_connected_parts(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float,
    min_silence_sec: float,
    analysis_mode: str,
    channel_index: int,
) -> tuple[list[Region], list[Region], float, int, str, int | None]:
    """
    Detect connected voice parts using threshold + minimum-silence splitting.

    A split occurs at any run where signal stays <= threshold for at least
    `min_silence_sec`.
    """
    if audio.ndim != 2:
        raise ValueError("Audio must be a 2D array with shape (samples, channels).")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    # Convert dB threshold to linear amplitude and compute minimum run length.
    threshold_linear = 10.0 ** (threshold_db / 20.0)
    min_silence_samples = int(np.ceil(min_silence_sec * sample_rate))
    min_silence_samples = max(1, min_silence_samples)

    abs_audio = np.abs(audio)

    # Select the signal used for silence detection.
    analysis_used: str
    selected_channel: int | None = None
    if analysis_mode == "maxabs":
        # One frame is treated as active if any channel exceeds threshold.
        frame_level = np.max(abs_audio, axis=1)
        analysis_used = "maxabs across channels"
    elif analysis_mode == "channel":
        if channel_index < 0 or channel_index >= audio.shape[1]:
            raise ValueError(
                f"--channel-index {channel_index} is out of range for "
                f"{audio.shape[1]} channel(s)."
            )
        frame_level = abs_audio[:, channel_index]
        selected_channel = channel_index
        analysis_used = f"channel {channel_index}"
    elif analysis_mode == "auto":
        if audio.shape[1] == 1:
            frame_level = abs_audio[:, 0]
            selected_channel = 0
            analysis_used = "channel 0 (auto; mono input)"
        else:
            best_idx = 0
            best_score = (-1, -1, -1)
            for ch in range(audio.shape[1]):
                low_mask_ch = abs_audio[:, ch] <= threshold_linear
                silences_ch = [
                    run
                    for run in find_true_runs(low_mask_ch)
                    if run.length >= min_silence_samples
                ]
                score = (
                    len(silences_ch),
                    sum(r.length for r in silences_ch),
                    -ch,
                )
                if score > best_score:
                    best_score = score
                    best_idx = ch
            frame_level = abs_audio[:, best_idx]
            selected_channel = best_idx
            analysis_used = (
                f"channel {best_idx} (auto-selected by long-silence coverage)"
            )
    else:
        raise ValueError(f"Unknown analysis mode: {analysis_mode}")

    # Low-level mask: True where frame is below/equal threshold.
    low_mask = frame_level <= threshold_linear

    # Keep only low-level runs long enough to count as theoretical silence.
    long_silence_regions = [
        run for run in find_true_runs(low_mask) if run.length >= min_silence_samples
    ]

    # Connected parts are the complementary regions between long silences.
    parts: list[Region] = []
    cursor = 0
    for silence in long_silence_regions:
        if silence.start > cursor:
            parts.append(Region(cursor, silence.start))
        cursor = silence.end
    if cursor < audio.shape[0]:
        parts.append(Region(cursor, audio.shape[0]))

    return (
        parts,
        long_silence_regions,
        threshold_linear,
        min_silence_samples,
        analysis_used,
        selected_channel,
    )


def rebuild_with_fixed_silence(
    audio: np.ndarray,
    parts: list[Region],
    pure_silence_samples: int,
) -> tuple[np.ndarray, list[Region], list[Region]]:
    """Rebuild audio with fixed zero gaps between connected parts."""
    channels = audio.shape[1]
    pure_gap = np.zeros((pure_silence_samples, channels), dtype=audio.dtype)

    pieces: list[np.ndarray] = []
    output_parts: list[Region] = []
    output_gaps: list[Region] = []
    cursor = 0

    # Append each connected part, then insert one fixed pure-silence gap.
    for idx, part in enumerate(parts):
        clip = audio[part.start : part.end]
        part_start = cursor
        pieces.append(clip)
        cursor += clip.shape[0]
        output_parts.append(Region(part_start, cursor))

        if idx < len(parts) - 1:
            gap_start = cursor
            pieces.append(pure_gap.copy())
            cursor += pure_silence_samples
            output_gaps.append(Region(gap_start, cursor))

    if not pieces:
        return np.zeros((0, channels), dtype=audio.dtype), output_parts, output_gaps

    return np.vstack(pieces), output_parts, output_gaps


def add_edge_pure_silence(
    audio: np.ndarray,
    leading_samples: int,
    trailing_samples: int,
) -> np.ndarray:
    """Add pure zero-valued silence at the beginning and end of an audio array."""
    channels = audio.shape[1]
    pieces: list[np.ndarray] = []

    if leading_samples > 0:
        pieces.append(np.zeros((leading_samples, channels), dtype=audio.dtype))
    pieces.append(audio)
    if trailing_samples > 0:
        pieces.append(np.zeros((trailing_samples, channels), dtype=audio.dtype))

    if not pieces:
        return np.zeros((0, channels), dtype=audio.dtype)
    return np.vstack(pieces)


def shift_regions(regions: list[Region], offset_samples: int) -> list[Region]:
    """Shift region coordinates by a fixed sample offset."""
    if offset_samples == 0:
        return regions
    return [
        Region(region.start + offset_samples, region.end + offset_samples)
        for region in regions
    ]


def verify_pure_silence_gaps(
    audio: np.ndarray,
    gaps: list[Region],
    expected_samples: int,
    sample_rate: int,
) -> list[str]:
    """Validate that each output gap is exactly expected length and all zeros."""
    issues: list[str] = []
    for idx, gap in enumerate(gaps, start=1):
        gap_data = audio[gap.start : gap.end]
        duration = gap.length / sample_rate
        if gap.length != expected_samples:
            issues.append(
                f"Gap {idx} length mismatch: {gap.length} samples ({duration:.6f}s), "
                f"expected {expected_samples} samples."
            )
        if gap_data.size == 0 or not np.all(gap_data == 0.0):
            issues.append(f"Gap {idx} is not pure silence (contains non-zero samples).")
    return issues


def verify_edge_pure_silence(
    audio: np.ndarray,
    leading_samples: int,
    trailing_samples: int,
) -> list[str]:
    """Validate leading/trailing pure-silence padding zones."""
    issues: list[str] = []
    total_samples = audio.shape[0]

    if leading_samples > 0:
        if total_samples < leading_samples:
            issues.append(
                f"Leading silence length mismatch: output has only {total_samples} samples, "
                f"expected at least {leading_samples}."
            )
        else:
            leading_data = audio[:leading_samples]
            if not np.all(leading_data == 0.0):
                issues.append("Leading silence is not pure (contains non-zero samples).")

    if trailing_samples > 0:
        if total_samples < trailing_samples:
            issues.append(
                f"Trailing silence length mismatch: output has only {total_samples} samples, "
                f"expected at least {trailing_samples}."
            )
        else:
            trailing_data = audio[total_samples - trailing_samples : total_samples]
            if not np.all(trailing_data == 0.0):
                issues.append("Trailing silence is not pure (contains non-zero samples).")

    return issues


def report_regions(title: str, regions: list[Region], sample_rate: int) -> None:
    """Print a list of regions using timestamp formatting."""
    print(title)
    if not regions:
        print("  (none)")
        return
    for i, region in enumerate(regions, start=1):
        t0 = region.start / sample_rate
        t1 = region.end / sample_rate
        print(
            f"  {i:03d}. {format_timestamp(t0)} -> {format_timestamp(t1)} "
            f"(duration={t1 - t0:.3f}s)"
        )


def detect_extension(path: Path) -> str:
    """Return lowercase extension, or '<none>' when no suffix exists."""
    return path.suffix.lower() if path.suffix else "<none>"


def resolve_output_path_with_extension_policy(
    requested_output: Path | None,
) -> tuple[Path, str | None]:
    """
    Resolve output path with extension policy.

    - Output format is always MP3.
    - If --output is omitted: use output/out.mp3.
    - If --output is provided with non-mp3 extension: force .mp3.
    """
    target_ext = ".mp3"

    if requested_output is None:
        return Path("output/out.mp3"), "Using default output name 'output/out.mp3'."

    output_path = requested_output
    if output_path.suffix.lower() == target_ext:
        return output_path, None

    fixed_path = output_path.with_suffix(target_ext)
    from_ext = output_path.suffix or "<none>"
    note = f"Output extension forced for MP3 export: '{from_ext}' -> '{target_ext}'."
    return fixed_path, note


def pick_default_input() -> Path:
    """Pick first decodable audio file from ./input, preferring known extensions."""
    input_dir = Path("input")
    if not input_dir.exists():
        raise FileNotFoundError(
            "Input directory './input' does not exist. Pass --input to specify a file."
        )

    files = sorted((p for p in input_dir.iterdir() if p.is_file()), key=lambda p: p.name.lower())
    if not files:
        raise FileNotFoundError(
            "No files found in ./input. Pass --input to specify an audio file."
        )

    known = [p for p in files if detect_extension(p) in AUDIO_EXTENSION_TO_FORMAT]
    unknown = [p for p in files if p not in known]
    candidates = known + unknown

    for candidate in candidates:
        try:
            sf.info(str(candidate))
            return candidate
        except RuntimeError:
            continue

    if known:
        supported = ", ".join(sorted(AUDIO_EXTENSION_TO_FORMAT))
        raise FileNotFoundError(
            "No decodable audio file found in ./input. "
            f"Tried known extensions: {supported}."
        )
    raise FileNotFoundError(
        "No decodable audio file found in ./input. Pass --input to specify a file."
    )


def choose_output_subtype(
    input_format: str,
    input_subtype: str,
    output_path: Path,
) -> str | None:
    """Pick a subtype compatible with the output container format."""
    output_format = AUDIO_EXTENSION_TO_FORMAT.get(detect_extension(output_path))
    if output_format is None:
        return None

    available_formats = sf.available_formats()
    if output_format not in available_formats:
        return None

    available_subtypes = sf.available_subtypes(output_format)
    if output_format == input_format and input_subtype in available_subtypes:
        return input_subtype

    default_subtype = sf.default_subtype(output_format)
    if default_subtype is not None:
        return default_subtype

    if available_subtypes:
        return next(iter(available_subtypes))

    return None


def parse_args() -> argparse.Namespace:
    """Define and parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Split audio into connected parts using threshold-based theoretical silence, "
            "then force 0.5s pure silence between adjacent parts."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input audio file (wav/mp3/etc). Default: first decodable file in ./input",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output file path. Final output is always MP3 (.mp3), "
            "and non-mp3 extensions are auto-corrected."
        ),
    )
    parser.add_argument(
        "--threshold-db",
        type=float,
        default=-72.0,
        help="Amplitude threshold in dBFS for theoretical silence detection.",
    )
    parser.add_argument(
        "--split-silence-sec",
        type=float,
        default=0.35,
        help=(
            "Minimum consecutive time below threshold used to split connected parts."
        ),
    )
    parser.add_argument(
        "--min-silence-sec",
        type=float,
        default=0.5,
        help="Pure-silence gap duration inserted between connected parts.",
    )
    parser.add_argument(
        "--leading-silence-sec",
        type=float,
        default=2.0,
        help="Pure silence added at the beginning of the output record.",
    )
    parser.add_argument(
        "--trailing-silence-sec",
        type=float,
        default=2.0,
        help="Pure silence added at the end of the output record.",
    )
    parser.add_argument(
        "--analysis-mode",
        choices=["auto", "maxabs", "channel"],
        default="auto",
        help=(
            "Signal used for silence detection: auto-select channel, maxabs across channels, "
            "or a specific channel."
        ),
    )
    parser.add_argument(
        "--channel-index",
        type=int,
        default=0,
        help="Channel index used when --analysis-mode channel.",
    )
    parser.add_argument(
        "--example-start",
        type=float,
        default=45.8,
        help="Example interval start time (seconds) for overlap check.",
    )
    parser.add_argument(
        "--example-end",
        type=float,
        default=48.6,
        help="Example interval end time (seconds) for overlap check.",
    )
    return parser.parse_args()


def resolve_writable_output_path(requested_output: Path) -> tuple[Path, str | None]:
    """Return a writable output path, falling back to current directory if needed."""
    parent = requested_output.parent if str(requested_output.parent) else Path(".")
    warning: str | None = None

    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        fallback = Path(requested_output.name)
        warning = (
            f"Could not create output directory '{parent}' ({exc}). "
            f"Falling back to '{fallback}'."
        )
        return fallback, warning

    if not os.access(parent, os.W_OK):
        fallback = Path(requested_output.name)
        warning = (
            f"Directory '{parent}' is not writable. "
            f"Falling back to '{fallback}'."
        )
        return fallback, warning

    return requested_output, None


def main() -> None:
    """Run full pipeline: load -> detect -> rebuild -> save -> diagnose."""
    # Resolve input/output paths from arguments.
    args = parse_args()
    input_path = args.input if args.input is not None else pick_default_input()
    output_path, output_extension_note = resolve_output_path_with_extension_policy(
        args.output
    )
    output_path, output_warning = resolve_writable_output_path(output_path)

    # Load input audio as float32 with explicit channel dimension.
    audio, sample_rate = sf.read(str(input_path), always_2d=True, dtype="float32")
    if audio.shape[0] == 0:
        raise ValueError("Input file has no samples.")

    # Analyze original record and detect connected parts/silences.
    info = sf.info(str(input_path))
    input_extension = detect_extension(input_path)
    output_extension = detect_extension(output_path)
    (
        parts,
        theoretical_silences,
        threshold_linear,
        split_silence_samples,
        analysis_used,
        selected_channel,
    ) = detect_connected_parts(
        audio=audio,
        sample_rate=sample_rate,
        threshold_db=args.threshold_db,
        min_silence_sec=args.split_silence_sec,
        analysis_mode=args.analysis_mode,
        channel_index=args.channel_index,
    )

    pure_silence_samples = int(round(args.min_silence_sec * sample_rate))
    pure_silence_samples = max(1, pure_silence_samples)
    leading_silence_samples = max(0, int(round(args.leading_silence_sec * sample_rate)))
    trailing_silence_samples = max(0, int(round(args.trailing_silence_sec * sample_rate)))

    # Build processed audio by normalizing all inter-part gaps to fixed pure silence.
    processed_audio, output_parts, output_gaps = rebuild_with_fixed_silence(
        audio=audio,
        parts=parts,
        pure_silence_samples=pure_silence_samples,
    )
    # Final post-processing step: add edge silence after all internal processing.
    processed_audio = add_edge_pure_silence(
        audio=processed_audio,
        leading_samples=leading_silence_samples,
        trailing_samples=trailing_silence_samples,
    )
    output_parts = shift_regions(output_parts, leading_silence_samples)
    output_gaps = shift_regions(output_gaps, leading_silence_samples)

    # Write output with a subtype that is valid for the chosen output format.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(output_path),
        processed_audio,
        sample_rate,
        format="MP3",
        subtype="MPEG_LAYER_III",
        bitrate_mode="CONSTANT",
        compression_level=0.0,
    )
    output_subtype = "MPEG_LAYER_III (CONSTANT, target 320 kbps)"

    # Re-load output so diagnostics reflect actual saved data.
    written_audio, written_sr = sf.read(str(output_path), always_2d=True, dtype="float32")
    if written_sr != sample_rate:
        raise ValueError(
            f"Sample rate changed unexpectedly: input={sample_rate}, output={written_sr}."
        )
    written_duration_sec = written_audio.shape[0] / sample_rate
    output_bitrate_kbps_approx = 0.0
    if written_duration_sec > 0:
        output_bitrate_kbps_approx = (
            output_path.stat().st_size * 8.0 / written_duration_sec / 1000.0
        )

    # Verify strict pure-silence requirements on processed samples (pre-encoding).
    gap_issues = verify_pure_silence_gaps(
        audio=processed_audio,
        gaps=output_gaps,
        expected_samples=pure_silence_samples,
        sample_rate=sample_rate,
    )
    edge_issues = verify_edge_pure_silence(
        audio=processed_audio,
        leading_samples=leading_silence_samples,
        trailing_samples=trailing_silence_samples,
    )

    output_analysis_mode = args.analysis_mode
    output_channel_index = args.channel_index
    if args.analysis_mode == "auto" and selected_channel is not None:
        output_analysis_mode = "channel"
        output_channel_index = selected_channel

    # Re-detect connected parts in output for final count checks.
    written_parts, _, _, _, written_analysis_used, _ = detect_connected_parts(
        audio=written_audio,
        sample_rate=sample_rate,
        threshold_db=args.threshold_db,
        min_silence_sec=args.split_silence_sec,
        analysis_mode=output_analysis_mode,
        channel_index=output_channel_index,
    )

    # Optional check requested by the provided example interval.
    example_has_overlap = False
    for s in theoretical_silences:
        s0 = s.start / sample_rate
        s1 = s.end / sample_rate
        if s1 > args.example_start and s0 < args.example_end:
            example_has_overlap = True
            break

    # Human-readable report.
    print("=== Voice Connectivity Report ===")
    print(f"Input file: {safe_console_text(input_path)}")
    print(f"Input extension: {input_extension}")
    print(f"Input decoded format: {info.format}/{info.subtype}")
    print(f"Output file: {safe_console_text(output_path)}")
    print(f"Output extension: {output_extension}")
    if output_extension_note is not None:
        print(f"Output extension note: {output_extension_note}")
    print(
        "Output write subtype: "
        + (output_subtype if output_subtype is not None else "library default")
    )
    print(f"Output bitrate (approx): {output_bitrate_kbps_approx:.1f} kbps")
    if output_warning is not None:
        print(f"Output path warning: {output_warning}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Threshold: {args.threshold_db:.1f} dBFS (linear={threshold_linear:.8f})")
    print(f"Detection signal: {analysis_used}")
    print(
        f"Minimum theoretical silence for split: {args.split_silence_sec:.3f}s "
        f"({split_silence_samples} samples)"
    )
    print(
        f"Leading pure silence: {args.leading_silence_sec:.3f}s "
        f"({leading_silence_samples} samples)"
    )
    print(
        f"Trailing pure silence: {args.trailing_silence_sec:.3f}s "
        f"({trailing_silence_samples} samples)"
    )
    print()

    report_regions("Connected parts detected in original record:", parts, sample_rate)
    print()
    report_regions(
        "Theoretical silence regions (<= threshold for >= min duration):",
        theoretical_silences,
        sample_rate,
    )
    print()

    print("=== Output Diagnosis ===")
    print(f"Connected parts in output: {len(written_parts)}")
    print(f"Gaps between consecutive parts: {len(output_gaps)}")
    print(f"Output detection signal: {written_analysis_used}")
    print(
        f"Required pure silence per gap: {args.min_silence_sec:.3f}s "
        f"({pure_silence_samples} samples)"
    )
    if gap_issues:
        print("Gap verification: FAIL")
        for issue in gap_issues:
            print(f"  - {issue}")
    else:
        print("Gap verification: PASS (each inter-part gap is pure 0-value silence).")

    if edge_issues:
        print("Edge silence verification: FAIL")
        for issue in edge_issues:
            print(f"  - {issue}")
    else:
        print("Edge silence verification: PASS (leading and trailing zones are pure silence).")

    if len(written_parts) != len(parts):
        print(
            "Connected-part-count check: WARN "
            f"(original={len(parts)}, output={len(written_parts)})"
        )
    else:
        print(f"Connected-part-count check: PASS ({len(parts)} parts)")

    print()
    print(
        "Example interval check "
        f"({args.example_start:.1f}s to {args.example_end:.1f}s): "
        + ("OVERLAP FOUND" if example_has_overlap else "NO OVERLAP FOUND")
    )


if __name__ == "__main__":
    main()
