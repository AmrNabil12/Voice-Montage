# Voice Montage

Voice Montage is a Python CLI tool for post-processing voice recordings.
It detects connected speech parts based on a configurable silence threshold,
then rebuilds the recording with **uniform pure-silence gaps** between parts,
plus optional leading/trailing pure silence. The final export format is MP3.

## Features

- Detects "connected parts" of audio by threshold + minimum-silence splitting.
- Supports mono and multi-channel audio input.
- Multi-channel detection modes:
  - `auto` (pick the best channel by long-silence coverage)
  - `maxabs` (any-channel activity)
  - `channel` (specific channel index)
- Rebuilds output with fixed inter-part silence (`--min-silence-sec`).
- Adds configurable edge silence:
  - `--leading-silence-sec`
  - `--trailing-silence-sec`
- Prints a detailed diagnostic report (detected regions, validation, bitrate estimate).

## Project Structure

```text
.
├── voice3_connect.py   # Main CLI tool
├── input/              # Put source audio files here (kept in Git with .gitkeep)
├── output/             # Generated output files (kept in Git with .gitkeep)
├── requirements.txt    # Python dependencies
├── .gitignore          # Git/GitHub hygiene rules
└── README.md           # Project documentation
```

## Requirements

- Python 3.10+
- pip
- Dependencies in `requirements.txt`
  - `numpy`
  - `soundfile`

> Note: MP3 reading/writing depends on your local `libsndfile` build capabilities.
> If MP3 support is missing in your environment, install a build of libsndfile with MPEG support.

## Installation

### Windows (PowerShell or CMD)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Verify CLI

```bat
python voice3_connect.py --help
```

## Quick Start

1. Put your input audio file inside `input/`.
2. Run the script with defaults:

```bat
python voice3_connect.py
```

Default behavior:
- Picks the first decodable file from `input/`.
- Writes MP3 output to `output/out.mp3`.
- Uses:
  - threshold `-72.0 dBFS`
  - split silence `0.35s`
  - inserted gap `0.5s`
  - leading silence `2.0s`
  - trailing silence `2.0s`

## Usage

```bat
python voice3_connect.py --input input/my_recording.wav --output output/final.mp3
```

### Important Output Rule

Output is always exported as **MP3**.
If you pass a non-`.mp3` extension, the script automatically changes it to `.mp3`.

## CLI Arguments

| Argument | Type | Default | Description |
|---|---:|---:|---|
| `--input` | `Path` | first decodable file in `./input` | Input audio path |
| `--output` | `Path` | `output/out.mp3` | Output path (forced to `.mp3`) |
| `--threshold-db` | `float` | `-72.0` | Silence detection threshold (dBFS) |
| `--split-silence-sec` | `float` | `0.35` | Min consecutive low-level duration that triggers splitting |
| `--min-silence-sec` | `float` | `0.5` | Exact pure-silence gap inserted between adjacent connected parts |
| `--leading-silence-sec` | `float` | `2.0` | Pure silence added at the beginning |
| `--trailing-silence-sec` | `float` | `2.0` | Pure silence added at the end |
| `--analysis-mode` | `auto/maxabs/channel` | `auto` | Signal strategy used for silence detection |
| `--channel-index` | `int` | `0` | Channel used when `--analysis-mode channel` |
| `--example-start` | `float` | `45.8` | Example interval start (report check) |
| `--example-end` | `float` | `48.6` | Example interval end (report check) |

## Example Commands

```bat
:: Explicit input/output
python voice3_connect.py --input input/voice.wav --output output/clean.mp3

:: Stronger split sensitivity
python voice3_connect.py --threshold-db -65 --split-silence-sec 0.25

:: Force analysis from channel 1
python voice3_connect.py --analysis-mode channel --channel-index 1

:: Add longer edge silences
python voice3_connect.py --leading-silence-sec 3 --trailing-silence-sec 3
```

## What the Report Includes

- Input/output format details
- Threshold and detection mode details
- Connected part list with timestamps
- Theoretical silence regions
- Gap verification (length + zero-value purity)
- Edge silence verification
- Connected-part count consistency check
- Example interval overlap check

## GitHub Upload Checklist

This repository is prepared for GitHub with:

- `README.md` documentation
- `requirements.txt` dependency list
- `.gitignore` for Python/IDE/cache/generated files
- `.gitkeep` placeholders so `input/` and `output/` stay in the repo

### Typical first push

```bat
git init
git add .
git commit -m "Initial commit: Voice Montage"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
