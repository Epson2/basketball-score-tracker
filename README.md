# Basketball Shot Detecting AI

A computer-vision experiment that detects and tracks basketball players and the ball in 1-on-1 footage, identifies shot attempts, and maintains player scores.

## Example

![IMG 6482 3 basketball shot tracking example](assets/img-6482-3-example.gif)

## Features

- YOLO-based person and ball detection
- Optional pose and rim models
- CSRT ball tracking between detections
- ByteTrack-based player tracking when the optional tracker packages are available
- Annotated MP4 output with player scores
- CUDA, Apple Metal (MPS), and CPU device selection

## Setup

Python 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

1. Create a `videos` directory and place an input video inside it.
2. Adjust `VIDEO_PATH`, `rim_box`, and other settings near the top of `detect_shot.py` for your footage.
3. Run:

```bash
python detect_shot.py
```

Annotated videos are written to `output/` when `SAVE_OUTPUT_VIDEO` is enabled.

Ultralytics downloads standard YOLO weights automatically when a configured model file is not already present. Raw videos, generated output, virtual environments, and model weights are intentionally excluded from Git.

## Notes

The current rim location is configured manually for the camera angle, so it will usually need adjustment for each recording. Detection thresholds are also exposed near the top of the script for tuning.
