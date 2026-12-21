"""Extract development features only. The reserved test fold is never opened here."""

import argparse
import json
from pathlib import Path

from dashcam_anticipation.context import encode_context
from dashcam_anticipation.data import make_folds, read_recordings
from dashcam_anticipation.telemetry import RunEvents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path("runs")
    folds = json.loads((root / "folds.json").read_text())["folds"]
    data = read_recordings(Path("data/nexar"))
    if make_folds(data, 5, 42) != folds:
        raise ValueError("Unexpected source split")
    events = RunEvents(root / "training.jsonl", "encode-video")
    out = root / "context.npz"
    events.emit("start", "Encoding 3.75 seconds of context", output=str(out))
    try:
        encode_context([r for r in data if folds[r.video_id] != 4], root, out, args.device, events)
    except Exception as exc:
        events.emit("error", str(exc))
        raise
    events.emit("complete", "Context cache saved")


if __name__ == "__main__":
    main()
