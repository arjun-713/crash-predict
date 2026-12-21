"""Compare training-window sampling policies using only development sources."""

import argparse
from pathlib import Path

from dashcam_anticipation.alert_sampling import development, extract
from dashcam_anticipation.telemetry import RunEvents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["encode", "compare"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path("runs")
    folder = root / "alert-study"
    records, folds = development(Path("data/nexar"), root)
    events = RunEvents(root / "training.jsonl", "alert-study")
    events.emit("start", f"Alert sampling · {args.action}", output=str(folder))
    try:
        if args.action == "encode":
            extract(records, root, folder / "clips", events, args.device)
        else:
            from dashcam_anticipation.alert_sampling import compare

            compare(records, folds, root, folder, events)
    except Exception as error:
        events.emit("error", str(error))
        raise
    events.emit("complete", f"Alert sampling · {args.action} complete")


if __name__ == "__main__":
    main()
