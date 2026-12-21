"""Run a small end-to-end pilot or a full MViT development-fold fit."""

import argparse
from pathlib import Path

from dashcam_anticipation.mvit_study import run
from dashcam_anticipation.telemetry import RunEvents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/nexar"))
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument(
        "--pilot", action="store_true", help="Only 12 validation sources and 24 draws"
    )
    parser.add_argument("--samples", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples is None:
        args.samples = 24 if args.pilot else 6000
    if args.epochs is None:
        args.epochs = 1 if args.pilot else 5
    if min(args.samples, args.epochs, args.batch) < 1:
        parser.error("Epochs, samples and batch size must be positive")
    root = Path("runs")
    stage = "mvit-pilot" if args.pilot else "mvit-finetune"
    folder = args.output or root / f"{stage}-{args.fold}"
    events = RunEvents(root / "training.jsonl", stage)
    events.emit("start", stage, output=str(folder))
    try:
        run(args, root, folder, events)
    except Exception as error:
        events.emit("error", str(error))
        raise
    events.emit("complete", "MViT training complete")


if __name__ == "__main__":
    main()
