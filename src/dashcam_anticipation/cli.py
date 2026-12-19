"""Prepare source splits, cache features, benchmark models, and score offline video."""

import argparse
import math
import sys
from pathlib import Path

import av
import joblib
import numpy as np

from .baseline import MODES, describe_window, fit_model, recording_features
from .data import make_folds, read_recordings
from .evaluation import benchmark_cache, compare, write_json
from .video import FPS, WINDOW_FRAMES, WINDOW_SPAN, video_duration, windows_at


def prepare(args: argparse.Namespace) -> None:
    recordings = read_recordings(args.data)
    folds = make_folds(recordings, args.folds, args.seed)
    write_json(args.output, {"seed": args.seed, "n_folds": args.folds, "folds": folds})
    print(f"Wrote {len(folds)} source assignments to {args.output}")


def extract(args: argparse.Namespace) -> None:
    recordings = read_recordings(args.data)
    rows = []
    columns = {mode: [] for mode in MODES}
    for index, recording in enumerate(recordings, start=1):
        try:
            features = list(recording_features(recording))
        except (ValueError, OSError, av.FFmpegError) as error:
            raise ValueError(f"Could not process {recording.video_path}: {error}") from error
        for horizon, end, description in features:
            rows.append((recording.video_id, horizon, end, recording.target))
            for mode in MODES:
                columns[mode].append(description[mode])
        if index % 50 == 0 or index == len(recordings):
            print(f"Extracted features from {index}/{len(recordings)} videos", flush=True)
    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(
            handle, ids=ids, horizons=horizons, endpoints=endpoints, targets=targets, **columns
        )
    print(f"Wrote {len(rows)} window records to {args.output}")


def benchmark(args: argparse.Namespace) -> None:
    if args.mode is not None and args.mode not in MODES:
        raise ValueError(f"Mode must be one of {', '.join(MODES)}")
    modes = (args.mode,) if args.mode else MODES

    def get_scorer(cache, targets):
        features = {mode: cache[mode] for mode in MODES}

        def score(fold, train, validation):
            for mode in modes:
                model = fit_model(features[mode][train], targets[train])
                joblib.dump(
                    {"mode": mode, "model": model}, args.output / f"fold{fold}-{mode}.joblib"
                )
                yield mode, model.predict_proba(features[mode][validation])[:, 1]

        return score

    benchmark_cache(args, MODES, get_scorer)


def encode(args: argparse.Namespace) -> None:
    from .neural import encode_recordings

    encode_recordings(args)


def benchmark_neural(args: argparse.Namespace) -> None:
    from .neural import train_and_evaluate

    train_and_evaluate(args)


def benchmark_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--fold", type=int, help="Run one fold instead of all eligible folds")
    command.add_argument("--holdout", type=int, help="Reserve a fold from training and evaluation")
    command.add_argument("--mode", help="Evaluate only one model strategy")


def replay(args: argparse.Namespace) -> None:
    bundle = joblib.load(args.model)
    mode, model = bundle["mode"], bundle["model"]
    duration = video_duration(args.video)
    last_tick = math.floor(duration * FPS)
    # Exclude the stream's exclusive end and allow only samples with a full history.
    if last_tick / FPS >= duration:
        last_tick -= 1
    endpoints = [tick / FPS for tick in range(WINDOW_FRAMES - 1, last_tick + 1, 2)]
    if not endpoints:
        raise ValueError(f"Video is too short for a complete {WINDOW_SPAN:.3f}s sampled window")
    points = []
    for timestamp, frames in windows_at(args.video, endpoints):
        feature = describe_window(frames)[mode]
        score = float(model.predict_proba(feature.reshape(1, -1))[0, 1])
        points.append({"timestamp_s": timestamp, "score": score})
    write_json(args.output, {"video": args.video.name, "mode": mode, "points": points})
    print(f"Wrote {len(points)} offline scores to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    command = subparsers.add_parser("prepare", help="Create a deterministic source-level split")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--folds", type=int, default=5)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=prepare)

    command = subparsers.add_parser("extract", help="Cache features from causal benchmark windows")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=extract)

    command = subparsers.add_parser("benchmark", help="Fit and score RGB and motion baselines")
    benchmark_arguments(command)
    command.set_defaults(run=benchmark)

    command = subparsers.add_parser("encode", help="Cache per-frame ResNet-18 embeddings")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=encode)

    command = subparsers.add_parser("benchmark-neural", help="Evaluate three neural heads")
    benchmark_arguments(command)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--epochs", type=int, default=10)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=benchmark_neural)

    command = subparsers.add_parser("compare", help="Compare models on identical evaluation rows")
    command.add_argument("--predictions", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=compare)

    command = subparsers.add_parser("replay", help="Write an offline risk-score timeline")
    command.add_argument("--video", type=Path, required=True)
    command.add_argument("--model", type=Path, required=True, help="Locally produced model")
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=replay)

    args = parser.parse_args()
    try:
        args.run(args)
    except ModuleNotFoundError as error:
        if error.name not in {"torch", "torchvision"}:
            raise
        parser.exit(1, "Install neural dependencies with uv sync --locked --extra neural.\n")
    except (ValueError, OSError, av.FFmpegError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
