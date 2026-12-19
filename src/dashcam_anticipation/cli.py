"""Prepare source splits, cache features, benchmark models, and score offline video."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import av
import joblib
import numpy as np

from .baseline import MODES, describe_window, fit_model, horizon_metrics, recording_features
from .data import HORIZONS_MS, make_folds, read_recordings
from .video import FPS, WINDOW_FRAMES, WINDOW_SPAN, video_duration, windows_at


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
            features = recording_features(recording)
        except (ValueError, OSError, av.FFmpegError) as error:
            raise ValueError(f"Could not process {recording.video_path}: {error}") from error
        for horizon, (end, description) in features.items():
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
    manifest = json.loads(args.splits.read_text(encoding="utf-8"))
    folds = manifest["folds"]
    with np.load(args.features, allow_pickle=False) as cache:
        ids, horizons, endpoints, targets = (
            cache[name] for name in ("ids", "horizons", "endpoints", "targets")
        )
        features = {mode: cache[mode] for mode in MODES}
    if set(ids) != set(folds):
        raise ValueError("Feature cache and split manifest must cover the same source IDs")
    assignments = np.array([folds[video_id] for video_id in ids])
    fold_numbers = range(manifest["n_folds"])
    if args.fold is not None:
        if args.fold not in fold_numbers:
            raise ValueError(f"Fold must be in {list(fold_numbers)}")
        fold_numbers = [args.fold]

    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    prediction_path = args.output / "predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("fold", "mode", "id", "horizon_ms", "clip_end_s", "target", "score"))
        for fold in fold_numbers:
            validation = assignments == fold
            train = ~validation
            fold_report = {}
            for mode in MODES:
                model = fit_model(features[mode][train], targets[train])
                scores = model.predict_proba(features[mode][validation])[:, 1]
                fold_report[mode] = horizon_metrics(
                    targets[validation], horizons[validation], scores
                )
                joblib.dump(
                    {"mode": mode, "model": model}, args.output / f"fold{fold}-{mode}.joblib"
                )
                for row in zip(
                    ids[validation],
                    horizons[validation],
                    endpoints[validation],
                    targets[validation],
                    scores,
                    strict=True,
                ):
                    writer.writerow((fold, mode, *row))
            report[str(fold)] = fold_report

    mean = {
        mode: {
            metric: sum(fold[mode][metric] for fold in report.values()) / len(report)
            for metric in next(iter(report.values()))[mode]
        }
        for mode in MODES
    }
    write_json(
        args.output / "metrics.json",
        {"validation_horizons_ms": HORIZONS_MS, "folds": report, "mean_across_folds": mean},
    )
    for mode, metrics in mean.items():
        print(f"{mode}: mean AP {metrics['mean_ap']:.4f}")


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
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--fold", type=int, help="Run one fold instead of all configured folds")
    command.set_defaults(run=benchmark)

    command = subparsers.add_parser("replay", help="Write an offline risk-score timeline")
    command.add_argument("--video", type=Path, required=True)
    command.add_argument("--model", type=Path, required=True, help="Locally produced model")
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=replay)

    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, av.FFmpegError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
