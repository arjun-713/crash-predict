"""Prepare source splits, cache features, benchmark models, and score offline video."""

import argparse
import math
import sys
from pathlib import Path

import av
import joblib
import numpy as np

from .alerts import annotate, calibrate_alerts, evaluate_alerts
from .baseline import MODES, describe_window, fit_model, recording_features
from .dashboard import serve
from .data import make_folds, read_recordings
from .evaluation import benchmark_cache, compare, write_json
from .telemetry import RunEvents
from .video import FPS, WINDOW_FRAMES, WINDOW_SPAN, video_duration, windows_at


def prepare(args: argparse.Namespace) -> None:
    recordings = read_recordings(args.data)
    folds = make_folds(recordings, args.folds, args.seed)
    write_json(args.output, {"seed": args.seed, "n_folds": args.folds, "folds": folds})
    args.events.emit(
        "progress",
        "Source splits saved",
        current=len(folds),
        total=len(folds),
        unit="videos",
        positive=sum(recording.target for recording in recordings),
        folds=args.folds,
    )
    print(f"Wrote {len(folds)} source assignments to {args.output}")


def extract(args: argparse.Namespace) -> None:
    recordings = read_recordings(args.data)
    rows = []
    columns = {mode: [] for mode in MODES}
    args.events.emit(
        "progress",
        "Extracting RGB and optical flow",
        current=0,
        total=len(recordings),
        unit="videos",
        device="cpu",
    )
    for index, recording in enumerate(recordings, start=1):
        try:
            features = list(recording_features(recording))
        except (ValueError, OSError, av.FFmpegError) as error:
            raise ValueError(f"Could not process {recording.video_path}: {error}") from error
        for horizon, end, description in features:
            rows.append((recording.video_id, horizon, end, recording.target))
            for mode in MODES:
                columns[mode].append(description[mode])
        if index == 1 or index % 10 == 0 or index == len(recordings):
            args.events.emit(
                "progress",
                "Extracting RGB and optical flow",
                current=index,
                total=len(recordings),
                unit="videos",
                source=recording.video_id,
            )
        if index % 50 == 0 or index == len(recordings):
            print(f"Extracted features from {index}/{len(recordings)} videos", flush=True)
    args.events.emit("activity", "Writing the CPU feature cache")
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
                args.events.emit(
                    "model",
                    "Fitting logistic regression",
                    model=mode,
                    fold=fold,
                    train_windows=int(train.sum()),
                    val_windows=int(validation.sum()),
                    device="cpu",
                )
                model = fit_model(features[mode][train], targets[train])
                joblib.dump(
                    {"mode": mode, "model": model}, args.output / f"fold{fold}-{mode}.joblib"
                )
                yield mode, model.predict_proba(features[mode][validation])[:, 1]

        return score

    benchmark_cache(args, MODES, modes, get_scorer)


def encode(args: argparse.Namespace) -> None:
    from .neural import encode_recordings

    encode_recordings(args)


def benchmark_video(args):
    from .video_benchmark import benchmark_video as run

    run(args)


def fit_fusion(args):
    from .fusion import fit_fusion as run

    run(args)


def encode_video(args):
    from .foundation import encode_video as run

    run(args)


def encode_dino(args: argparse.Namespace) -> None:
    from .dino import encode_dino as run

    run(args)


def benchmark_dino(args: argparse.Namespace) -> None:
    from .probes import benchmark_dino as run

    run(args)


def track(args: argparse.Namespace) -> None:
    from .tracking import extract_tracks

    extract_tracks(args)


def benchmark_sequence(args: argparse.Namespace) -> None:
    from .sequence import benchmark_sequence as run

    run(args)


def benchmark_growth(args: argparse.Namespace) -> None:
    from .growth import benchmark_growth as run

    run(args)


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
    tuned = "heads" in bundle and "policy" in bundle
    mode = f"{bundle['name']}_{bundle['policy']}" if tuned else bundle["mode"]
    if tuned or mode.startswith("dino_") or mode in ("boxes_only", "geometry_only", "vjepa2_scene"):
        from .dino import replay_dino

        if tuned:
            from .tuned_replay import replay_tuned

            points = replay_tuned(args, bundle)
        elif mode == "vjepa2_scene":
            from .fusion import replay_fusion

            points = replay_fusion(args, bundle)
        else:
            points = replay_dino(args, bundle)
        write_json(
            args.output,
            {
                "video": args.video.name,
                "mode": mode,
                "threshold": bundle["threshold"],
                "points": points,
                "alerts": annotate(points, bundle["threshold"])["alerts"],
            },
        )
        print(f"Wrote {len(points)} offline scores to {args.output}")
        return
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
        score = float(bundle["model"].predict_proba(feature.reshape(1, -1))[0, 1])
        points.append({"timestamp_s": timestamp, "score": score})
    write_json(args.output, {"video": args.video.name, "mode": mode, "points": points})
    print(f"Wrote {len(points)} offline scores to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    command = subparsers.add_parser("encode-video", help="Extract frozen video features")
    command.add_argument("--data", type=Path, default=Path("data/nexar"))
    command.add_argument("--splits", type=Path, default=Path("runs/folds.json"))
    command.add_argument("--holdout", type=int, default=4)
    command.add_argument("--backbone", choices=("videomae", "vjepa2", "resnet4"), required=True)
    command.add_argument("--weights-dir", type=Path, default=Path("runs"))
    command.add_argument("--device", default="auto")
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=encode_video)

    command = subparsers.add_parser(
        "benchmark-video", help="Compare temporal models and distillation"
    )
    benchmark_arguments(command)
    command.add_argument("--device", default="auto")
    command.add_argument("--scene", type=Path, default=Path("runs/dino.npz"))
    command.add_argument("--flow", type=Path, default=Path("runs/features.npz"))
    command.add_argument("--student", type=Path, default=Path("runs/resnet4.npz"))
    command.set_defaults(run=benchmark_video)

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

    command = subparsers.add_parser("encode-dino", help="Cache development DINOv2 features")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True)
    command.add_argument("--holdout", type=int, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--checkpoint", type=Path, default=Path("runs/dinov2_vits14_pretrain.pth"))
    command.add_argument(
        "--negatives", action="store_true", help="Cache extra normal windows for mining"
    )
    command.set_defaults(run=encode_dino)

    command = subparsers.add_parser(
        "track", help="Detect and associate vehicles in development windows"
    )
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True)
    command.add_argument("--holdout", type=int, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.set_defaults(run=track)

    command = subparsers.add_parser("benchmark-dino", help="Compare DINOv2 classifiers")
    benchmark_arguments(command)
    command.add_argument("--refit", help="Also fit the named model on all development videos")
    command.add_argument(
        "--extra-negatives", type=Path, help="Compare diverse and hard negative windows"
    )
    command.add_argument("--tracks", type=Path, help="Compare vehicle and geometry models")
    command.set_defaults(run=benchmark_dino)

    command = subparsers.add_parser("benchmark-neural", help="Evaluate three neural heads")
    benchmark_arguments(command)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--epochs", type=int, default=10)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=benchmark_neural)

    command = subparsers.add_parser(
        "benchmark-sequence", help="Select an early stopping epoch inside each training fold"
    )
    benchmark_arguments(command)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--epochs", type=int, default=15)
    command.add_argument("--patience", type=int, default=3)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument(
        "--tracks",
        type=Path,
        help="Train vehicle attention using tracks and the DINOv2 feature cache",
    )
    command.set_defaults(run=benchmark_sequence)

    command = subparsers.add_parser(
        "benchmark-growth", help="Compare fixed and growing neural classifiers"
    )
    benchmark_arguments(command)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--epochs", type=int, default=60)
    command.add_argument("--patience", type=int, default=5)
    command.add_argument("--batch-size", type=int, default=256)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument(
        "--prune",
        action="store_true",
        help="Prune at three quarters of training and compare with random removal",
    )
    command.set_defaults(run=benchmark_growth)

    command = subparsers.add_parser("compare", help="Compare models on identical evaluation rows")
    command.add_argument("--predictions", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument(
        "--operating-points",
        action="store_true",
        help="Report development metrics at a fixed 0.5 and at matched 80%% early recall",
    )
    command.add_argument(
        "--dashboard-data", type=Path, help="Export the development review dataset"
    )
    command.add_argument(
        "--attention",
        type=Path,
        help="Include saved vehicle weights from this run in dashboard data",
    )
    command.set_defaults(run=compare)

    command = subparsers.add_parser(
        "evaluate-alerts", help="Evaluate sustained alerts on out-of-fold recordings"
    )
    command.add_argument(
        "--mode", choices=("dino_ensemble", "vjepa2_scene"), default="dino_ensemble"
    )
    command.add_argument("--weights-dir", type=Path, default=Path("runs"))
    command.add_argument("--models", type=Path)
    command.add_argument("--data", type=Path, default=Path("data/nexar"))
    command.add_argument("--splits", type=Path, default=Path("runs/folds.json"))
    command.add_argument("--holdout", type=int, default=4)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument(
        "--per-class", type=int, default=20, help="Videos per class per fold, zero for all"
    )
    command.add_argument("--checkpoint", type=Path, default=Path("runs/dinov2_vits14_pretrain.pth"))
    command.add_argument("--device", default="auto")
    command.add_argument("--output", type=Path)
    command.set_defaults(run=evaluate_alerts)

    command = subparsers.add_parser(
        "calibrate-alerts",
        help="Compare a training-negative 95th percentile cutoff on saved traces",
    )
    command.add_argument("--models", type=Path, default=Path("runs/dino-dev"))
    command.add_argument("--features", type=Path, default=Path("runs/dino.npz"))
    command.add_argument("--output", type=Path, default=Path("runs/alerts"))
    command.set_defaults(run=calibrate_alerts)

    command = subparsers.add_parser("fit-fusion", help="Calibrate and refit V-JEPA 2 + DINOv2")
    command.add_argument("--features", type=Path, default=Path("runs/vjepa2.npz"))
    command.add_argument("--scene", type=Path, default=Path("runs/dino.npz"))
    command.add_argument("--splits", type=Path, default=Path("runs/folds.json"))
    command.add_argument("--holdout", type=int, default=4)
    command.add_argument("--output", type=Path, default=Path("runs/vjepa2-dev"))
    command.set_defaults(run=fit_fusion)

    command = subparsers.add_parser("replay", help="Write an offline risk-score timeline")
    command.add_argument("--video", type=Path, required=True)
    command.add_argument("--model", type=Path, required=True, help="Locally produced model")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--checkpoint", type=Path, default=Path("runs/dinov2_vits14_pretrain.pth"))
    command.add_argument("--weights-dir", type=Path, default=Path("runs"))
    command.set_defaults(run=replay)

    command = subparsers.add_parser("dashboard", help="Serve the local training dashboard")
    command.add_argument("--events", type=Path, default=Path("runs/training.jsonl"))
    command.add_argument("--port", type=int, default=8765)
    command.add_argument("--data", type=Path, default=Path("data/nexar"))
    command.add_argument("--review", type=Path, help="Defaults to review.json beside the event log")
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.set_defaults(run=serve)

    for name in (
        "prepare",
        "fit-fusion",
        "evaluate-alerts",
        "encode-video",
        "benchmark-video",
        "extract",
        "encode",
        "benchmark",
        "benchmark-neural",
        "benchmark-sequence",
        "benchmark-growth",
        "encode-dino",
        "track",
        "benchmark-dino",
        "compare",
    ):
        subparsers.choices[name].add_argument(
            "--events", type=Path, help="Append dashboard telemetry"
        )

    args = parser.parse_args()
    if args.command == "dashboard":
        args.run(args)
        return
    if args.command == "evaluate-alerts":
        fusion = args.mode == "vjepa2_scene"
        args.models = args.models or Path("runs/vjepa2-dev" if fusion else "runs/dino-dev")
        args.output = args.output or Path("runs/fusion-alerts" if fusion else "runs/alerts")
        if fusion and args.output.resolve() == Path("runs/alerts").resolve():
            parser.error("Choose a separate output directory for fusion replays")
    args.events = RunEvents(getattr(args, "events", None), args.command)
    try:
        args.events.emit("start", "Command started", output=str(args.output))
        args.run(args)
        args.events.emit("complete", "Command completed")
    except KeyboardInterrupt:
        args.events.emit("interrupted", "Command interrupted")
        parser.exit(130, "Interrupted\n")
    except ModuleNotFoundError as error:
        if error.name == "transformers":
            parser.exit(
                1,
                "Install video dependencies with uv sync --locked --extra neural --extra video.\n",
            )
        if error.name not in {"torch", "torchvision", "timm"}:
            raise
        args.events.emit("error", "Neural dependencies are missing")
        parser.exit(1, "Install neural dependencies with uv sync --locked --extra neural.\n")
    except (ValueError, OSError, av.FFmpegError) as error:
        args.events.emit("error", str(error))
        parser.exit(1, f"Error: {error}\n")
    except Exception as error:
        args.events.emit("error", str(error))
        raise


if __name__ == "__main__":
    sys.exit(main())
