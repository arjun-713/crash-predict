"""Shared out-of-fold evaluation for the CPU baselines and neural heads."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .data import HORIZONS_MS

PREDICTION_FIELDS = ("fold", "mode", "id", "horizon_ms", "clip_end_s", "target", "score")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def horizon_metrics(
    targets: np.ndarray, horizons: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    metrics = {}
    for horizon in HORIZONS_MS:
        mask = horizons == horizon
        if set(targets[mask]) != {0, 1}:
            raise ValueError(f"AP at {horizon} ms requires both classes")
        metrics[f"ap_{horizon}ms"] = float(average_precision_score(targets[mask], scores[mask]))
    metrics["mean_ap"] = sum(metrics.values()) / len(metrics)
    return metrics


def benchmark_cache(args, cache_fields, modes, get_scorer, settings=None):
    manifest = json.loads(args.splits.read_text(encoding="utf-8"))
    folds = manifest["folds"]
    with np.load(args.features, allow_pickle=False) as cache:
        ids, horizons, endpoints, targets = (
            cache[name] for name in ("ids", "horizons", "endpoints", "targets")
        )
        missing = set(cache_fields) - set(cache.files)
        if missing:
            raise ValueError(f"Feature cache is missing: {', '.join(sorted(missing))}")
        score_model = get_scorer(cache, targets)
    eligible = {key for key, fold in folds.items() if fold != args.holdout}
    if set(ids) != set(folds) and set(ids) != eligible:
        raise ValueError("Feature cache and split manifest must cover the same source IDs")
    assignments = np.array([folds[video_id] for video_id in ids])
    fold_numbers = range(manifest["n_folds"])
    for chosen in (args.fold, args.holdout):
        if chosen is not None and chosen not in fold_numbers:
            raise ValueError(f"Fold must be in {list(fold_numbers)}")
    if args.fold is not None and args.fold == args.holdout:
        raise ValueError("The selected evaluation fold is reserved by --holdout")
    evaluation_folds = [
        fold
        for fold in fold_numbers
        if fold != args.holdout and (args.fold is None or fold == args.fold)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    args.events.emit(
        "configure",
        "Evaluation plan loaded",
        evaluation_folds=evaluation_folds,
        reserved_fold=args.holdout,
        total_models=len(modes) * len(evaluation_folds),
    )
    report = {}
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_FIELDS)
        for fold in evaluation_folds:
            validation = assignments == fold
            train = ~validation & (assignments != args.holdout)
            if set(targets[train]) != {0, 1} or set(targets[validation]) != {0, 1}:
                raise ValueError(f"Fold {fold} requires both classes in training and evaluation")
            fold_report = {}
            for mode, scores in score_model(fold, train, validation):
                fold_report[mode] = horizon_metrics(
                    targets[validation], horizons[validation], scores
                )
                args.events.emit(
                    "metrics", "Validation scored", model=mode, fold=fold, metrics=fold_report[mode]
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

    modes = next(iter(report.values()))
    mean = {
        mode: {
            metric: sum(fold[mode][metric] for fold in report.values()) / len(report)
            for metric in modes[mode]
        }
        for mode in modes
    }
    write_json(
        args.output / "metrics.json",
        {
            "validation_horizons_ms": HORIZONS_MS,
            "reserved_fold": args.holdout,
            "source_folds": folds,
            "settings": settings or {},
            "folds": report,
            "mean_across_folds": mean,
        },
    )
    args.events.emit("summary", "Fold averages saved", results=mean)
    for mode, metrics in mean.items():
        print(f"{mode}: mean AP {metrics['mean_ap']:.4f}")


def early_threshold(targets, horizons, scores, recall=0.8):
    """Largest inclusive cutoff covering the requested fraction of early positives."""
    positive = scores[(horizons == 1500) & (targets == 1)]
    if not len(positive) or not 0 < recall <= 1 or not np.isfinite(positive).all():
        raise ValueError("Expected finite early positive scores and recall in (0, 1]")
    return float(np.sort(positive)[-math.ceil(recall * len(positive))])


def classification_metrics(targets, horizons, scores, threshold):
    """Count predictions once per source per horizon. Thresholds may vary by outer fold."""
    predicted = scores >= threshold
    metrics = {}
    for horizon in HORIZONS_MS:
        mask = horizons == horizon
        if set(targets[mask]) != {0, 1} or not np.isfinite(scores[mask]).all():
            raise ValueError(f"Expected both classes and finite scores at {horizon} ms")
        truth = targets[mask] == 1
        calls = predicted[mask]
        tp, fp = int((calls & truth).sum()), int((calls & ~truth).sum())
        tn, fn = int((~calls & ~truth).sum()), int((~calls & truth).sum())
        metrics[str(horizon)] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": (tp + tn) / len(truth),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
            "fpr": fp / (fp + tn),
        }
    return metrics


def write_review(path, split, keys, cohorts, report, attention=None):
    """Publish only development rows with scores aligned by source and cutoff."""
    folds, holdout = split
    expected = {(key, h) for key, fold in folds.items() if fold != holdout for h in HORIZONS_MS}
    if holdout is None or len(keys) != len(expected) or {(k[1], k[2]) for k in keys} != expected:
        raise ValueError("Dashboard review requires all development folds and no test records")
    rows = []
    for fold, source, horizon, end, target in keys:
        if fold != folds[source] or target not in (0, 1):
            raise ValueError("Review rows do not match the split manifest")
        rows.append([source, fold, horizon, end, target])
    models = []
    for item in report:
        scores = cohorts[item["mode"]]
        models.append({**item, "scores": [scores[key] for key in keys]})
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rows": rows, "models": models, "holdout": holdout}
    if attention:
        from .attention_review import attention_review

        payload["attention"] = attention_review(attention, keys, cohorts.get("agent_attention", {}))
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            payload,
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def compare(args) -> None:
    cohorts = {}
    reference_split = None
    for path in args.predictions:
        report_path = path.with_name("metrics.json")
        metrics = json.loads(report_path.read_text(encoding="utf-8"))
        split = metrics["source_folds"], metrics["reserved_fold"]
        if reference_split is None:
            reference_split = split
        elif split != reference_split:
            raise ValueError(f"{report_path}: training splits differ from the first run")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            if not set(PREDICTION_FIELDS).issubset(rows.fieldnames or ()):
                raise ValueError(f"{path}: expected a benchmark predictions CSV")
            methods = {}
            for row in rows:
                mode = row["mode"]
                cohort = methods.setdefault(mode, {})
                key = (
                    int(row["fold"]),
                    row["id"],
                    int(row["horizon_ms"]),
                    float(row["clip_end_s"]),
                    int(row["target"]),
                )
                if key in cohort:
                    raise ValueError(f"{path}: duplicate prediction in {mode}: {key}")
                cohort[key] = float(row["score"])
            if not methods:
                raise ValueError(f"{path}: no predictions")
            overlap = cohorts.keys() & methods.keys()
            if overlap:
                raise ValueError(f"Duplicate method names: {', '.join(sorted(overlap))}")
            cohorts.update(methods)

    keys = sorted(next(iter(cohorts.values())))
    report = []
    folds = np.array([key[0] for key in keys])
    targets = np.array([key[4] for key in keys])
    horizons = np.array([key[2] for key in keys])
    for mode, cohort in cohorts.items():
        if cohort.keys() != set(keys):
            raise ValueError(f"{mode}: evaluation rows differ from the first method")
        scores = np.array([cohort[key] for key in keys])
        per_fold = {}
        for fold in np.unique(folds):
            mask = folds == fold
            per_fold[str(fold)] = horizon_metrics(targets[mask], horizons[mask], scores[mask])
        metric_names = next(iter(per_fold.values()))
        averages = {
            metric: sum(result[metric] for result in per_fold.values()) / len(per_fold)
            for metric in metric_names
        }
        result = {"mode": mode, **averages, "folds": per_fold}
        if args.operating_points:
            if reference_split[1] is None or len(per_fold) < 2:
                raise ValueError(
                    "Operating points require multiple development folds and a holdout"
                )
            cutoff = early_threshold(targets, horizons, scores)
            result["development_only"] = {
                "threshold_at_80_recall_1500ms": cutoff,
                "matched_recall": classification_metrics(targets, horizons, scores, cutoff),
                "fixed_0.5": classification_metrics(targets, horizons, scores, 0.5),
            }
        report.append(result)

    report.sort(key=lambda row: (-row["mean_ap"], -row["ap_1500ms"], row["mode"]))
    attention = getattr(args, "attention", None)
    if attention and not getattr(args, "dashboard_data", None):
        raise ValueError("--attention requires --dashboard-data")
    if getattr(args, "dashboard_data", None):
        if not args.operating_points:
            raise ValueError("Use --operating-points when exporting dashboard data")
        write_review(args.dashboard_data, reference_split, keys, cohorts, report, attention)
    write_json(args.output, {"held_out_sources": len({key[1] for key in keys}), "methods": report})
    args.events.emit(
        "summary",
        "Comparison saved",
        results={
            row["mode"]: {
                metric: row[metric] for metric in ("mean_ap", "ap_500ms", "ap_1000ms", "ap_1500ms")
            }
            for row in report
        },
        sources=len({key[1] for key in keys}),
    )
    for row in report:
        print(f"{row['mode']:16} mean AP {row['mean_ap']:.4f} | AP@1.5s {row['ap_1500ms']:.4f}")
