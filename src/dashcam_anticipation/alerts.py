"""Score complete development recordings with the corresponding out-of-fold models."""

import json
import random
import time
from statistics import mean, median
from types import SimpleNamespace

import joblib

from .data import read_recordings
from .evaluation import write_json
from .video import video_duration

STREAK = 3
LOOKBACK = 3.5


def episodes(points, threshold):
    """Confirm after three high samples and re-arm after three low samples."""
    active = False
    count = 0
    alerts = []
    for point in points:
        high = point["score"] >= threshold
        count = count + 1 if high != active else 0
        if count == STREAK:
            active = not active
            count = 0
            if active:
                alerts.append(point["timestamp_s"])
    return alerts


def annotate(points, threshold, event=None):
    alerts = episodes(points, threshold)
    if event is None:
        return {"alerts": alerts, "outcome": "false_alarm" if alerts else "clear"}
    valid = [t for t in alerts if event - LOOKBACK <= t < event]
    return {
        "alerts": alerts,
        "outcome": "caught" if valid else "miss",
        "premature": sum(t < event - LOOKBACK for t in alerts),
        "lead_s": event - valid[0] if valid else None,
    }


def summarize(rows):
    events = [r for r in rows if r["event"] is not None]
    normal = [r for r in rows if r["event"] is None]
    leads = [r["lead_s"] for r in events if r["lead_s"] is not None]
    duration = sum(r["duration"] for r in normal)
    count = sum(len(r["alerts"]) for r in normal)
    flagged = sum(bool(r["alerts"]) for r in normal)
    return {
        "events": len(events),
        "caught": len(leads),
        "missed": len(events) - len(leads),
        "recall": len(leads) / len(events),
        "recall_by_lead": {
            str(h): sum(t >= h for t in leads) / len(events) for h in (0.5, 1.0, 1.5)
        },
        "mean_lead_s": mean(leads) if leads else None,
        "median_lead_s": median(leads) if leads else None,
        "premature_episodes": sum(r["premature"] for r in events),
        "normal": len(normal),
        "flagged_normal": flagged,
        "clip_fpr": flagged / len(normal),
        "negative_hours": duration / 3600,
        "false_episodes": count,
        "curated_episodes_per_hour": count * 3600 / duration,
        "median_processing_s": median(r["processing_s"] for r in rows),
        "scored_seconds_per_wall_second": sum(r["scored_until"] for r in rows)
        / sum(r["processing_s"] for r in rows),
    }


def select_sources(recordings, folds, holdout, per_class, seed):
    if holdout not in folds.values() or set(folds) != {r.video_id for r in recordings}:
        raise ValueError("Invalid recording manifest or reserved fold")
    rng = random.Random(seed)
    selected = []
    for fold in sorted(set(folds.values()) - {holdout}):
        for target in (1, 0):
            group = [r for r in recordings if folds[r.video_id] == fold and r.target == target]
            if not group or per_class < 0 or per_class > len(group):
                raise ValueError("Invalid sample size for fold")
            selected.extend(rng.sample(group, per_class or len(group)))
    return selected


def replay_bundle(models, mode, fold, folds, holdout):
    prefix = "replay-" if mode == "vjepa2_scene" else ""
    bundle = joblib.load(models / f"{prefix}fold{fold}-{mode}.joblib")
    if bundle["mode"] != mode:
        raise ValueError("Unexpected replay model")
    if mode == "vjepa2_scene" and (
        bundle["validation_fold"] != fold
        or bundle["reserved_fold"] != holdout
        or bundle["source_folds"] != folds
        or fold == holdout
    ):
        raise ValueError("Fusion model and source folds differ")
    return bundle


def evaluate_alerts(args):
    from .dino import load_encoder, replay_dino
    from .neural import select_device

    manifest = json.loads(args.splits.read_text())
    folds = manifest["folds"]
    fusion = args.mode == "vjepa2_scene"
    if not fusion:
        metrics = json.loads((args.models / "metrics.json").read_text())
        if folds != metrics["source_folds"] or args.holdout != metrics["reserved_fold"]:
            raise ValueError("Model and source folds differ")
    selected = select_sources(
        read_recordings(args.data), folds, args.holdout, args.per_class, args.seed
    )
    device = select_device(args.device)
    encoder = load_encoder(args.checkpoint, device)
    replay, extra = replay_dino, {}
    if fusion:
        from .foundation import load_video_encoder
        from .fusion import replay_fusion

        replay = replay_fusion
        extra["video_encoder"] = load_video_encoder("vjepa2", args.weights_dir, device)
    rows, strict_rows, bundles = [], [], {}
    args.output.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(selected, 1):
        fold = folds[rec.video_id]
        if fold not in bundles:
            bundles[fold] = replay_bundle(args.models, args.mode, fold, folds, args.holdout)
        bundle = bundles[fold]
        duration = video_duration(rec.video_path)
        if rec.event and rec.event > duration:
            raise ValueError(f"{rec.video_id}: event outside video")
        start = time.perf_counter()
        points = replay(
            SimpleNamespace(video=rec.video_path, device=args.device),
            bundle,
            encoder=encoder,
            end=rec.event,
            **extra,
        )
        elapsed = time.perf_counter() - start
        row = dict(
            mode=args.mode,
            id=rec.video_id,
            fold=fold,
            event=rec.event,
            duration=duration,
            scored_until=rec.event or duration,
            threshold=bundle["threshold"],
            processing_s=elapsed,
            **annotate(points, bundle["threshold"], rec.event),
        )
        write_json(args.output / f"{rec.video_id}.json", {**row, "points": points})
        rows.append(row)
        if fusion:
            cut = bundle["strict_threshold"]
            strict_rows.append({**row, "threshold": cut, **annotate(points, cut, rec.event)})
        args.events.emit(
            "progress",
            "Scoring pre-event and normal footage",
            current=i,
            total=len(selected),
            unit="videos",
            source=rec.video_id,
            endpoint_s=points[-1]["timestamp_s"],
            device=str(device),
        )
        if i % 10 == 0:
            print(f"Evaluated {i}/{len(selected)} recordings", flush=True)
    report = {
        "seed": args.seed,
        "per_class": args.per_class,
        "holdout": args.holdout,
        "streak": STREAK,
        "lookback": LOOKBACK,
        "summary": summarize(rows),
        "rows": rows,
    }
    if fusion:
        report["strict"] = {"rows": strict_rows, "summary": summarize(strict_rows)}
    write_json(args.output / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


def negative_cutoff(x, y, horizons, groups, train, fit_model):
    """Use cross-fitted midpoint scores of training negatives only."""
    import numpy as np

    held = []
    for group in np.unique(groups[train]):
        fit = train & (groups != group)
        predict = train & (groups == group) & (y == 0) & (horizons == 1500)
        if not predict.any() or len(np.unique(y[fit])) != 2:
            raise ValueError("Insufficient sources for negative calibration")
        held.extend(fit_model(x[fit], y[fit]).predict_proba(x[predict])[:, 1])
    if not held or not np.isfinite(held).all():
        raise ValueError("Missing finite negative scores")
    return float(np.quantile(held, 0.95, method="higher"))


def calibrate_alerts(args):
    """Add a stricter operating point to existing traces without rescoring any video."""
    import numpy as np

    from .probes import classifier, feature_matrix

    report = json.loads((args.output / "report.json").read_text())
    metrics = json.loads((args.models / "metrics.json").read_text())
    folds = metrics["source_folds"]
    holdout = metrics["reserved_fold"]
    if holdout is None or report["holdout"] != holdout:
        raise ValueError("The replay and models must have the same holdout")
    with np.load(args.features, allow_pickle=False) as cache:
        if (
            set(cache["ids"]) != {s for s, fold in folds.items() if fold != holdout}
            or cache["weights"].item() != metrics["settings"]["encoder_sha256"]
        ):
            raise ValueError("Inconsistent encoder or development sources")
        x = feature_matrix(cache)
        y, h = cache["targets"], cache["horizons"]
        groups = np.array([folds[s] for s in cache["ids"]])

    def fit(x, y):
        return classifier("dino_ensemble").fit(x, y)

    thresholds = {}
    for fold in sorted(set(folds.values()) - {holdout}):
        thresholds[fold] = negative_cutoff(x, y, h, groups, groups != fold, fit)
    refit = negative_cutoff(x, y, h, groups, np.ones(len(y), dtype=bool), fit)
    rows = []
    for row in report["rows"]:
        source = row["id"]
        if folds[source] != row["fold"] or row["fold"] == holdout:
            raise ValueError("Unexpected replay source")
        trace = json.loads((args.output / f"{source}.json").read_text())
        if trace["id"] != source or trace["event"] != row["event"]:
            raise ValueError("Trace does not match report")
        threshold = thresholds[row["fold"]]
        rows.append(
            {**row, "threshold": threshold, **annotate(trace["points"], threshold, row["event"])}
        )
    report["strict"] = {
        "thresholds": thresholds,
        "refit": refit,
        "summary": summarize(rows),
        "rows": rows,
    }
    temp = args.output / "report.tmp"
    write_json(temp, report)
    temp.replace(args.output / "report.json")
    print(json.dumps(report["strict"]["summary"], indent=2))
