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


def evaluate_alerts(args):
    from .dino import load_encoder, replay_dino
    from .neural import select_device

    manifest = json.loads(args.splits.read_text())
    metrics = json.loads((args.models / "metrics.json").read_text())
    folds = manifest["folds"]
    if folds != metrics["source_folds"] or args.holdout != metrics["reserved_fold"]:
        raise ValueError("Model and source folds differ")
    selected = select_sources(
        read_recordings(args.data), folds, args.holdout, args.per_class, args.seed
    )
    device = select_device(args.device)
    encoder = load_encoder(args.checkpoint, device)
    rows, bundles = [], {}
    args.output.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(selected, 1):
        fold = folds[rec.video_id]
        if fold not in bundles:
            bundles[fold] = joblib.load(args.models / f"fold{fold}-dino_ensemble.joblib")
        bundle = bundles[fold]
        if bundle["mode"] != "dino_ensemble":
            raise ValueError("Expected a DINOv2 ensemble")
        duration = video_duration(rec.video_path)
        if rec.event and rec.event > duration:
            raise ValueError(f"{rec.video_id}: event outside video")
        start = time.perf_counter()
        points = replay_dino(
            SimpleNamespace(video=rec.video_path, device=args.device),
            bundle,
            encoder=encoder,
            end=rec.event,
        )
        elapsed = time.perf_counter() - start
        row = dict(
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
    write_json(args.output / "report.json", report)
    print(json.dumps(report["summary"], indent=2))
