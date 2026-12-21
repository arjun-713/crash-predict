"""Verify the released Nexar experiment against the local data and export aggregate results."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from dashcam_anticipation.alerts import annotate, select_sources, summarize
from dashcam_anticipation.data import cutoff_times, make_folds, read_recordings
from dashcam_anticipation.video import video_duration

RUNS = Path("runs")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_sources(records):
    by_size = defaultdict(list)
    for rec in records:
        by_size[rec.video_path.stat().st_size].append(rec.video_path)
    for paths in by_size.values():
        if len(paths) < 2:
            continue
        hashes = set()
        for path in paths:
            with path.open("rb") as f:
                hashes.add(hashlib.file_digest(f, "sha256").digest())
        require(len(paths) == len(hashes), f"Duplicate videos among {paths}")


def check_traces(folder, folds, records, per_class, first_tick):
    report = json.loads((folder / "report.json").read_text())
    selected = select_sources(list(records.values()), folds, 4, per_class, 42)
    require(report["seed"] == 42 and report["holdout"] == 4, "Unexpected replay protocol")
    ids = {r["id"] for r in report["rows"]}
    require(ids == {r.video_id for r in selected}, "Wrong replay cohort")
    for policy in (report, report["strict"]):
        require(len(policy["rows"]) == len(ids), "Duplicate recordings in replay")
        require({r["id"] for r in policy["rows"]} == ids, "Different policy samples")
        for r in policy["rows"]:
            source = r["id"]
            event = records[source].event
            require(folds[source] == r["fold"] != 4 and r["event"] == event, source)
            trace = json.loads((folder / f"{source}.json").read_text())
            require(trace["id"] == source and trace["fold"] == r["fold"], source)
            require(r["duration"] == video_duration(records[source].video_path), source)
            points = trace["points"]
            stop = event or r["duration"]
            require(len(points) == math.ceil(stop * 4) - first_tick, source)
            for i, point in enumerate(points):
                require(point["timestamp_s"] == (first_tick + i) / 4 < stop, source)
                require(0 <= point["score"] <= 1, source)
            for key, value in annotate(points, r["threshold"], event).items():
                require(r[key] == value, f"{source} differs on {key}")
        require(summarize(policy["rows"]) == policy["summary"], "Inconsistent replay metrics")


def write_table(models):
    lines = [
        "# Development benchmark",
        "",
        (
            "Each row uses the same 1,200 development videos. AP is averaged over four folds. "
            "The last five columns use pooled scores at 1.5 seconds and a diagnostic cutoff "
            "chosen to reach 80% recall on those scores. FP counts flagged normal midpoints "
            "out of 600. See [the protocol](data-and-evaluation.md) for cutoff selection."
        ),
        "",
        "| Configuration | Mean AP | AP 0.5 s | AP 1 s | AP 1.5 s | Accuracy | Precision | Recall | F1 | FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        m = model["development_only"]["matched_recall"]["1500"]
        values = [model[k] for k in ("mean_ap", "ap_500ms", "ap_1000ms", "ap_1500ms")]
        values += [m[k] for k in ("accuracy", "precision", "recall", "f1")]
        cells = " | ".join(f"{v:.4f}" for v in values)
        lines.append(f"| `{model['mode']}` | {cells} | {m['fp']} |")
    (RUNS / "results.md").write_text("\n".join(lines) + "\n")


def main():
    records = read_recordings(Path("data/nexar"))
    require(len(records) == 1500, "Expected the complete labeled release")
    check_sources(records)
    folds = make_folds(records, 5, 42)
    require(folds == json.loads((RUNS / "folds.json").read_text())["folds"], "Unexpected split")
    review = json.loads((RUNS / "review.json").read_text())
    expected = {}
    for rec in records:
        if folds[rec.video_id] == 4:
            continue
        duration = video_duration(rec.video_path)
        require(not rec.event or rec.event <= duration, rec.video_id)
        for h, end in cutoff_times(rec, duration).items():
            expected[rec.video_id, h] = (folds[rec.video_id], end, rec.target)
    normal = defaultdict(list)
    for i, (source, fold, h, end, target) in enumerate(review["rows"]):
        f, t, y = expected.pop((source, h))
        require(fold == f and target == y and abs(end - t) < 1e-6 and end >= 0, source)
        if not target:
            normal[source].append(i)
    require(not expected and len(normal) == 600, "Missing development sources")
    models = review["models"]
    require(len({m["mode"] for m in models}) == len(models) == 56, "Incomplete model set")
    for model in models:
        scores = np.array(model["scores"])
        require(len(scores) == 3600 and np.all((scores >= 0) & (scores <= 1)), model["mode"])
        repeated = scores[list(normal.values())]
        require(np.ptp(repeated, axis=1).max() < 1e-6, model["mode"])
    sources = {r.video_id: r for r in records}
    check_traces(RUNS / "alerts", folds, sources, per_class=20, first_tick=6)
    check_traces(RUNS / "fusion-smoke", folds, sources, per_class=1, first_tick=8)
    write_table(models)
    print(
        "Verified 1,500 sources, 56 × 3,600 predictions and both rules on 160 DINOv2 and 8 fusion replays."
    )
    print("Aggregate table saved to runs/results.md")


if __name__ == "__main__":
    main()
