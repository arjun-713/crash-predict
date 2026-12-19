"""Nexar CSV ingestion and source-level split manifests."""

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

HORIZONS_MS = (500, 1000, 1500)


@dataclass(frozen=True)
class Recording:
    video_id: str
    video_path: Path
    target: int
    event: float | None
    alert: float | None


def read_recordings(root: Path) -> list[Recording]:
    recordings = []
    seen = set()
    with (root / "train.csv").open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "target", "time_of_event", "time_of_alert"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"train.csv must include {', '.join(sorted(required))}")
        for row in reader:
            video_id = row["id"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id) or video_id in seen:
                raise ValueError(f"Invalid or duplicate video ID {video_id!r}")
            seen.add(video_id)
            target = int(row["target"])
            event = float(row["time_of_event"]) if row["time_of_event"].strip() else None
            alert = float(row["time_of_alert"]) if row["time_of_alert"].strip() else None
            if target not in (0, 1):
                raise ValueError(f"{video_id}: target must be 0 or 1")
            if target == 1 and (
                event is None
                or alert is None
                or not (math.isfinite(event) and 0 <= alert <= event and event > 0)
            ):
                raise ValueError(f"{video_id}: expected 0 <= alert <= event with a positive event")
            if target == 0 and (event is not None or alert is not None):
                raise ValueError(f"{video_id}: negative recording has event or alert metadata")
            path = root / "train" / f"{video_id}.mp4"
            if not path.is_file():
                raise ValueError(f"Missing video: {path}")
            recordings.append(Recording(video_id, path, target, event, alert))
    if not recordings:
        raise ValueError("train.csv contains no recordings")
    return sorted(recordings, key=lambda recording: recording.video_id)


def make_folds(recordings: list[Recording], n_splits: int, seed: int) -> dict[str, int]:
    targets = [recording.target for recording in recordings]
    if n_splits < 2 or min(targets.count(0), targets.count(1)) < n_splits:
        raise ValueError("Each class needs at least as many recordings as the number of folds")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return {
        recordings[index].video_id: fold
        for fold, (_, validation_indices) in enumerate(splitter.split(targets, targets))
        for index in validation_indices
    }


def cutoff_times(recording: Recording, duration: float) -> dict[int, float]:
    if recording.event is None:
        return dict.fromkeys(HORIZONS_MS, duration / 2)
    return {horizon: recording.event - horizon / 1000 for horizon in HORIZONS_MS}
