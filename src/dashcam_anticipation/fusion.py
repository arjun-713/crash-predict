"""Refit the best development ranker and reproduce both feature streams during replay."""

import json
from math import ceil

import joblib
import numpy as np
import torch

from . import dino
from .evaluation import classification_metrics, early_threshold, write_json
from .foundation import BACKBONES, encode_clips, load_video_encoder
from .neural import select_device
from .probes import classifier, feature_matrix
from .video import sample_frames, video_duration
from .video_benchmark import aligned, teacher_scores


def cutoffs(y, h, scores):
    normal = scores[(h == 1500) & (y == 0)]
    return {
        "threshold": early_threshold(y, h, scores),
        "strict_threshold": float(np.quantile(normal, 0.95, method="higher")),
    }


def fit_fusion(args):
    folds = json.loads(args.splits.read_text())["folds"]
    with (
        np.load(args.features, allow_pickle=False) as video,
        np.load(args.scene, allow_pickle=False) as scene,
    ):
        ids, y, h = video["ids"], video["targets"], video["horizons"]
        if (
            args.holdout not in folds.values()
            or set(ids) != {s for s, f in folds.items() if f != args.holdout}
            or video["backbone"].item() != "vjepa2"
            or video["weights"].item() != BACKBONES["vjepa2"][3]
            or scene["weights"].item() != dino.WEIGHTS_SHA256
        ):
            raise ValueError("Unexpected development sources or encoder weights")
        x = np.hstack([video["features"], feature_matrix(scene)[aligned(video, scene)]])
    groups = np.array([folds[s] for s in ids])
    scores = np.full(len(y), np.nan)
    thresholds = {}
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "mode": "vjepa2_scene",
        "encoder_sha256": dino.WEIGHTS_SHA256,
        "video_sha256": BACKBONES["vjepa2"][3],
    }
    for fold in np.unique(groups):
        train = groups != fold
        inner = teacher_scores(x, y, groups, train)
        thresholds[int(fold)] = cutoffs(y[train], h[train], inner)
        fit = classifier("dino_fusion").fit(x[train], y[train])
        scores[~train] = fit.predict_proba(x[~train])[:, 1]
        joblib.dump(
            {
                **provenance,
                **thresholds[int(fold)],
                "model": fit,
                "validation_fold": int(fold),
                "reserved_fold": args.holdout,
                "source_folds": folds,
            },
            args.output / f"replay-fold{fold}-vjepa2_scene.joblib",
        )
    refit = cutoffs(y, h, scores)
    report = {
        "thresholds_by_outer_fold": thresholds,
        "refit": refit,
        "reserved_fold": args.holdout,
        "pooled_outer_metrics": {
            key: classification_metrics(
                y, h, scores, np.array([thresholds[f][key] for f in groups])
            )
            for key in refit
        },
    }
    write_json(args.output / "inner-calibration.json", report)
    bundle = {
        "model": classifier("dino_fusion").fit(x, y),
        **provenance,
        **refit,
    }
    joblib.dump(bundle, args.output / "development-vjepa2_scene.joblib")
    print(json.dumps(report["pooled_outer_metrics"]["threshold"]["1500"], indent=2))


def frame_batches(path, grid, size, batch=4):
    """Decode in time order and retain only frames needed by overlapping windows."""
    times, indexes = np.unique(grid.round(9), return_inverse=True)
    frames = sample_frames(path, times.tolist(), size=size)
    buffer = {}
    next_frame = 0
    for i in range(0, len(grid), batch):
        rows = indexes.reshape(grid.shape)[i : i + batch]
        while next_frame <= rows[-1, -1]:
            buffer[next_frame] = next(frames)
            next_frame += 1
        yield np.stack([buffer[j] for j in rows.flat]).reshape(*rows.shape, *size, 3)
        if i + batch < len(grid):
            first = indexes.reshape(grid.shape)[i + batch, 0]
            buffer = {j: image for j, image in buffer.items() if j >= first}


@torch.inference_mode()
def replay_fusion(args, bundle, *, encoder=None, video_encoder=None, progress=None, end=None):
    if (
        bundle["encoder_sha256"] != dino.WEIGHTS_SHA256
        or bundle["video_sha256"] != BACKBONES["vjepa2"][3]
    ):
        raise ValueError("Fusion encoder weights differ from the fitted model")
    duration = video_duration(args.video)
    stop = duration if end is None else min(end, duration)
    endpoints = np.arange(8, ceil(stop * 4)) / 4
    if not len(endpoints):
        raise ValueError("Fusion needs a recording longer than 2 seconds.")
    device = select_device(args.device)
    if encoder is None:
        encoder = dino.load_encoder(args.checkpoint, device)
    if video_encoder is None:
        video_encoder = load_video_encoder("vjepa2", args.weights_dir, device)
    count, size = BACKBONES["vjepa2"][-2:]
    videos = frame_batches(
        args.video, endpoints[:, None] - np.linspace(1.875, 0, count), (size, size)
    )
    scenes = frame_batches(args.video, endpoints[:, None] - dino.OFFSETS, dino.SIZE)
    points = []
    for clips, frames in zip(videos, scenes, strict=True):
        temporal = encode_clips(video_encoder, "vjepa2", clips, device)
        tokens = dino.encode_frames(encoder, frames.reshape(-1, *dino.SIZE, 3), device)
        indices = np.arange(len(tokens)).reshape(len(clips), -1)
        spatial = feature_matrix(dino.describe(tokens, indices))
        scores = bundle["model"].predict_proba(np.hstack([temporal, spatial]))[:, 1]
        for score in scores:
            points.append({"timestamp_s": float(endpoints[len(points)]), "score": float(score)})
        if progress:
            progress(len(points), len(endpoints))
    return points
