"""Replay the saved accuracy-study classifiers on an unlabelled local recording."""

from math import ceil

import numpy as np
import torch

from . import context, dino, foundation
from .fusion import frame_batches
from .neural import select_device
from .probes import feature_matrix
from .tuning import BASE, LONG, NEURAL, context_blocks, score_candidate
from .video import video_duration


def inputs(heads):
    keys = set()
    for name in heads:
        if name in NEURAL:
            keys.update(("scene", "video", "regions"))
        else:
            keys.update((BASE | LONG)[name][0])
    return keys


def sampling_grids(duration, keys):
    """Use the same frame offsets as training, with complete history for every head."""
    long = bool(keys - {"scene", "video", "motion", "mae"})
    first = ceil(4 * (context.SPAN if long else 1.875))
    ends = np.arange(first, ceil(duration * 4)) / 4
    if not len(ends):
        raise ValueError("Recording too short for a full window with this model")
    grids = {}
    for kind, backbone, span in [
        ("video", "vjepa2", 1.875),
        ("mae", "videomae", 1.875),
        ("context", "vjepa2", context.SPAN),
    ]:
        if kind in keys or (kind == "context" and long):
            count, size = foundation.BACKBONES[backbone][-2:]
            grids[kind] = (ends[:, None] - np.linspace(span, 0, count), (size, size))
    if {"scene", "motion"} & keys:
        grids["scene"] = ends[:, None] - dino.OFFSETS, dino.SIZE
    return ends, grids


@torch.inference_mode()
def replay_tuned(args, bundle):
    heads = bundle["heads"]
    ends, grids = sampling_grids(video_duration(args.video), inputs(heads))
    device = select_device(args.device)
    if "scene" in grids:
        scene = dino.load_encoder(args.checkpoint, device)
    if "video" in grids or "context" in grids:
        video = foundation.load_video_encoder("vjepa2", args.weights_dir, device)
    if "mae" in grids:
        mae = foundation.load_video_encoder("videomae", args.weights_dir, device)
    streams = [frame_batches(args.video, grid, size) for grid, size in grids.values()]
    points = []
    for batch in zip(*streams, strict=True):
        blocks = {}
        for key, frames in zip(grids, batch, strict=True):
            if key == "scene":
                tokens = dino.encode_frames(scene, frames.reshape(-1, *dino.SIZE, 3), device)
                ix = np.arange(len(tokens)).reshape(len(frames), -1)
                blocks[key] = feature_matrix(dino.describe(tokens, ix))
            elif key == "context":
                raw = context.describe_context(video, frames, device)
                blocks.update(context_blocks(**raw))
                blocks["regions"] = raw["regions"]
            elif key == "mae":
                blocks[key] = foundation.encode_clips(mae, "videomae", frames, device)
            else:
                blocks[key] = foundation.encode_clips(video, "vjepa2", frames, device)
        scores = np.mean(
            [
                score_candidate(k, head, blocks, slice(None), args.device)
                for k, head in heads.items()
            ],
            axis=0,
        )
        for score in scores:
            points.append({"timestamp_s": float(ends[len(points)]), "score": float(score)})
    return points
