"""Causal, higher-resolution DINOv2 features for the development benchmark."""

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import timm
import torch
from torch.nn import functional as F

from .data import HORIZONS_MS, cutoff_times, read_recordings
from .video import sample_frames, video_duration

WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
SIZE = (224, 392)
OFFSETS = (1.5, 1.0, 0.5, 0.0)


def load_encoder(path: Path, device: torch.device):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(path), hash_prefix=WEIGHTS_SHA256)
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected DINOv2 checkpoint checksum at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.pop("mask_token")  # Used only for masked pretraining.
    model = timm.create_model(
        "vit_small_patch14_dinov2",
        pretrained=False,
        num_classes=0,
        img_size=518,
        dynamic_img_size=True,
    )
    model.load_state_dict(state)
    return model.eval().to(device)


def decode_negatives(recording):
    """Decode four alternative windows without traversing the entire recording."""
    duration = video_duration(recording.video_path)
    ends = [duration * fraction for fraction in (0.15, 0.32, 0.68, 0.85)]
    frames = []
    for end in ends:
        if end < OFFSETS[0]:
            raise ValueError(f"{recording.video_id}: insufficient history for mining")
        times = [round(end - offset, 9) for offset in OFFSETS]
        frames.extend(sample_frames(recording.video_path, times, size=SIZE))
    return recording, ends, np.stack(frames), np.arange(len(frames)).reshape(len(ends), -1)


def decode(recording):
    duration = video_duration(recording.video_path)
    if recording.event is not None and recording.event > duration:
        raise ValueError(f"{recording.video_id}: event after end of video")
    ends = list(cutoff_times(recording, duration).values())
    if min(ends) < 0:
        raise ValueError(f"{recording.video_id}: cutoff before start of video")
    grids = [[max(0.0, round(end - offset, 9)) for offset in OFFSETS] for end in ends]
    times, indices = np.unique(grids, return_inverse=True)
    frames = np.stack(list(sample_frames(recording.video_path, times.tolist(), size=SIZE)))
    return recording, ends, frames, indices.reshape(len(ends), len(OFFSETS))


def encode_frames(encoder, frames, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).to(device).float() / 255
    return encoder.forward_features((pixels - mean) / std).cpu()


def describe(tokens, indices):
    # Select each window before computing changes. Overlapping windows share only frame encodes.
    patches = tokens[:, 1:].reshape(len(tokens), SIZE[0] // 14, SIZE[1] // 14, -1)
    pooled = patches.mean((1, 2))
    center = patches[:, 5:13, 6:22].mean((1, 2))
    unit = F.normalize(patches, dim=-1)[indices]
    changes = 1 - (unit[:, 1:] * unit[:, :-1]).sum(-1)
    return {
        "cls": tokens[:, 0][indices].numpy(),
        "patch": pooled[indices].numpy(),
        "center": center[indices].numpy(),
        "changes": changes.numpy(),
    }


@torch.inference_mode()
def encode_dino(args):
    from .neural import select_device

    manifest = json.loads(args.splits.read_text())
    folds = manifest["folds"]
    recordings = read_recordings(args.data)
    if set(folds) != {r.video_id for r in recordings} or args.holdout not in folds.values():
        raise ValueError("Check source IDs and reserved fold in the split manifest")
    recordings = [r for r in recordings if folds[r.video_id] != args.holdout]
    if args.negatives:
        recordings = [r for r in recordings if r.target == 0]
    decoder = decode_negatives if args.negatives else decode
    stage = "Encoding normal driving windows" if args.negatives else "Encoding DINOv2 frames"
    device = select_device(args.device)
    args.events.emit("activity", "Loading DINOv2 ViT-S/14", device=str(device))
    encoder = load_encoder(args.checkpoint, device)
    rows, columns = [], {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Bound decoded frames in memory even when the GPU is slower than the decoder.
        for start in range(0, len(recordings), 24):
            for rec, ends, frames, indices in pool.map(decoder, recordings[start : start + 24]):
                tokens = encode_frames(encoder, frames, device)
                for name, values in describe(tokens, indices).items():
                    columns.setdefault(name, []).append(values)
                for h, end in zip(
                    [0] * len(ends) if args.negatives else HORIZONS_MS, ends, strict=True
                ):
                    rows.append((rec.video_id, h, end, rec.target))
                index = len(rows) // len(ends)
                if index == 1 or index % 10 == 0 or index == len(recordings):
                    args.events.emit(
                        "progress",
                        stage,
                        endpoint_s=ends[-1],
                        current=index,
                        total=len(recordings),
                        device=str(device),
                        source=rec.video_id,
                        unit="videos",
                    )
                if index % 100 == 0 or index == len(recordings):
                    print(f"Encoded {index}/{len(recordings)} videos", flush=True)
    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez(
            handle,
            ids=ids,
            horizons=horizons,
            endpoints=endpoints,
            targets=targets,
            weights=WEIGHTS_SHA256,
            **{k: np.concatenate(v) for k, v in columns.items()},
        )


@torch.inference_mode()
def replay_dino(args, bundle, *, encoder=None, end=None, progress=None):
    """Encode each frame once at 4 Hz, scoring four half-second-spaced frames per tick."""
    from .geometry import ROAD_MODES, agent_features, road_features
    from .neural import select_device
    from .probes import feature_matrix
    from .tracking import VehicleDetector, associate

    if bundle["encoder_sha256"] != WEIGHTS_SHA256:
        raise ValueError("Replay checkpoint does not match the model's feature encoder")
    ticks_per_second = 4
    lags = np.array([round(offset * ticks_per_second) for offset in OFFSETS])
    history = int(lags.max())
    duration = video_duration(args.video)
    ticks = math.ceil((duration if end is None else min(duration, end)) * ticks_per_second)
    if ticks <= history:
        raise ValueError("Video is too short for 1.5 seconds of history")
    device = select_device(args.device)
    if encoder is None:
        encoder = load_encoder(args.checkpoint, device)
    times = [tick / ticks_per_second for tick in range(ticks)]
    samples = sample_frames(args.video, times, size=SIZE)
    detector = None
    if bundle["mode"] in ROAD_MODES:
        detector = VehicleDetector(device)
        vehicle_samples = sample_frames(args.video, times, size=(320, 568))
        boxes = []
    points, previous = [], None
    for start in range(0, ticks, 12):
        frames = np.stack(list(islice(samples, 12)))
        tokens = encode_frames(encoder, frames, device)
        if previous is not None:
            tokens = torch.cat([previous, tokens])
        indices = np.arange(history, len(tokens))[:, None] - lags
        features = feature_matrix(describe(tokens, indices))
        if detector is not None:
            boxes.extend(detector(np.stack(list(islice(vehicle_samples, 12)))))
            windows = np.stack(
                [associate(boxes[i - history : i + 1]) for i in range(history, len(boxes))]
            )
            features = road_features(bundle["mode"], features, agent_features(windows))
            boxes = boxes[-history:]
        scores = bundle["model"].predict_proba(features)[:, 1]
        for tick, score in enumerate(scores, start=max(history, start)):
            points.append({"timestamp_s": times[tick], "score": float(score)})
        previous = tokens[-history:]
        if progress:
            progress(min(start + len(frames), ticks), ticks)
    return points
