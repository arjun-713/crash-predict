"""Frozen video backbones on identical source windows. No remote model code."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch

from .data import HORIZONS_MS, cutoff_times, read_recordings
from .neural import select_device
from .video import sample_frames, video_duration

# Pinned repository, revision, config digest, weights digest, frames, input size.
BACKBONES = {
    "videomae": (
        "MCG-NJU/videomae-base-finetuned-kinetics",
        "488eb9a0565f257b32866000305c8178965eb9f6",
        "6d3c7afb3d1430fa478757425cc9be2fcc50a17bfbf58921e8a9e65bb3b5c568",
        "065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73",
        16,
        224,
    ),
    "vjepa2": (
        "facebook/vjepa2-vitl-fpc64-256",
        "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
        "3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9",
        "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b",
        8,
        256,
    ),
}


def load_video_encoder(name, directory, device):
    from transformers import VideoMAEModel, VJEPA2Model

    repo, rev, config, weights, _, _ = BACKBONES[name]
    root = directory / name
    root.mkdir(parents=True, exist_ok=True)
    for filename, digest in (("config.json", config), ("model.safetensors", weights)):
        path = root / filename
        if not path.exists():
            torch.hub.download_url_to_file(
                f"https://huggingface.co/{repo}/resolve/{rev}/{filename}",
                str(path),
                hash_prefix=digest,
            )
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint checksum at {path}")
    cls = VideoMAEModel if name == "videomae" else VJEPA2Model
    model = cls.from_pretrained(root, local_files_only=True, attn_implementation="sdpa")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    return model.eval().to(device=device, dtype=dtype)


def decode_clips(rec, count, size, span=1.875):
    duration = video_duration(rec.video_path)
    if rec.event is not None and rec.event > duration:
        raise ValueError(f"{rec.video_id}: invalid event time")
    ends = list(cutoff_times(rec, duration).values())
    unique, repeat = np.unique(ends, return_inverse=True)
    if min(ends) < 0:
        raise ValueError("Cutoff before start of video")
    grid = np.maximum(0, unique[:, None] - np.linspace(span, 0, count)).round(9)
    times, indices = np.unique(grid, return_inverse=True)
    frames = np.stack(list(sample_frames(rec.video_path, times.tolist(), size=(size, size))))
    return rec, ends, repeat, frames[indices.reshape(grid.shape)]


@torch.inference_mode()
def encode_clips(model, name, clips, device):
    x = torch.from_numpy(clips).to(device).float().div_(255)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    x = x.permute(0, 1, 4, 2, 3).to(dtype=model.dtype).contiguous()
    tokens = model(x).last_hidden_state if name == "videomae" else model.get_vision_features(x)
    pooled = tokens.float().mean(1).cpu().numpy()
    if not np.isfinite(pooled).all():
        raise ValueError("Non-finite video embedding")
    return pooled


def encode_video(args):
    folds = json.loads(args.splits.read_text())["folds"]
    records = read_recordings(args.data)
    if set(folds) != {r.video_id for r in records} or args.holdout not in folds.values():
        raise ValueError("Invalid split manifest")
    records = [r for r in records if folds[r.video_id] != args.holdout]
    name = args.backbone
    device = select_device(args.device)
    args.events.emit("activity", f"Loading {name}", device=str(device))
    maps = []
    if name == "resnet4":
        from torchvision.models import ResNet18_Weights, resnet18

        digest = "ResNet18_Weights.IMAGENET1K_V1"
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
        stem = torch.nn.Sequential(*list(net.children())[:-3], net.layer4[0])
        decode = partial(decode_clips, count=16, size=224, span=3.75)
    else:
        *_, digest, count, size = BACKBONES[name]
        model = load_video_encoder(name, args.weights_dir, device)
        decode = partial(decode_clips, count=count, size=size)
    rows, features = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(records), 12):
            for rec, ends, repeat, clips in pool.map(decode, records[start : start + 12]):
                if name == "resnet4":
                    with torch.inference_mode():
                        x = torch.from_numpy(clips).flatten(0, 1).to(device).float() / 255
                        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
                            [0.229, 0.224, 0.225]
                        )
                        hidden = stem(x.permute(0, 3, 1, 2))
                        pooled = net.layer4[1](hidden).mean((2, 3)).reshape(len(clips), 16, 512)
                        features.append(pooled.cpu().numpy()[repeat])
                        maps.append(hidden[15::16].half().cpu().numpy()[repeat])
                else:
                    features.append(encode_clips(model, name, clips, device)[repeat])
                rows.extend(
                    (rec.video_id, h, end, rec.target)
                    for h, end in zip(HORIZONS_MS, ends, strict=True)
                )
                i = len(features)
                if i == 1 or i % 10 == 0 or i == len(records):
                    args.events.emit(
                        "progress",
                        f"Encoding {name}",
                        source=rec.video_id,
                        endpoint_s=ends[-1],
                        current=i,
                        total=len(records),
                        unit="videos",
                        device=str(device),
                    )
                if i % 100 == 0:
                    print(f"{name} {i}/{len(records)}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    with args.output.open("wb") as handle:
        np.savez(
            handle,
            ids=ids,
            horizons=horizons,
            endpoints=endpoints,
            targets=targets,
            backbone=name,
            weights=digest,
            features=np.concatenate(features),
            **({"maps": np.concatenate(maps)} if maps else {}),
        )
