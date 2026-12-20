"""Detect road vehicles once per frame, associate them separately for each causal window."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import HORIZONS_MS, cutoff_times, read_recordings
from .video import sample_frames, video_duration

HZ = 4
STEPS = 7
MAX_OBJECTS = 16
VEHICLES = (3, 4, 6, 8)  # COCO car, motorcycle, bus and truck
MIN_SCORE = 0.30


def decode_windows(recording):
    duration = video_duration(recording.video_path)
    if recording.event is not None and recording.event > duration:
        raise ValueError(f"{recording.video_id}: event after end of video")
    ends = list(cutoff_times(recording, duration).values())
    if min(ends) < (STEPS - 1) / HZ:
        raise ValueError(f"{recording.video_id}: short tracking history")
    grid = [[round(end - k / HZ, 9) for k in reversed(range(STEPS))] for end in ends]
    times, indices = np.unique(grid, return_inverse=True)
    frames = np.stack(list(sample_frames(recording.video_path, times.tolist(), size=(320, 568))))
    return recording, ends, frames, indices.reshape(len(ends), STEPS)


class VehicleDetector:
    def __init__(self, device):
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.name = str(weights)
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval().to(device)
        self.device = device

    def __call__(self, frames):
        import torch
        from torchvision.ops import nms

        m = self.model
        with torch.inference_mode():
            x = torch.from_numpy(frames).permute(0, 3, 1, 2).to(self.device).float() / 255
            images, _ = m.transform(list(x))
            features = list(m.backbone(images.tensors).values())
            out = m.head(features)
            anchors = m.anchor_generator(images, features)
            # Decode and suppress on CPU so the GPU doesn't need a platform-specific NMS op.
            probs = out["cls_logits"].softmax(-1).cpu()[:, :, list(VEHICLES)]
            offsets = out["bbox_regression"].cpu()
            results = []
            for pred, delta, anchor in zip(probs, offsets, anchors, strict=True):
                scores, classes = pred.max(1)
                good = scores >= MIN_SCORE
                boxes = m.box_coder.decode_single(delta[good], anchor.cpu()[good])
                boxes = (boxes / 320).clamp(0, 1)
                keep = nms(boxes, scores[good], 0.45)[:MAX_OBJECTS]
                labels = torch.tensor(VEHICLES)[classes[good][keep]]
                results.append(
                    torch.column_stack([boxes[keep], scores[good][keep], labels]).numpy()
                )
            return results


def associate(frames):
    """Return [time, detection, xyxy + score + category + track ID]. Zero ID means padding."""
    tracks = np.zeros((len(frames), MAX_OBJECTS, 7), dtype=np.float32)
    active = {}
    next_id = 1
    for tick, detections in enumerate(frames):
        if not len(detections):
            continue
        rows = tracks[tick, : len(detections)]
        rows[:, :6] = detections
        boxes = rows[:, :4]
        active = {i: state for i, state in active.items() if tick - state[0] <= 2}
        if active:
            keys = list(active)
            predicted = np.stack([b + v * (tick - t) for t, b, v in active.values()])[:, None, :]
            size = np.maximum(predicted[..., 2:] - predicted[..., :2], 1e-4)
            area = size.prod(-1)
            new_area = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
            inter = np.maximum(
                0,
                np.minimum(predicted[..., 2:], boxes[:, 2:])
                - np.maximum(predicted[..., :2], boxes[:, :2]),
            ).prod(-1)
            iou = inter / np.maximum(area + new_area - inter, 1e-8)
            center_diff = (
                predicted[..., 2:] + predicted[..., :2] - boxes[:, 2:] - boxes[:, :2]
            ) / 2
            distance = np.linalg.norm(center_diff / np.maximum(size, 0.05), axis=-1)
            change = np.abs(np.log(np.maximum(new_area, 1e-8) / area))
            cost = 1 - iou + 0.35 * distance + 0.15 * change
            cost[(distance > 1.2) | (change > 1.25) | ((iou < 0.04) & (distance > 0.65))] = 100
            a, b = linear_sum_assignment(cost)
            for prev, curr in zip(a, b, strict=True):
                if cost[prev, curr] < 100:
                    rows[curr, 6] = keys[prev]
        for row in rows:
            key = int(row[6])
            velocity = np.zeros(4)
            if key:
                last, old, _ = active[key]
                velocity = np.tile(
                    ((row[:2] + row[2:4]) - (old[:2] + old[2:])) / (2 * (tick - last)), 2
                )
            else:
                key = next_id
                next_id += 1
                row[6] = key
            active[key] = tick, row[:4].copy(), velocity
    return tracks


def extract_tracks(args):
    from .neural import select_device

    folds = json.loads(args.splits.read_text())["folds"]
    records = read_recordings(args.data)
    if set(folds) != {r.video_id for r in records} or args.holdout not in folds.values():
        raise ValueError("Check recording IDs and reserved fold")
    records = [r for r in records if folds[r.video_id] != args.holdout]
    device = select_device(args.device)
    args.events.emit("activity", "Loading SSDLite vehicle detector", device=str(device))
    detector = VehicleDetector(device)
    rows, windows = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(records), 24):
            for record, ends, frames, grids in pool.map(
                decode_windows, records[start : start + 24]
            ):
                detections = detector(frames)
                for horizon, end, grid in zip(HORIZONS_MS, ends, grids, strict=True):
                    rows.append((record.video_id, horizon, end, record.target))
                    windows.append(associate([detections[k] for k in grid]))
                n = len(windows) // 3
                if n == 1 or n % 10 == 0 or n == len(records):
                    args.events.emit(
                        "progress",
                        "Detecting and tracking vehicles",
                        device=str(device),
                        current=n,
                        total=len(records),
                        unit="videos",
                        source=record.video_id,
                        endpoint_s=ends[-1],
                        target=record.target,
                        vehicles=int((windows[-1][-1, :, 6] > 0).sum()),
                    )
                if n == 1 or n % 100 == 0:
                    print(f"Tracked {n}/{len(records)} videos", flush=True)
    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(
            handle,
            ids=ids,
            horizons=horizons,
            endpoints=endpoints,
            targets=targets,
            tracks=np.stack(windows),
            detector=detector.name,
            hz=HZ,
            min_score=MIN_SCORE,
        )
