"""Join out-of-fold attention samples to the exact predictions shown in the dashboard."""

import math

import numpy as np

from .tracking import HZ, MAX_OBJECTS, STEPS


def attention_review(directory, keys, scores):
    windows = {}
    for fold in sorted({key[0] for key in keys}):
        with np.load(directory / f"fold{fold}-attention.npz", allow_pickle=False) as data:
            spatial, temporal, tracks = data["spatial"], data["temporal"], data["tracks"]
            shape = (len(data["ids"]), STEPS, MAX_OBJECTS)
            if spatial.shape != shape or temporal.shape != shape[:2] or tracks.shape != (*shape, 7):
                raise ValueError("Invalid attention dimensions")
            visible = tracks[..., 6] > 0
            for weights, mask in ((spatial, visible), (temporal, visible.any(-1))):
                if (
                    np.any(weights < 0)
                    or np.any(weights[~mask])
                    or not np.allclose(weights.sum(-1), mask.any(-1), atol=1e-5)
                ):
                    raise ValueError("Invalid attention weights or padding")
            rows = zip(
                data["ids"],
                data["horizons"],
                data["endpoints"],
                data["targets"],
                data["scores"],
                tracks,
                spatial,
                temporal,
                strict=True,
            )
            for source, horizon, end, target, score, boxes, objects, times in rows:
                key = fold, str(source), int(horizon), float(end), int(target)
                if (
                    key in windows
                    or key not in scores
                    or not math.isclose(float(score), scores[key], abs_tol=1e-7)
                ):
                    raise ValueError("Attention samples differ from agent_attention predictions")
                samples = []
                for frame, weights, weight in zip(boxes, objects, times, strict=True):
                    vehicles = [
                        [
                            *(round(float(v), 5) for v in frame[i, :4]),
                            int(frame[i, 6]),
                            round(float(weights[i]), 5),
                        ]
                        for i in np.flatnonzero(frame[:, 6] > 0)
                    ]
                    samples.append([round(float(weight), 5), vehicles])
                windows[key] = samples
    if windows.keys() != set(keys):
        raise ValueError("Missing attention samples for dashboard rows")
    return {"hz": HZ, "windows": [windows[key] for key in keys]}
