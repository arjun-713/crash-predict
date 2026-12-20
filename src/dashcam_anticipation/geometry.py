"""Monocular image-plane features. All rates use only past and current detections."""

import numpy as np

from .tracking import HZ, MAX_OBJECTS, STEPS

ROAD_MODES = ("boxes_only", "geometry_only", "dino_boxes", "dino_geometry")
BOX = (
    "visible",
    "x",
    "y",
    "width",
    "height",
    "bottom",
    "area",
    "centered",
    "center_area",
    "confidence",
)
MOTION = (
    "history",
    "vx",
    "vy",
    "toward_center",
    "scale_rate",
    "closing",
    "projected_center",
    "crossing",
    "closing_center",
    "closing_area",
    "time_proximity",
    "time_valid",
)


def read_tracks(path, reference):
    with np.load(path, allow_pickle=False) as cache:
        for field in ("ids", "horizons", "endpoints", "targets"):
            if not np.array_equal(reference[field], cache[field]):
                raise ValueError(f"Tracking cache differs in {field}")
        tracks = cache["tracks"]
        if (
            tracks.shape != (len(reference["ids"]), STEPS, MAX_OBJECTS, 7)
            or int(cache["hz"]) != HZ
            or not np.isfinite(tracks).all()
        ):
            raise ValueError("Invalid track dimensions, values or sampling rate")
        return tracks


def agent_features(tracks):
    """Estimate local rates per ID from up to five recent observations."""
    attrs = np.zeros((*tracks.shape[:-1], len(BOX) + len(MOTION)), dtype=np.float32)
    for n, window in enumerate(tracks):
        history = {}
        for t, frame in enumerate(window):
            for j in np.flatnonzero(frame[:, 6] > 0):
                left, top, right, bottom, confidence, _, key = frame[j].tolist()
                w, h = right - left, bottom - top
                if min(w, h) <= 0:
                    continue
                x, y = (left + right) / 2, (top + bottom) / 2
                area = w * h
                size = area**0.5
                centered = max(0, 1 - 2 * abs(x - 0.5))
                out = attrs[n, t, j]
                out[: len(BOX)] = [
                    1,
                    x,
                    y,
                    w,
                    h,
                    bottom,
                    area,
                    centered,
                    area * centered,
                    confidence,
                ]
                points = history.setdefault(key, [])
                points.append((t / HZ, x, y, size))
                if len(points) < 3:
                    continue
                samples = np.array(points[-5:])
                dt = samples[:, 0] - samples[:, 0].mean()
                vx, vy, ds = (dt @ samples[:, 1:]) / (dt @ dt)
                rate = float(np.clip(ds / size, -3, 3))
                closing = max(0, rate)
                toward = -np.sign(x - 0.5) * vx
                projected = max(0, 1 - 2 * abs(x + vx - 0.5))
                crossing = float((x - 0.5) * (x + vx - 0.5) <= 0 and abs(vx) > 0.01)
                # Constant-size object approaching along the optical axis: s / (ds/dt).
                # A zero validity flag distinguishes a missing estimate from an imminent event.
                valid = rate > 0.1
                proximity = 1 - 1 / (10 * rate) if valid else 0
                out[len(BOX) :] = [
                    len(points) / STEPS,
                    vx,
                    vy,
                    toward,
                    rate,
                    closing,
                    projected,
                    crossing,
                    closing * centered,
                    closing * area,
                    proximity,
                    float(valid),
                ]
    return attrs


def aggregate(agents):
    """Summarize presence, scale, movement and strongest closing signal per window."""
    peak = agents.max(axis=2)
    count = agents[..., 0].sum(axis=2)
    return np.column_stack(
        [
            peak[:, -1],
            peak.max(1),
            peak.mean(1),
            peak[:, -1] - peak[:, 0],
            count[:, -1],
            count.max(1),
            count.mean(1),
        ]
    )


def road_features(mode, dino, agents):
    if mode not in ROAD_MODES:
        raise ValueError(f"Unknown road model {mode}")
    attrs = agents[..., : len(BOX)] if mode in ("boxes_only", "dino_boxes") else agents
    summary = aggregate(attrs)
    return np.column_stack([dino, summary]) if mode.startswith("dino_") else summary
