"""CPU RGB and optical-flow baseline, with validation scores at three horizons."""

import itertools

import numpy as np
from skimage.color import rgb2gray
from skimage.registration import optical_flow_ilk
from skimage.transform import downscale_local_mean
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import HORIZONS_MS, Recording, cutoff_times
from .video import IMAGE_SIZE, video_duration, windows_at

MODES = ("rgb", "flow", "rgb_flow")


def describe_window(frames: list[np.ndarray]) -> dict[str, np.ndarray]:
    pool_size = IMAGE_SIZE // 8
    rgb = downscale_local_mean(frames[-1], (pool_size, pool_size, 1))
    gray = [rgb2gray(frame) for frame in frames[-4:]]
    flow_features = []
    for previous, current in itertools.pairwise(gray):
        vertical, horizontal = optical_flow_ilk(previous, current, radius=5, num_warp=3)
        magnitude = np.hypot(vertical, horizontal)
        pooled = downscale_local_mean(
            np.dstack((horizontal, vertical, magnitude)), (pool_size, pool_size, 1)
        )
        flow_features.append(pooled.ravel() / IMAGE_SIZE)
    motion = np.concatenate(flow_features)
    spatial = rgb.astype(np.float32).ravel() / 255.0
    return {"rgb": spatial, "flow": motion, "rgb_flow": np.concatenate((spatial, motion))}


def recording_features(
    recording: Recording,
) -> dict[int, tuple[float, dict[str, np.ndarray]]]:
    duration = video_duration(recording.video_path)
    if recording.event is not None and recording.event > duration:
        raise ValueError(f"{recording.video_id}: annotated event is after the video ends")
    cutoffs = cutoff_times(recording, duration)
    descriptions = {
        end: describe_window(frames)
        for end, frames in windows_at(recording.video_path, sorted(set(cutoffs.values())))
    }
    return {horizon: (end, descriptions[end]) for horizon, end in cutoffs.items()}


def fit_model(features: np.ndarray, targets: np.ndarray):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(features, targets)


def horizon_metrics(
    targets: np.ndarray, horizons: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    metrics = {}
    for horizon in HORIZONS_MS:
        mask = horizons == horizon
        if set(targets[mask]) != {0, 1}:
            raise ValueError(f"AP at {horizon} ms requires both classes")
        metrics[f"ap_{horizon}ms"] = float(average_precision_score(targets[mask], scores[mask]))
    metrics["mean_ap"] = sum(metrics.values()) / len(metrics)
    return metrics
