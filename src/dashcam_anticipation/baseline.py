"""CPU RGB and optical-flow baseline, with validation scores at three horizons."""

import itertools
from collections.abc import Iterator

import numpy as np
from skimage.color import rgb2gray
from skimage.registration import optical_flow_ilk
from skimage.transform import downscale_local_mean
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Recording
from .video import IMAGE_SIZE, recording_windows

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
) -> Iterator[tuple[int, float, dict[str, np.ndarray]]]:
    descriptions = {}
    for horizon, end, frames in recording_windows(recording):
        if end not in descriptions:
            descriptions[end] = describe_window(frames)
        yield horizon, end, descriptions[end]


def fit_model(features: np.ndarray, targets: np.ndarray):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(features, targets)
