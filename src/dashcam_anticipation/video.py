"""Sample video frames by presentation timestamp using past frames only."""

import itertools
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack, closing
from math import floor
from pathlib import Path

import av
import numpy as np

from .data import Recording, cutoff_times

FPS = 8
WINDOW_FRAMES = 16
IMAGE_SIZE = 96
WINDOW_SPAN = (WINDOW_FRAMES - 1) / FPS


def video_duration(path: Path) -> float:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is not None:
            return float(stream.duration * stream.time_base)
        if container.duration is not None:
            return container.duration / av.time_base
    raise ValueError(f"{path}: missing duration metadata")


def letterbox(frame: av.VideoFrame, size: tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE)) -> np.ndarray:
    out_height, out_width = size
    height, width = frame.height, frame.width
    scale = min(out_height / height, out_width / width)
    resized = frame.reformat(
        width=max(1, round(width * scale)),
        height=max(1, round(height * scale)),
        format="rgb24",
    ).to_ndarray()
    canvas = np.zeros((out_height, out_width, 3), dtype=np.uint8)
    top = (out_height - resized.shape[0]) // 2
    left = (out_width - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def sample_frames(
    path: Path,
    timestamps: list[float],
    *,
    seek: bool = True,
    size: tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE),
) -> Iterator[np.ndarray]:
    """Yield the last decoded frame at or before each requested elapsed time."""
    if not timestamps:
        return
    if timestamps[0] < 0 or any(a >= b for a, b in itertools.pairwise(timestamps)):
        raise ValueError("Sample times must be nonnegative and strictly increasing")
    with ExitStack() as stack:
        container = stack.enter_context(av.open(str(path)))
        stream = container.streams.video[0]
        origin = (
            float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        )
        decoded = container.decode(stream)
        if seek and origin is not None and timestamps[0] >= 2.0:
            try:
                offset = floor((origin + timestamps[0]) / float(stream.time_base))
                container.seek(offset, stream=stream, backward=True)
                decoded = container.decode(stream)
                first = next(decoded, None)
            except av.FFmpegError:
                first = None
            if (
                first is not None
                and first.time is not None
                and first.time - origin <= timestamps[0]
            ):
                decoded = itertools.chain((first,), decoded)
            else:
                # Some streams seek past the requested time. Decode from the start on fallback.
                container = stack.enter_context(av.open(str(path)))
                stream = container.streams.video[0]
                decoded = container.decode(stream)
        index = 0
        previous_time = None
        previous_frame = None
        previous_image = None
        for frame in decoded:
            if frame.time is None:
                raise ValueError(f"{path}: encountered a frame without a presentation timestamp")
            if origin is None:
                origin = frame.time
            elapsed = frame.time - origin
            if previous_time is not None and elapsed < previous_time:
                raise ValueError(f"{path}: presentation timestamps are out of order")
            while index < len(timestamps) and timestamps[index] < elapsed:
                if previous_frame is None:
                    raise ValueError(f"{path}: first frame starts after the first requested sample")
                if previous_image is None:
                    previous_image = letterbox(previous_frame, size)
                yield previous_image
                index += 1
            if index == len(timestamps):
                return
            previous_time, previous_frame, previous_image = elapsed, frame, None

        # Allow the last displayed frame to cover its nominal display interval.
        if previous_frame is not None:
            rate = float(stream.average_rate) if stream.average_rate else 0
            interval = 1 / rate if rate > 0 else 0
            while index < len(timestamps) and timestamps[index] <= previous_time + interval:
                if previous_image is None:
                    previous_image = letterbox(previous_frame, size)
                yield previous_image
                index += 1
        if index != len(timestamps):
            raise ValueError(f"{path}: video ended before sample at {timestamps[index]:.3f}s")


def windows_at(path: Path, endpoints: list[float]) -> Iterator[tuple[float, list[np.ndarray]]]:
    if not endpoints:
        return
    if endpoints[0] < 0:
        raise ValueError(f"{path}: a requested cutoff precedes the start of the recording")
    # Pad unavailable history with the frame at time zero, which precedes every cutoff.
    grids = [
        [max(0.0, round(end - offset / FPS, 9)) for offset in reversed(range(WINDOW_FRAMES))]
        for end in endpoints
    ]
    timestamps = sorted({time for grid in grids for time in grid})
    # Reuse sampled frames across overlapping windows and release them as their last use passes.
    frame_cache = deque()
    with closing(sample_frames(path, timestamps)) as samples:
        frames = iter(zip(timestamps, samples, strict=True))
        for end, grid in zip(endpoints, grids, strict=True):
            while frame_cache and frame_cache[0][0] < grid[0]:
                frame_cache.popleft()
            while not frame_cache or frame_cache[-1][0] < grid[-1]:
                frame_cache.append(next(frames))
            available = dict(frame_cache)
            yield end, [available[time] for time in grid]


def recording_windows(recording: Recording) -> Iterator[tuple[int, float, list[np.ndarray]]]:
    duration = video_duration(recording.video_path)
    if recording.event is not None and recording.event > duration:
        raise ValueError(f"{recording.video_id}: annotated event is after the video ends")
    cutoffs = cutoff_times(recording, duration)
    by_endpoint = dict(windows_at(recording.video_path, sorted(set(cutoffs.values()))))
    for horizon, end in cutoffs.items():
        yield horizon, end, by_endpoint[end]
