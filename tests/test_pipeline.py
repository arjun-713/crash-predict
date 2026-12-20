import csv
import json
import os
import subprocess
import sys

import av
import numpy as np
import pytest

from dashcam_anticipation.data import HORIZONS_MS, cutoff_times, make_folds, read_recordings
from dashcam_anticipation.evaluation import horizon_metrics
from dashcam_anticipation.telemetry import read_events
from dashcam_anticipation.video import sample_frames, windows_at


def write_video(path, target):
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=16)
        stream.codec_context.width = stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(96):
            intensity = 240 if index >= 64 else 50 + 70 * target
            image = np.full((32, 32, 3), intensity, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "nexar"
    (root / "train").mkdir(parents=True)
    with (root / "train.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("id", "target", "time_of_event", "time_of_alert"))
        for index in range(6):
            video_id = f"{index:05}"
            target = index % 2
            writer.writerow((video_id, target, 4 if target else "", 3 if target else ""))
            write_video(root / "train" / f"{video_id}.mp4", target)
    return root


def test_causal_cutoff_uses_only_past_frames(dataset):
    _, recording, *_ = read_recordings(dataset)
    assert recording.video_id == "00001"
    assert list(cutoff_times(recording, 6).values()) == [3.5, 3.0, 2.5]
    assert all(
        frame.mean() < 200
        for _, frames in windows_at(recording.video_path, [2.5, 3.0, 3.5])
        for frame in frames
    )
    before, at_event = sample_frames(recording.video_path, [3.99, 4.0])
    assert before.mean() < 200 < at_event.mean()
    np.testing.assert_array_equal(
        [before, at_event], list(sample_frames(recording.video_path, [3.99, 4.0], seek=False))
    )

    first = next(sample_frames(recording.video_path, [0.0]))
    _, short = next(windows_at(recording.video_path, [0.25]))
    assert len(short) == 16
    assert all(frame is first or np.array_equal(frame, first) for frame in short[:14])


def test_ap_is_computed_per_horizon():
    metrics = horizon_metrics(
        np.tile([0, 1], 3), np.repeat(HORIZONS_MS, 2), np.array([0.1, 0.9, 0.9, 0.1, 0.2, 0.8])
    )
    assert metrics["ap_500ms"] == 1
    assert metrics["ap_1000ms"] == 0.5
    assert metrics["ap_1500ms"] == 1
    assert metrics["mean_ap"] == pytest.approx(5 / 6)


def test_cli_workflow(dataset, tmp_path):
    assignments = make_folds(read_recordings(dataset), n_splits=2, seed=42)
    splits = tmp_path / "folds.json"
    features = tmp_path / "features.npz"
    output = tmp_path / "baseline"
    replay = tmp_path / "replay.json"

    def run(*args):
        subprocess.run(
            [sys.executable, "-m", "dashcam_anticipation.cli", *map(str, args)], check=True
        )

    run("prepare", "--data", dataset, "--output", splits, "--folds", 2)
    run("extract", "--data", dataset, "--output", features)
    run("benchmark", "--features", features, "--splits", splits, "--output", output)
    run(
        "replay",
        "--video",
        dataset / "train" / "00001.mp4",
        "--model",
        output / f"fold{assignments['00001']}-rgb_flow.joblib",
        "--output",
        replay,
    )

    assert json.loads(splits.read_text())["folds"] == assignments
    with (output / "predictions.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 6 * 3 * 3
    assert all(assignments[row["id"]] == int(row["fold"]) for row in predictions)
    assert (
        json.loads(output.joinpath("metrics.json").read_text())["mean_across_folds"]["rgb"][
            "mean_ap"
        ]
        == 1
    )
    points = json.loads(replay.read_text())["points"]
    assert points[0]["timestamp_s"] == 15 / 8
    assert all(0 <= point["score"] <= 1 for point in points)


def test_neural_benchmark_matches_cpu_cohort(dataset, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    splits = tmp_path / "folds.json"
    cpu = tmp_path / "cpu"
    neural = tmp_path / "neural"
    summary = tmp_path / "comparison.json"
    event_log = tmp_path / "training.jsonl"
    device = os.environ.get("DASHCAM_TEST_DEVICE", "cpu")

    def run(*args):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dashcam_anticipation.cli",
                *map(str, args),
                "--events",
                str(event_log),
            ],
            check=True,
        )

    def benchmark(command, features, destination):
        run(
            command,
            "--features",
            features,
            "--splits",
            splits,
            "--output",
            destination,
            "--fold",
            0,
            "--holdout",
            2,
            *(("--device", device, "--epochs", 1) if command == "benchmark-neural" else ()),
        )

    run("prepare", "--data", dataset, "--output", splits, "--folds", 3)
    cpu_features, embeddings = tmp_path / "cpu.npz", tmp_path / "neural.npz"
    run("extract", "--data", dataset, "--output", cpu_features)
    run(
        "encode", "--data", dataset, "--output", embeddings, "--device", device, "--weights", "none"
    )
    benchmark("benchmark", cpu_features, cpu)
    benchmark("benchmark-neural", embeddings, neural)
    run(
        "compare",
        "--output",
        summary,
        "--predictions",
        cpu / "predictions.csv",
        neural / "predictions.csv",
    )
    report = json.loads(summary.read_text())
    assert report["held_out_sources"] == 2
    assert {row["mode"] for row in report["methods"]} == {
        "rgb",
        "flow",
        "rgb_flow",
        "resnet_last",
        "resnet_mean",
        "resnet_gru",
    }
    for directory in (cpu, neural):
        info = json.loads((directory / "metrics.json").read_text())
        assert set(info["folds"]) == {"0"}
        assert info["reserved_fold"] == 2

    events = read_events(event_log)
    assert len({event["run_id"] for event in events}) == 6
    assert sum(event["kind"] == "complete" for event in events) == 6
    assert sum(event["kind"] == "epoch" and np.isfinite(event["loss"]) for event in events) == 3
    assert sum(event["kind"] == "metrics" for event in events) == 6
    assert len(events[-2]["results"]) == 6
    for event in events:
        if event["kind"] == "epoch":
            assert np.isfinite(event["validation_loss"])
            assert 0 <= event["validation_ap"]["mean_ap"] <= 1
        if event["kind"] == "batch":
            assignments = json.loads(splits.read_text())["folds"]
            assert assignments[event["source"]] == 1
            assert np.isfinite(event["loss"])
