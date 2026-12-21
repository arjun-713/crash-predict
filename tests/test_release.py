import io
import json
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from dashcam_anticipation.alerts import annotate, episodes, select_sources, summarize
from dashcam_anticipation.dashboard import request_handler
from dashcam_anticipation.studio import MAX_BYTES, copy_upload


def points(scores):
    return [{"timestamp_s": 1.5 + i / 4, "score": s} for i, s in enumerate(scores)]


def test_confirmation_time_rearm_and_premature_warning():
    series = points([0.6, 0.1, 0.5, 0.5, 0.5, 0.1, 0.1, 0.7, 0.1, 0.1, 0.1, 0.8, 0.8, 0.8])
    assert episodes(series, 0.5) == [2.5, 4.75]
    assert episodes(series[:4], 0.5) == []
    caught = annotate(series, 0.5, 6.75)
    assert caught["premature"] == 1
    assert caught["lead_s"] == 2
    assert annotate(series, 0.5, 8.5)["outcome"] == "miss"
    assert annotate(series, 0.5, 2.5)["outcome"] == "miss"
    extras = {"duration": 9, "scored_until": 9, "processing_s": 1}
    rows = [dict(extras, event=6.75, **caught), dict(extras, event=None, **annotate(series, 0.5))]
    report = summarize(rows)
    assert report["recall"] == 1
    assert report["flagged_normal"] == 1
    assert report["false_episodes"] == 2
    assert report["curated_episodes_per_hour"] == 800
    rows[0].update(annotate([], 0.5, 6.75))
    assert summarize(rows)["mean_lead_s"] is None


def test_balanced_alert_sample_excludes_reserved_sources():
    recs = [SimpleNamespace(video_id=str(i), target=i % 2) for i in range(18)]
    folds = {str(i): i // 6 for i in range(18)}
    sample = select_sources(recs, folds, 2, 2, 42)
    assert sample == select_sources(recs, folds, 2, 2, 42)
    assert len(sample) == 8
    assert all(folds[r.video_id] != 2 for r in sample)
    assert sum(r.target for r in sample) == 4


def test_replay_api_is_local_and_membership_limited(tmp_path):
    folder = tmp_path / "alerts"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({"rows": [{"id": "001"}]}))
    for name in ("001", "002"):
        (folder / f"{name}.json").write_text('{"points":[]}')
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), request_handler(tmp_path / "training.jsonl", tmp_path)
    ) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for path, code in [
                ("/replay", 200),
                ("/replay.js", 200),
                ("/api/sample/001", 200),
                ("/api/sample/002", 404),
            ]:
                with closing(HTTPConnection(*server.server_address, timeout=2)) as conn:
                    conn.request("GET", path)
                    assert conn.getresponse().status == code
            for origin, code in [
                ("https://example.com", 403),
                (f"http://127.0.0.1:{server.server_port}", 400),
            ]:
                with closing(HTTPConnection(*server.server_address, timeout=2)) as conn:
                    conn.request(
                        "POST",
                        "/api/analyze",
                        b"not a video!",
                        {"Content-Type": "application/octet-stream", "Origin": origin},
                    )
                    assert conn.getresponse().status == code
        finally:
            server.shutdown()
            worker.join()


def test_upload_rejects_truncated_and_oversized_files():
    blob = b"1234ftyp1234abc"
    for size in (len(blob) + 1, MAX_BYTES + 1):
        with pytest.raises(ValueError):
            copy_upload(io.BytesIO(blob), io.BytesIO(), size)
    dst = io.BytesIO()
    copy_upload(io.BytesIO(blob), dst, len(blob))
    assert dst.getvalue() == blob


def test_anticipation_loss_gradient_and_causality():
    torch = pytest.importorskip("torch")
    from dashcam_anticipation.video_benchmark import CausalGRU, sequence_loss

    logits = torch.zeros(3, 4, requires_grad=True)
    labels = torch.tensor([0.0, 1.0, 1.0])
    horizons = torch.tensor([500, 500, 1500])
    sequence_loss(logits, labels, horizons, True).backward()
    assert torch.all(logits.grad[0] == logits.grad[0, 0])
    assert torch.all(logits.grad[1].abs() > logits.grad[2].abs())
    assert torch.all(logits.grad[1].abs().diff() > 0)
    model = CausalGRU().eval()
    x = torch.randn(2, 8, 512)
    expected = model(x)
    x[:, 4:] = 100
    torch.testing.assert_close(model(x)[:, :4], expected[:, :4])


def test_teacher_never_sees_outer_labels_and_alignment_fails_closed():
    pytest.importorskip("torch")
    from dashcam_anticipation.video_benchmark import aligned, teacher_scores

    folds = np.repeat(np.arange(4), 8)
    x = np.random.default_rng(8).normal(size=(32, 10))
    y = np.tile([0, 1], 16)
    train = folds != 3
    a = teacher_scores(x, y, folds, train)
    y[~train] = 1
    b = teacher_scores(x, y, folds, train)
    np.testing.assert_array_equal(a, b)
    y[folds == 0] = 0
    c = teacher_scores(x, y, folds, train)
    np.testing.assert_array_equal(a[:8], c[:8])
    cache = {
        "ids": np.array(["a", "b"]),
        "horizons": np.array([500, 500]),
        "targets": np.array([0, 1]),
        "endpoints": np.arange(2),
    }
    with pytest.raises(ValueError, match="endpoints"):
        aligned(cache, {**cache, "endpoints": np.array([0, 5])})


def test_negative_calibration_excludes_outer_sources_and_repeated_horizons():
    from dashcam_anticipation.alerts import negative_cutoff

    groups = np.repeat(np.arange(4), 6)
    horizons = np.tile([500, 1000, 1500], 8)
    labels = np.tile([0, 0, 0, 1, 1, 1], 4)
    x = np.arange(len(groups))
    predicted = []

    def fit(indices, targets):
        assert 3 not in groups[indices]
        np.testing.assert_array_equal(labels[indices], targets)

        def predict(query):
            assert set(groups[indices]).isdisjoint(groups[query])
            predicted.extend(query)
            return np.column_stack([1 - query / 24, query / 24])

        return SimpleNamespace(predict_proba=predict)

    value = negative_cutoff(x, labels, horizons, groups, groups != 3, fit)
    assert predicted == [2, 8, 14]
    assert value == pytest.approx(14 / 24)


def test_batched_replay_preserves_context_across_boundaries(monkeypatch):
    pytest.importorskip("torch")
    from dashcam_anticipation import fusion

    def decoder(path, times, size):
        assert times == sorted(set(times))
        for t in times:
            yield np.full((*size, 3), t)

    monkeypatch.setattr(fusion, "sample_frames", decoder)
    end = np.arange(8, 21) / 4
    for offsets in (np.linspace(1.875, 0, 8), np.arange(3, -1, -1) / 2):
        grid = end[:, None] - offsets
        batches = list(fusion.frame_batches("example.mp4", grid, (2, 3)))
        assert [len(a) for a in batches] == [4, 4, 4, 1]
        np.testing.assert_allclose(np.concatenate(batches)[:, :, 0, 0, 0], grid, atol=1e-9)


def test_fusion_cutoffs_use_only_early_positives_and_normal_midpoints():
    pytest.importorskip("torch")
    from dashcam_anticipation.fusion import cutoffs

    labels = np.repeat([0, 0, 1, 1], 3)
    horizons = np.tile([500, 1000, 1500], 4)
    scores = np.array([1, 1, 0.6, 1, 1, 0.7, 0, 0, 0.5, 0, 0, 0.8])
    assert cutoffs(labels, horizons, scores) == {"threshold": 0.5, "strict_threshold": 0.7}


def test_fusion_replay_rejects_wrong_validation_fold_or_manifest(tmp_path):
    import joblib

    from dashcam_anticipation.alerts import replay_bundle

    folds = {"a": 0, "b": 1, "c": 4}
    bundle = {
        "mode": "vjepa2_scene",
        "validation_fold": 0,
        "reserved_fold": 4,
        "source_folds": folds,
    }
    path = tmp_path / "replay-fold0-vjepa2_scene.joblib"
    joblib.dump(bundle, path)
    assert replay_bundle(tmp_path, "vjepa2_scene", 0, folds, 4) == bundle
    with pytest.raises(ValueError, match="folds differ"):
        replay_bundle(tmp_path, "vjepa2_scene", 0, {**folds, "a": 1}, 4)
    joblib.dump({**bundle, "validation_fold": 1}, path)
    with pytest.raises(ValueError, match="folds differ"):
        replay_bundle(tmp_path, "vjepa2_scene", 0, folds, 4)


@pytest.mark.parametrize("event", [3.0, 3.01])
def test_fusion_sampling_stops_before_event(monkeypatch, event):
    pytest.importorskip("torch")
    from dashcam_anticipation import fusion

    sampled = []

    def batches(path, grid, size):
        sampled.append(grid)
        return iter(())

    monkeypatch.setattr(fusion, "video_duration", lambda _: 10.0)
    monkeypatch.setattr(fusion, "frame_batches", batches)
    bundle = {
        "encoder_sha256": fusion.dino.WEIGHTS_SHA256,
        "video_sha256": fusion.BACKBONES["vjepa2"][3],
    }
    fusion.replay_fusion(
        SimpleNamespace(video="example.mp4", device="cpu"),
        bundle,
        encoder=object(),
        video_encoder=object(),
        end=event,
    )
    assert len(sampled) == 2
    for stream in sampled:
        assert stream.min() >= 0
        assert event - 0.25 <= stream.max() < event
        np.testing.assert_array_equal(stream[:, -1], np.arange(2, event, 0.25))
