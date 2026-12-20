import numpy as np
import pytest

from dashcam_anticipation.data import HORIZONS_MS
from dashcam_anticipation.evaluation import classification_metrics, early_threshold


def test_early_cutoff_includes_ties_and_reuses_threshold():
    y = np.tile([0, 0, 1, 1, 1, 1, 1], 3)
    h = np.repeat(HORIZONS_MS, 7)
    scores = np.array([0.2, 0.6, 0.9, 0.9, 0.9, 0.9, 0.9] * 2 + [0.2, 0.6, 0.1, 0.6, 0.6, 0.7, 0.8])
    threshold = early_threshold(y, h, scores)
    assert threshold == 0.6
    metrics = classification_metrics(y, h, scores, threshold)
    assert metrics["1500"] == pytest.approx(
        {
            "tp": 4,
            "fp": 1,
            "fn": 1,
            "tn": 1,
            "precision": 0.8,
            "recall": 0.8,
            "f1": 0.8,
            "fpr": 0.5,
            "accuracy": 5 / 7,
        }
    )
    assert metrics["500"]["recall"] == 1
    assert classification_metrics(y, h, scores, 1.0)["1000"]["precision"] == 0
    with pytest.raises(ValueError):
        early_threshold(y, h, scores, recall=0)


def test_dino_temporal_features_cannot_see_later_frames():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from dashcam_anticipation.dino import describe

    indices = np.array([[2, 3, 4, 5], [1, 2, 3, 4], [0, 1, 2, 3]])
    tokens = torch.randn(6, 449, 8)
    before = describe(tokens, indices)
    tokens[4:] *= -1
    after = describe(tokens, indices)
    for key in before:
        np.testing.assert_array_equal(before[key][-1], after[key][-1])
        assert not np.array_equal(before[key][0], after[key][0])


def test_inner_calibration_excludes_outer_sources():
    from dashcam_anticipation.probes import calibrate_inner

    class Spy:
        def fit(self, x, y):
            self.seen = set(x[:, 0])
            assert self.seen <= {0, 1, 2}
            return self

        def predict_proba(self, x):
            assert set(x[:, 0]).isdisjoint(self.seen | {3})
            return np.column_stack([1 - x[:, 1], x[:, 1]])

    folds = np.repeat(np.arange(4), 6)
    features = np.column_stack([folds, np.repeat([0.7, 0.8, 0.9, 0.1], 6)])
    y = np.tile([0, 1], 12)
    h = np.tile(np.repeat(HORIZONS_MS, 2), 4)
    assert (
        calibrate_inner(
            features, y, h, folds, folds != 3, lambda mask: Spy().fit(features[mask], y[mask])
        )
        == 0.7
    )


def test_dino_benchmark_and_refit(tmp_path):
    import json
    from argparse import Namespace

    import joblib

    from dashcam_anticipation.evaluation import compare
    from dashcam_anticipation.probes import benchmark_dino, feature_matrix
    from dashcam_anticipation.telemetry import RunEvents

    ids = np.repeat([str(i) for i in range(8)], 3)
    targets = np.repeat(np.arange(8) % 2, 3)
    splits = tmp_path / "folds.json"
    splits.write_text(json.dumps({"n_folds": 5, "folds": {str(i): i // 2 for i in range(10)}}))
    path = tmp_path / "dino.npz"
    rng = np.random.default_rng(42)
    np.savez(
        path,
        ids=ids,
        targets=targets,
        horizons=np.tile(HORIZONS_MS, 8),
        endpoints=np.ones(24),
        weights="fixture",
        patch=rng.random((24, 4, 384)),
        center=rng.random((24, 4, 384)),
        changes=rng.random((24, 3, 16, 28)),
    )
    args = Namespace(
        features=path,
        splits=splits,
        holdout=4,
        mode="dino_ensemble",
        fold=None,
        refit="dino_ensemble",
        output=tmp_path / "dev",
        events=RunEvents(None, "test"),
    )
    benchmark_dino(args)
    model = joblib.load(args.output / "development-dino_ensemble.joblib")
    with np.load(path) as cache:
        x = feature_matrix(cache)
    assert x.shape == (24, 932)
    assert model["model"].predict_proba(x).shape == (24, 2)
    summary = tmp_path / "comparison.json"
    compare(
        Namespace(
            predictions=[args.output / "predictions.csv"],
            output=summary,
            operating_points=True,
            events=args.events,
        )
    )
    report = json.loads(summary.read_text())
    assert report["held_out_sources"] == 8
    dev = report["methods"][0]["development_only"]
    assert dev["threshold_at_80_recall_1500ms"] == model["threshold"]
    assert set(dev["matched_recall"]) == {"500", "1000", "1500"}
    args.holdout = 3
    with pytest.raises(ValueError, match="development-only"):
        benchmark_dino(args)


def test_negative_mining_ranks_only_training_sources():
    from dashcam_anticipation.probes import NegativePool

    class Ranker:
        def predict_proba(self, x):
            assert x[:, 0].tolist() == [0.1, 0.8, 0.3, 0.9]
            return np.column_stack([1 - x[:, 0], x[:, 0]])

    pool = NegativePool(
        np.array(["training", "validation"]),
        np.array([[[0.1], [0.8], [0.3], [0.9]], [[1.0]] * 4]),
        np.array([[6, 12, 28, 34], [7, 14, 26, 33]]),
    )
    x, ids, ends = pool.select(["training"], Ranker())
    assert ids.tolist() == ["training"]
    assert ends.tolist() == [[34, 12]]
    assert x[:, 0].tolist() == [0.9, 0.8]
    assert pool.select(["training"])[2].tolist() == [[6, 34]]
