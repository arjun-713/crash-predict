import numpy as np
import pytest
from sklearn.svm import SVC

from dashcam_anticipation.tuning import (
    BASE,
    choose_cut,
    cross_fit,
    fit_head,
    nested_selection,
    paired_change,
    predict_head,
    validate,
)


@pytest.mark.parametrize("minimum", [0, 0.8, 1])
def test_threshold_search_handles_tied_scores(minimum):
    rng = np.random.default_rng(48)
    y = np.repeat([0, 1], 50)
    for _ in range(15):
        scores = np.round(rng.random(len(y)), 1)
        candidates = []
        for t in np.unique(scores):
            positive = scores >= t
            recall = positive[y == 1].mean()
            if recall >= minimum:
                candidates.append(((positive == y).mean(), recall, t))
        assert choose_cut(y, scores, minimum) == max(candidates)[2]


def test_group_exclusion_for_selection_and_thresholds():
    groups = np.repeat(np.arange(4), 12)
    y = np.tile(np.repeat([0, 1], 3), 8)
    h = np.tile([500, 1000, 1500], 16)

    def infer(train, test):
        assert not set(groups[train]) & set(groups[test])
        return np.full(test.sum(), sum(2**i for i in set(groups[train])) / 16)

    outer, inner = cross_fit(groups, infer)
    for i, g in enumerate(groups):
        assert outer[i] == (15 - 2**g) / 16
        for fold in range(4):
            if fold == g:
                assert np.isnan(inner[fold, i])
            else:
                assert inner[fold, i] == (15 - 2**g - 2**fold) / 16
    scores = {"a": (outer, inner), "b": (1 - outer, 1 - inner)}
    selected = nested_selection(y, h, groups, scores, 0.8)
    y[groups == 1] = 1 - y[groups == 1]
    changed = nested_selection(y, h, groups, scores, 0.8)
    assert selected["nested_choices"][1] == changed["nested_choices"][1]
    assert selected["nested"]["cuts"][1] == changed["nested"]["cuts"][1]


def test_validation_rejects_reserved_id_and_duplicate_horizon():
    folds = {"a": 0, "b": 1, "z": 4}
    meta = {
        "ids": np.repeat(["a", "b"], 3),
        "targets": np.repeat([0, 1], 3),
        "horizons": np.tile([500, 1000, 1500], 2),
        "endpoints": np.ones(6),
    }
    np.testing.assert_array_equal(validate(meta, folds), np.repeat([0, 1], 3))
    for change in [{"ids": np.repeat(["a", "z"], 3)}, {"horizons": np.array([500, 500, 1500] * 2)}]:
        with pytest.raises(ValueError):
            validate({**meta, **change}, folds)


def test_rbf_matches_direct_margin():
    from scipy.special import expit

    x = np.random.default_rng(0).normal(size=(60, 10))
    y = np.arange(60) % 2
    head = fit_head(x, y, np.full(len(x), 1500), BASE["rbf"])
    z = head["scaler"].transform(x)
    expected = expit(SVC().fit(z, y).decision_function(z))
    np.testing.assert_allclose(predict_head(head, x), expected, atol=1e-5)


def test_regional_pooling_is_local_and_initial_attention_is_uniform():
    torch = pytest.importorskip("torch")
    from dashcam_anticipation.context import regions
    from dashcam_anticipation.regional import RegionHead

    x = torch.zeros(1, 4, 16, 16, 2)
    x[:, 3, 10:14, 12:16, :] = 1
    x[:, :, :2] = 100
    z = regions(x.reshape(1, -1, 2))
    assert z.shape == (1, 4, 3, 4, 2)
    assert z[0, -1, -1, -1].sum() == z.sum() == 2
    tokens = z.flatten(1, 3)
    model = RegionHead(4, 2, True)
    torch.testing.assert_close(model.pool(tokens), tokens.mean(1))


def test_bootstrap_counts_sources_corrected_and_lost():
    y = np.array([1, 0, 0, 1])
    result = paired_change(y, np.array([0, 1, 0, 1]), np.array([1, 0, 1, 1]))
    assert result["corrected"] == 2 and result["regressed"] == 1
    assert result["delta"] == 0.25
    assert paired_change(y, y, y)["interval"] == [0, 0]


def test_replay_grids_match_training_history_for_every_candidate():
    pytest.importorskip("torch")
    from dashcam_anticipation.tuned_replay import inputs, sampling_grids
    from dashcam_anticipation.tuning import BLENDS, LONG, NEURAL

    for name in [*BASE, *LONG, *NEURAL, *BLENDS]:
        heads = BLENDS.get(name, (name,))
        keys = inputs(heads)
        ends, grids = sampling_grids(5, keys)
        assert ends[-1] == 4.75
        assert set(grids)
        extended = any(k in LONG or k in NEURAL for k in heads)
        assert ("context" in grids) == extended
        assert ends[0] == (3.75 if extended else 2.0)
        for stream, (grid, _) in grids.items():
            np.testing.assert_array_equal(grid[:, -1], ends)
            assert grid.min() >= 0
            span = {"context": 3.75, "scene": 1.5}.get(stream, 1.875)
            np.testing.assert_allclose(grid[:, -1] - grid[:, 0], span)
    with pytest.raises(ValueError, match="too short"):
        sampling_grids(3.75, {"long"})
