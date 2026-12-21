from pathlib import Path

import numpy as np
import pytest

from dashcam_anticipation import alert_sampling as study
from dashcam_anticipation.data import Recording


def event(alert=18, event=20):
    return Recording("event", Path("event.mp4"), 1, event, alert)


def normal():
    return Recording("normal", Path("normal.mp4"), 0, None, None)


def test_draws_stay_in_their_annotated_regions():
    for seed in range(100):
        draw = {w.role: w for w in study.training_windows(event(), 40, seed)}
        assert 18 <= draw["alert"].end <= 19.75
        assert 18.5 <= draw["jitter"].end <= 19.5
        assert 1.875 <= draw["early"].end <= 15
        assert draw["early"].target == 0
        assert draw["jitter"].target == draw["alert"].target == 1
        (background,) = study.training_windows(normal(), 40, seed)
        assert background.target == 0 and 1.875 <= background.end <= 39.9
    with pytest.raises(ValueError):
        study.training_windows(event(), 19)


def test_short_alerts_do_not_create_impact_or_ambiguous_negative_windows():
    r = event(3.02, 3.03)
    windows = study.training_windows(r, 10)
    assert [w.role for w in windows] == ["jitter", "alert"]
    assert r.alert <= windows[-1].end < r.event
    assert "alert" not in {w.role for w in study.training_windows(event(20), 40)}


def test_disjoint_frame_grids_are_causal_and_preserve_order(monkeypatch):
    chunks = []

    def fake(path, times, size):
        chunks.append(times)
        return iter(times)

    monkeypatch.setattr(study, "sample_frames", fake)
    windows = [study.Window("alert", 19), study.Window("early", 1), study.Window("jitter", 18.5)]
    clips = study.decode_windows(event(), windows, 16, 224, 2)
    assert len(chunks) == 2
    np.testing.assert_allclose(clips[:, -1], [19, 1, 18.5])
    assert (np.diff(clips, axis=1) >= 0).all()
    assert clips[1, 0] == 0
    assert max(chunks[-1]) == 19


@pytest.mark.parametrize("name", study.POLICIES)
def test_balanced_weights_and_exclusion_of_every_row_from_held_sources(name):
    roles = np.tile(["positive"] * 3 + ["midpoint"] * 3 + ["early", "alert", "normal", "jitter"], 5)
    folds = np.repeat(np.arange(5), 10)
    train, weights = study.fitting_rows(roles, folds, [1, 2], study.POLICIES[name])
    assert set(folds[train]) == {1, 2}
    assert set(roles[train]) == set(study.POLICIES[name])
    positive = np.isin(roles[train], ["positive", "jitter", "alert"])
    assert weights[positive].sum() == pytest.approx(6)
    assert weights[~positive].sum() == pytest.approx(6)
    if "early" in study.POLICIES[name]:
        assert weights[roles[train] == "early"].sum() == pytest.approx(4)
    with pytest.raises(ValueError):
        study.fitting_rows(roles, folds, [1, 4], study.POLICIES[name])


def test_dynamic_sampler_resamples_per_epoch_and_uses_same_source_for_both_labels():
    pytest.importorskip("torchvision")
    from dashcam_anticipation.mvit_study import epoch_draws

    def sample(seed):
        return list(epoch_draws([event(), normal()], {"event": 40, "normal": 40}, 6000, seed))

    first = sample(43)
    assert first == sample(43)
    assert first != sample(44)
    assert len({w.end for r, w in first}) == 6000
    assert {w.target for r, w in first if r.target} == {0, 1}
    for role, fraction in [("alert", 0.5), ("early", 1 / 3), ("normal", 1 / 6)]:
        assert sum(w.role == role for _, w in first) / len(first) == pytest.approx(
            fraction, abs=0.025
        )


def test_interrupted_fit_resumes_at_the_next_batch(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from dashcam_anticipation import mvit_study as mvit
    from dashcam_anticipation.telemetry import RunEvents

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(3, 8)
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(8, 2))

        def forward(self, x):
            return self.head(self.body(x.mean((2, 3, 4))))

    records = [event(), normal(), replace(event(), video_id="v1"), replace(normal(), video_id="v2")]
    folds = {"event": 1, "normal": 2, "v1": 0, "v2": 0}
    monkeypatch.setattr(study, "development", lambda *_: (records, folds))
    monkeypatch.setattr(mvit, "mvit_v2_s", lambda **_: Tiny())
    monkeypatch.setattr(mvit, "video_duration", lambda _: 40)
    monkeypatch.setattr(mvit, "CHECKPOINT_BATCHES", 1)

    def decode(rec, windows, *_):
        return np.stack([np.full((2, 2, 2, 3), int(w.end), dtype=np.uint8) for w in windows])

    monkeypatch.setattr(mvit, "decode_windows", decode)
    args = SimpleNamespace(
        data=tmp_path, fold=0, pilot=False, samples=6, epochs=1, batch=2, device="cpu", resume=False
    )
    logger = RunEvents(None, "test")
    mvit.run(args, tmp_path, tmp_path / "continuous", logger)
    calls = 0

    def fail(*values):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted")
        return decode(*values)

    monkeypatch.setattr(mvit, "decode_windows", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        mvit.run(args, tmp_path, tmp_path / "split", logger)
    monkeypatch.setattr(mvit, "decode_windows", decode)
    args.resume = True
    mvit.run(args, tmp_path, tmp_path / "split", logger)
    assert (tmp_path / "continuous/epoch-1.json").read_bytes() == (
        tmp_path / "split/epoch-1.json"
    ).read_bytes()
    args.samples += 1
    with pytest.raises(ValueError, match="Incompatible"):
        mvit.run(args, tmp_path, tmp_path / "split", logger)
