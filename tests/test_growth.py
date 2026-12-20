import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dashcam_anticipation.growth import GrowingHead, plateau


def test_growth_preserves_score_and_optimizer_then_learns():
    torch.manual_seed(12)
    model = GrowingHead(932, 16).eval()
    optimizer = torch.optim.AdamW(model.parameters())
    x = torch.randn(8, 932)
    model(x).sum().backward()
    optimizer.step()
    old = model(x).detach()
    first = model.blocks[0][0].weight
    state = optimizer.state[first]
    for width in (32, 64, 128):
        model.grow(optimizer)
        torch.testing.assert_close(model(x), old)
        assert model.width == width
    with pytest.raises(ValueError, match="maximum"):
        model.grow(optimizer)
    assert optimizer.state[first] is state
    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()
    for block in model.blocks[1:]:
        assert block[-1].weight.abs().sum() > 0
    snap = model.snapshot(x[0])
    rows = np.asarray(snap["units"])
    logit = np.maximum(rows[:, :4].sum(1), 0) @ rows[:, 4] + snap["bias"]
    assert logit == pytest.approx(model(x)[0].item(), abs=1e-5)


def test_plateau_resets_after_growth():
    assert plateau([0.6, 0.59, 0.58999, 0.6], 0, 2)
    assert not plateau([0.6, 0.59, 0.58999, 0.6], 2, 2)
    assert not plateau([0.5, 0.6, 0.49], 0, 2)
    with pytest.raises(ValueError, match="Non-finite"):
        plateau([0.6, np.nan], 0, 1)


def test_pruning_rule_and_size_matched_random_control():
    from dashcam_anticipation.pruning import retained_units

    weights = np.ones(40)
    keep = retained_units(weights)
    np.testing.assert_array_equal(keep, np.arange(36))
    random = retained_units(weights, random_seed=42)
    assert len(keep) == len(random) and not np.array_equal(keep, random)
    np.testing.assert_array_equal(random, retained_units(weights, random_seed=42))
    assert len(retained_units(np.zeros(40))) == 16
    with pytest.raises(ValueError, match="finite"):
        retained_units([1, np.nan])


@pytest.mark.parametrize("random_seed", [None, 123])
def test_pruning_compacts_parameters_and_preserves_adam_history(random_seed):
    from dashcam_anticipation.pruning import prune

    torch.manual_seed(52)
    model = GrowingHead(932, 32).eval()
    optimizer = torch.optim.AdamW(model.parameters())
    model.grow(optimizer)
    x = torch.randn(12, 932)
    model(x).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    with torch.no_grad():
        model.blocks[1][-1].weight.zero_()
        units = torch.cat([b[0](x).relu() * b[-1].weight for b in model.blocks], dim=1)
        moments = torch.cat([optimizer.state[b[0].weight]["exp_avg"] for b in model.blocks])
    log = prune(model, optimizer, x, random_seed)
    ids = np.array(log["unit_ids"]) - 1
    assert model.width == log["after"] < log["before"] == 64
    if random_seed is None:
        assert len(model.blocks) == 1
    assert set(optimizer.state) == set(model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 934 * model.width + 1
    torch.testing.assert_close(model(x), model.bias + units[:, ids].sum(1))
    torch.testing.assert_close(
        torch.cat([optimizer.state[b[0].weight]["exp_avg"] for b in model.blocks]), moments[ids]
    )
    model(x).sum().backward()
    optimizer.step()
    assert all(optimizer.state[p]["step"].item() == 2 for p in model.parameters())
    restored = GrowingHead.from_checkpoint(
        {
            "block_widths": [b[0].out_features for b in model.blocks],
            "mean": torch.zeros(932),
            "state_dict": model.state_dict(),
        }
    )
    torch.testing.assert_close(restored(x), model(x))
