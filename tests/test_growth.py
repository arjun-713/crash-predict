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
