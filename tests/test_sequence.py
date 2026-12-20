import numpy as np
import pytest


def test_source_disjoint_stopping_and_patience():
    pytest.importorskip("torch")
    from dashcam_anticipation.sequence import best_epoch, inner_split

    ids = np.repeat(np.arange(30), 3)
    train = ids < 20
    fit, tune = inner_split(ids, ids % 2, train, 42)
    assert not set(ids[fit]) & set(ids[tune])
    np.testing.assert_array_equal(fit | tune, train)
    assert len(np.unique(ids[tune])) == 4
    assert set(ids[tune] % 2) == {0, 1}
    assert best_epoch([0.7, 0.5, 0.51, 0.49, 0.53], 2) == (4, False)
    assert best_epoch([0.7, 0.5, 0.51, 0.5001, 0.3], 2) == (2, True)
    with pytest.raises(ValueError, match="Non-finite"):
        best_epoch([np.nan], 2)


@pytest.mark.parametrize("mode", ["agent_mean", "agent_attention"])
def test_vehicle_pooling_masks_padding_and_empty_frames(mode):
    torch = pytest.importorskip("torch")
    from dashcam_anticipation.attention import VehicleHead
    from dashcam_anticipation.tracking import STEPS

    torch.manual_seed(42)
    model = VehicleHead(mode, 5).eval()
    x = torch.randn(2, STEPS, 4, 5)
    x[..., 0] = 0
    x[0, 1, :2, 0] = 1
    x[0, 3, 1, 0] = 1
    logits, spatial, temporal = model.explain(x)
    valid = x[..., 0].bool()
    assert (spatial[~valid] == 0).all()
    assert (temporal[~valid.any(-1)] == 0).all()
    torch.testing.assert_close(spatial.sum(-1), valid.any(-1).float())
    torch.testing.assert_close(temporal.sum(-1), torch.tensor([1.0, 0.0]))
    if mode == "agent_mean":
        assert spatial[0, 1, 0] == temporal[0, 1] == 0.5
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(model(x.flip(2)), logits)
    torch.testing.assert_close(model(x.masked_fill(~valid[..., None], 0)), logits)
    logits.sum().backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()
    if mode == "agent_attention":
        for layer in (model.vehicle_score, model.time_score):
            assert layer.weight.grad.abs().sum() > 0
