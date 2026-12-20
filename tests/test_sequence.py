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
