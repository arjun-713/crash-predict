import numpy as np

from dashcam_anticipation.tracking import associate


def box(x, width=0.1):
    return [x - width / 2, 0.4, x + width / 2, 0.5, 0.85, 3]


def test_assignments_survive_reordering_and_one_missed_frame():
    frames = [
        np.array([box(0.3), box(0.7)]),
        np.array([box(0.68), box(0.32)]),
        np.array([box(0.66)]),
        np.array([box(0.36), box(0.64)]),
    ]
    tracks = associate(frames)
    np.testing.assert_array_equal(tracks[:, :2, 6], [[1, 2], [2, 1], [2, 0], [1, 2]])
    np.testing.assert_array_equal(tracks[:2], associate(frames[:2]))


def test_far_detection_and_long_absence_start_new_ids():
    tracks = associate([np.array([box(0.1)]), np.array([box(0.8)]), [], [], np.array([box(0.8)])])
    np.testing.assert_array_equal(tracks[:, 0, 6], [1, 2, 0, 0, 3])


def test_geometry_is_causal_and_distinguishes_closing_from_receding():
    from dashcam_anticipation.geometry import BOX, MOTION, agent_features

    def compute(widths):
        tracks = associate([np.array([box(0.3 + i * 0.02, w)]) for i, w in enumerate(widths)])
        return agent_features(tracks[None])[0, :, 0]

    growing = compute([0.1, 0.12, 0.14, 0.16])
    shrinking = compute([0.1, 0.12, 0.14, 0.11])
    np.testing.assert_array_equal(growing[:3], shrinking[:3])
    assert growing[-1, len(BOX) + MOTION.index("toward_center")] > 0
    assert growing[-1, len(BOX) + MOTION.index("closing")] > 0
    assert not growing[:2, len(BOX) :].any()
    assert compute([0.16, 0.14, 0.12, 0.1])[-1, len(BOX) + MOTION.index("time_valid")] == 0


def test_empty_windows_and_misaligned_cache(tmp_path):
    import pytest

    from dashcam_anticipation.geometry import agent_features, read_tracks, road_features

    tracks = associate([[] for _ in range(7)])[None]
    x = road_features("geometry_only", None, agent_features(tracks))
    assert not x.any()
    path = tmp_path / "bad.npz"
    np.savez(path, ids=["wrong"])
    with pytest.raises(ValueError, match="ids"):
        read_tracks(path, {"ids": ["correct"]})
