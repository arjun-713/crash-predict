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
