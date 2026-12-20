"""Unit tests for step 0 of the reconstruction (#5): the global frame grid. No model needed.

Small example: 3 windows of 2 s every 1 s, 4 frames of 0.5 s per window, so the windows start at
global frames 0, 2 and 4 and there are 9 global frames.
"""

import numpy as np

from src.diarization.reconstruction.frame_grid import (
    coverage,
    num_global_frames,
    overlap_add,
    window_offsets,
)

OFFSETS = np.array([0, 2, 4])  # global frame where each window of the small example starts


def test_offsets_count_from_the_first_window():
    """Each window start (s) becomes its global start frame, counted from the first window."""
    assert window_offsets(np.array([0.0, 1.0, 2.0]), frame_step=0.5).tolist() == [0, 2, 4]
    # the first window does not have to start at 0 s
    assert window_offsets(np.array([5.0, 6.0, 7.0]), frame_step=0.5).tolist() == [0, 2, 4]
    # 1 s = 3.33 frames: each start is rounded on its own, so windows are not always 3 apart
    assert window_offsets(np.array([0.0, 1.0, 2.0]), frame_step=0.3).tolist() == [0, 3, 7]


def test_one_empty_frame_after_the_last_window():
    """The grid goes up to the end of the last window, plus one empty frame where it ends."""
    # 2 + 2 * 1 = 4 s -> frames 0..8; frame 8 starts where the last window ends
    assert num_global_frames(2.0, 1.0, 3, frame_step=0.5) == 9


def test_overlap_add_sums_what_the_windows_say_about_each_frame():
    """Each window is placed at its offset and the values of overlapping windows are added."""
    # active speakers in each frame of each window, (C, F, 1)
    counts = np.array([[1, 1, 1, 1], [1, 1, 2, 1], [1, 1, 1, 1]])[..., None]
    total = overlap_add(counts, OFFSETS, num_frames=9)
    assert total[:, 0].tolist() == [1, 1, 2, 2, 3, 2, 1, 1, 0]


def test_coverage_counts_the_windows_of_each_frame():
    """Number of windows that cover each global frame (0 for the empty last frame)."""
    assert coverage(OFFSETS, 4, num_frames=9).tolist() == [1, 1, 2, 2, 2, 2, 1, 1, 0]
