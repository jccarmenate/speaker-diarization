"""Unit tests for step 1 of the reconstruction (#5): K_f, speakers per global frame. No model.

Small example, the same grid as test_frame_grid: 3 windows of 4 frames that start at global frames
0, 2 and 4 (9 global frames). Speakers talking in each window frame: 1 1 1 1 | 1 1 2 1 | 1 1 1 1.
"""

import numpy as np

from src.core.testing import SAMPLE_DIR
from src.diarization.reconstruction.frame_grid import num_global_frames, window_offsets
from src.diarization.reconstruction.speaker_count import speaker_count

OFFSETS = np.array([0, 2, 4])  # global start frame of each window of the example


def example_b() -> np.ndarray:
    """b of the example: 3 windows, 4 frames, 3 local speakers -> (C, F, K) = (3, 4, 3)."""
    b = np.zeros((3, 4, 3), dtype=np.uint8)
    b[0, :, 0] = [1, 1, 1, 1]  # window 0: one voice in every frame
    b[1, :, 0] = [0, 0, 1, 1]  # window 1: two voices, both in its frame 2
    b[1, :, 1] = [1, 1, 1, 0]
    b[2, :, 0] = [1, 1, 1, 1]  # window 2: one voice in every frame
    return b


def test_count_is_the_rounded_mean_of_the_windows():
    """K_f is the rounded mean of what the windows covering the frame say; 0 with no window."""
    count = speaker_count(example_b(), OFFSETS, num_frames=9)
    # global frame 4: windows 1 and 2 say 2 and 1 -> 3 / 2 = 1.5 -> 2
    # global frame 8: no window covers it -> 0
    assert count.tolist() == [1, 1, 1, 1, 2, 1, 1, 1, 0]


def test_half_rounds_to_even():
    """A mean of exactly .5 goes to the even number, like pyannote: 0.5 -> 0 and 1.5 -> 2."""
    # two windows over the same 2 frames: they say 1 and 0 in frame 0, 2 and 1 in frame 1
    b = np.zeros((2, 2, 3), dtype=np.uint8)
    b[0, :, 0] = [1, 1]
    b[0, :, 1] = [0, 1]
    b[1, :, 0] = [0, 1]
    count = speaker_count(b, np.array([0, 0]), num_frames=2)
    # means 0.5 and 1.5; rounding .5 up would give [1, 2]
    assert count.tolist() == [0, 2]


def test_border_discard_ignores_the_window_borders():
    """With 0.25 of 4 frames, the first and last frame of every window are ignored."""
    count = speaker_count(example_b(), OFFSETS, num_frames=9, border_discard=0.25)
    # each window keeps only its frames 1 and 2, at global 1-2, 3-4 and 5-6;
    # global frames 0, 7 and 8 are left with no window -> 0
    assert count.tolist() == [0, 1, 1, 1, 2, 1, 1, 0, 0]


def test_sample_matches_pyannote(sample):
    """On the mock, K_f equals pyannote's ``count`` in all 3557 frames.

    Exact, frame by frame: rounding .5 up changes 57 frames and still passes the golden tests
    of reconstruct (DER 1.5 % < 2 %).
    """
    seg = sample.segmentation
    offsets = window_offsets(seg.window_starts, seg.frame_step)
    num_frames = num_global_frames(
        seg.window_duration, seg.window_step, seg.num_windows, seg.frame_step
    )
    count = speaker_count(seg.b, offsets, num_frames)

    golden = np.load(SAMPLE_DIR / "golden" / "pyannote.npz")
    np.testing.assert_array_equal(count, golden["count"].reshape(-1))
