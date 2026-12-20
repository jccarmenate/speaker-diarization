"""Unit tests for the reference activity of the oracles (#6): true turns -> 0/1 per window. No model.

Small example: 2 windows of 4 frames that start at 0 s and 2 s, with frames of 1 s. The centers of
the frames are 0.5, 1.5, 2.5, 3.5 s in window 0 and 2.5, 3.5, 4.5, 5.5 s in window 1.
"""

import numpy as np

from src.core.contracts import Segmentation, Turns
from src.diarization.oracle.reference_activity import frame_centers, reference_activity


def example_windows(**timing) -> Segmentation:
    """Windows of the example; only their timing matters, so ``s`` and ``b`` are empty."""
    defaults = {
        "window_duration": 4.0,
        "window_step": 2.0,
        "frame_duration": 1.0,
        "frame_step": 1.0,
    }
    return Segmentation(
        s=np.zeros((2, 4, 3), dtype=np.float32),
        b=np.zeros((2, 4, 3), dtype=np.uint8),
        window_starts=np.array([0.0, 2.0]),
        **(defaults | timing),
    )


def test_frame_centers_add_window_start_frame_start_and_half_a_frame():
    """Center of a frame = start of its window + frame_start + position + half of its duration."""
    # frames of 0.4 s every 1 s, the first one 0.1 s after the start of the window
    centers = frame_centers(example_windows(frame_start=0.1, frame_duration=0.4))
    np.testing.assert_allclose(centers, [[0.3, 1.3, 2.3, 3.3], [2.3, 3.3, 4.3, 5.3]])


def test_each_person_talks_in_the_frames_inside_their_turns():
    """Every turn marks its frames in all the windows that see it, in the column of its person.

    Beto talks first, but the columns go in alphabetical order, as in ``reference.speakers``.
    """
    reference = Turns("x", [(0.0, 3.0, "Beto"), (2.0, 5.0, "Ana"), (5.0, 6.0, "Beto")])
    activity = reference_activity(example_windows(), reference)

    assert activity[0].T.tolist() == [[0, 0, 1, 1], [1, 1, 1, 0]]  # window 0: Ana, Beto
    assert activity[1].T.tolist() == [[1, 1, 1, 0], [1, 0, 0, 1]]  # window 1: Ana, Beto (2 turns)


def test_a_turn_includes_its_start_but_not_its_end():
    """A center exactly where one turn ends and the next one starts belongs only to the next."""
    reference = Turns("x", [(0.5, 2.5, "Ana"), (2.5, 3.0, "Beto")])
    activity = reference_activity(example_windows(), reference)
    assert activity[0].T.tolist() == [[1, 1, 0, 0], [0, 0, 1, 0]]
