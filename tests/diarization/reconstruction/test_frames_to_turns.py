"""Unit tests for step 4 of the reconstruction (#5): 0/1 per frame -> speaker turns. No model.

The small examples use frames of 0.5 s every 0.5 s that start at 0 s, so the centre of frame t is
at 0.25 + 0.5 t seconds. The first one is the output of step 3 for the example of
test_top_clusters: Ana (cluster 0) and Beto (cluster 1) in 9 global frames.
"""

import numpy as np
import pytest

from src.core.contracts import Turn
from src.core.testing import SAMPLE_DIR
from src.diarization.reconstruction.frames_to_turns import drop_short, fill_gaps, frames_to_turns

# frames of the small examples: start of frame 0, step and duration, in seconds
FRAMES = {"frame_start": 0.0, "frame_step": 0.5, "frame_duration": 0.5}


def test_each_run_of_ones_becomes_a_turn_between_frame_centres():
    """A turn runs from the centre of its first active frame to that of the first silent one."""
    discrete = np.array(
        [
            [1, 1, 1, 1, 1, 0, 0, 0, 0],  # Ana = SPEAKER_00
            [0, 0, 0, 0, 1, 1, 1, 1, 0],  # Beto = SPEAKER_01
        ],
        dtype=np.uint8,
    ).T
    turns = frames_to_turns(discrete, **FRAMES)
    # Ana: centre of frame 0 (0.25 s) -> centre of frame 5, her first silent frame (2.75 s)
    # Beto: centre of frame 4 (2.25 s) -> centre of frame 8 (4.25 s)
    assert turns == [Turn(0.25, 2.75, "SPEAKER_00"), Turn(2.25, 4.25, "SPEAKER_01")]


def test_a_turn_still_active_at_the_end_ends_at_the_last_centre():
    """With no silent frame after it, the turn ends at the centre of the last frame."""
    # SPEAKER_00 talks in frames 1 and 2, and frame 2 is the last one
    discrete = np.array([[0], [1], [1]], dtype=np.uint8)
    assert frames_to_turns(discrete, **FRAMES) == [Turn(0.75, 1.25, "SPEAKER_00")]


def test_a_single_active_last_frame_gives_no_turn():
    """Talking only in the last frame would give a turn of 0 s (centre to centre): none is made."""
    discrete = np.array([[0], [0], [1]], dtype=np.uint8)
    assert frames_to_turns(discrete, **FRAMES) == []


def test_fill_gaps_joins_pauses_shorter_than_min_duration_off():
    """Pauses of one speaker strictly shorter than min_duration_off are filled."""
    turns = [
        Turn(0.0, 1.0, "SPEAKER_00"),
        Turn(1.2, 2.0, "SPEAKER_00"),  # pause of 0.2 s: filled
        Turn(2.5, 3.0, "SPEAKER_00"),  # pause of exactly 0.5 s: kept (only shorter ones are filled)
        Turn(1.05, 1.15, "SPEAKER_01"),  # someone else inside the first pause: it does not matter
    ]
    assert fill_gaps(turns, 0.5) == [
        Turn(0.0, 2.0, "SPEAKER_00"),
        Turn(1.05, 1.15, "SPEAKER_01"),
        Turn(2.5, 3.0, "SPEAKER_00"),
    ]


def test_exclusive_fill_gaps_skips_pauses_where_someone_else_talks():
    """Exclusive turns: a pause is only filled if nobody else talks inside it, so none overlap."""
    turns = [
        Turn(0.0, 1.0, "SPEAKER_00"),
        Turn(1.2, 2.0, "SPEAKER_00"),  # pause of 0.2 s, but SPEAKER_01 talks inside it: kept
        Turn(2.2, 3.0, "SPEAKER_00"),  # pause of 0.2 s with nobody inside: filled
        Turn(1.05, 1.15, "SPEAKER_01"),
    ]
    assert fill_gaps(turns, 0.5, exclusive=True) == [
        Turn(0.0, 1.0, "SPEAKER_00"),
        Turn(1.05, 1.15, "SPEAKER_01"),
        Turn(1.2, 3.0, "SPEAKER_00"),
    ]


def test_drop_short_removes_turns_shorter_than_min_duration_on():
    """Turns strictly shorter than min_duration_on are removed; one of exactly that length stays."""
    turns = [
        Turn(0.0, 1.0, "SPEAKER_00"),
        Turn(1.05, 1.15, "SPEAKER_01"),  # 0.1 s: removed
        Turn(2.5, 3.0, "SPEAKER_00"),  # exactly 0.5 s: kept
    ]
    assert drop_short(turns, 0.5) == [Turn(0.0, 1.0, "SPEAKER_00"), Turn(2.5, 3.0, "SPEAKER_00")]


def test_sample_matches_pyannote(sample):
    """pyannote's ``discrete`` of the mock gives its 21 turns, every boundary within 1 ms.

    Exact: ending a turn at its last active frame, or using frame starts instead of centres,
    moves the boundaries by 17 or 31 ms and still passes the golden tests (DER under 2 %).
    """
    seg = sample.segmentation
    golden = np.load(SAMPLE_DIR / "golden" / "pyannote.npz")
    turns = frames_to_turns(
        golden["discrete"], float(seg.window_starts[0]), seg.frame_step, seg.frame_duration
    )
    assert len(turns) == len(sample.turns.turns)
    for mine, reference in zip(turns, sample.turns.turns):  # the RTTM keeps milliseconds
        assert mine.speaker == reference.speaker
        assert mine.start == pytest.approx(reference.start, abs=1e-3)
        assert mine.end == pytest.approx(reference.end, abs=1e-3)
