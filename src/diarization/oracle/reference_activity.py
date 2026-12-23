"""Reference turns -> activity of every real person on the frames of the windows (#6).

The reference says "Ana talks from 1.2 s to 3.5 s"; the segmentation works with 0/1 per window and
frame. This module writes the reference in the second form, so that R3 can copy it and R4 can
compare the local speakers with it.
"""

from __future__ import annotations

import numpy as np

from src.core.contracts import Segmentation, Turns


def frame_centers(segmentation: Segmentation) -> np.ndarray:
    """In which second of the recording every frame of every window is.

    - ``segmentation``: only its timing is used (window starts, frame start, step and duration).

    Returns a (C, F) table, one row per window and one column per frame: ``[c, f]`` is the second
    where the center of frame f of window c falls. The same second can appear in several windows,
    because they overlap.
    """
    # seconds from the start of a window to the center of each of its frames, (F,)
    frame_offsets = (
        segmentation.frame_start
        + np.arange(segmentation.num_frames) * segmentation.frame_step
        + segmentation.frame_duration / 2
    )
    # one row per window: its start + the offset of each frame, (C, 1) + (F,) -> (C, F)
    return segmentation.window_starts[:, None] + frame_offsets


def reference_activity(segmentation: Segmentation, reference: Turns) -> np.ndarray:
    """(C, F, P) of 0/1: 1 if person p talks in frame f of window c, according to the reference.

    - ``segmentation``: only its timing is used (see :func:`frame_centers`);
    - ``reference``: true turns of the recording.

    P is the number of people in the reference; column p is ``reference.speakers[p]``. A person
    talks in a frame if the center of the frame falls inside one of their turns.
    """
    centers = frame_centers(segmentation)
    people = reference.speakers  # name of the person of each column

    # one column per person, all silent at the start, (C, F, P)
    activity = np.zeros((*centers.shape, len(people)), dtype=np.uint8)
    for turn in reference.turns:
        person = people.index(turn.speaker)
        # frames of any window whose center falls inside this turn, (C, F)
        inside = (centers >= turn.start) & (centers < turn.end)
        activity[inside, person] = 1
    return activity
