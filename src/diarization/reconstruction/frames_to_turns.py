"""Step 4 of the reconstruction (#5): 0/1 per global frame -> speaker turns in seconds.

Reference: pyannote 3.4.0, ``pyannote/audio/utils/signal.py``, ``Binarize`` (called by
``SpeakerDiarization.to_annotation``), and ``pyannote.core`` ``Timeline.support`` for
``min_duration_off``.
"""

from __future__ import annotations

import numpy as np

from src.core.contracts import Turn


def frames_to_turns(
    discrete: np.ndarray, frame_start: float, frame_step: float, frame_duration: float
) -> list[Turn]:
    """Every run of consecutive 1s in column c becomes one turn of ``SPEAKER_{c:02d}``.

    - ``discrete`` (T, N) uint8: 1 where cluster c talks in global frame t (step 3);
    - ``frame_start``: start of global frame 0, in seconds (``window_starts[0]``);
    - ``frame_step``: seconds between two consecutive frames;
    - ``frame_duration``: seconds that each frame covers.

    The centre of frame t is ``frame_start + t * frame_step + frame_duration / 2``. A turn starts at
    the centre of its first active frame and ends at the centre of the first inactive frame after
    it; if it is still active in the last frame, it ends at the centre of the last frame.
    Labels are not renumbered: cluster c is always ``SPEAKER_{c:02d}`` (``Turns`` contract).
    """
    num_frames, num_clusters = discrete.shape
    # centre of every global frame, in seconds, (T,)
    centres = frame_start + np.arange(num_frames) * frame_step + frame_duration / 2
    turns = []
    for c in range(num_clusters):
        speaker = f"SPEAKER_{c:02d}"
        # centre of the first frame of the turn in progress (None: cluster c is not talking)
        start = None
        for t in range(num_frames):
            talking = discrete[t, c] == 1
            if talking and start is None:
                # a turn starts: frame t is its first active frame
                start = centres[t]
            elif not talking and start is not None:
                # the turn ends: frame t is the first inactive frame after it
                turns.append(Turn(float(start), float(centres[t]), speaker))
                start = None
        # still talking in the last frame: the turn ends at its centre (if it lasts at all)
        if start is not None and centres[-1] > start:
            turns.append(Turn(float(start), float(centres[-1]), speaker))
    return sorted(turns)


def fill_gaps(turns: list[Turn], min_duration_off: float, exclusive: bool = False) -> list[Turn]:
    """Join turns of the same speaker separated by less than ``min_duration_off`` seconds.

    - ``turns``: from :func:`frames_to_turns`;
    - ``min_duration_off``: shortest silence kept inside one speaker (``min_duration_off_s``);
    - ``exclusive``: if True, a gap is only filled when no other speaker talks inside it, so the
      turns still never overlap.

    ``min_duration_off = 0`` returns the turns unchanged (pyannote 3.1).
    """
    if min_duration_off <= 0:
        return list(turns)
    filled = []
    for speaker in sorted({turn.speaker for turn in turns}):
        # the turns of this speaker, in order, and the turns of everybody else
        own = sorted(turn for turn in turns if turn.speaker == speaker)
        others = [turn for turn in turns if turn.speaker != speaker]
        current = own[0]
        for following in own[1:]:
            # silence between the turn in progress and the following one
            gap_start, gap_end = current.end, following.start
            short = gap_end - gap_start < min_duration_off
            # exclusive turns: filling the gap must not cover another speaker
            free = not exclusive or not any(
                other.start < gap_end and other.end > gap_start for other in others
            )
            if short and free:
                current = Turn(current.start, max(current.end, following.end), speaker)
            else:
                filled.append(current)
                current = following
        filled.append(current)
    return sorted(filled)


def drop_short(turns: list[Turn], min_duration_on: float) -> list[Turn]:
    """Remove the turns shorter than ``min_duration_on`` seconds (applied after :func:`fill_gaps`).

    - ``turns``: from :func:`fill_gaps`;
    - ``min_duration_on``: shortest turn kept (``min_duration_on_s``; pyannote always uses 0).
    """
    return [turn for turn in turns if turn.duration >= min_duration_on]
