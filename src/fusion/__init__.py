"""P4 — Word-speaker fusion and A1 (owner: LianetSoto). Issues #11, #12, #23.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/fusion/) and the PR sample report call them.
"""

from __future__ import annotations

from src.core.contracts import ExclusiveTurns, Turns, Words


def assign_speakers(
    words: Words, turns: Turns, exclusive_turns: ExclusiveTurns | None, config: dict
) -> Words:
    """Assign each word to a speaker: max temporal intersection, nearest turn, exclusive mode (#11).

    Returns the same words with ``speaker`` filled. ``config`` is the ``fusion`` section.
    """
    raise NotImplementedError("P4 #11: assign_speakers")
