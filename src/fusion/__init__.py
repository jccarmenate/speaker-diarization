"""P4 — Word-speaker fusion and A1 (owner: LianetSoto). Issues #11, #12, #23.

Public entry points of the block. Keep the signatures: the golden tests (tests/fusion/) and the PR
sample report call them. The implementation lives in the other modules of this package.
"""

from __future__ import annotations

from src.core.contracts import ExclusiveTurns, Turns, Words

from .assignment import assign_speakers as _assign_speakers


def assign_speakers(
    words: Words, turns: Turns, exclusive_turns: ExclusiveTurns | None, config: dict
) -> Words:
    """Assign each word to a speaker: max temporal intersection, nearest turn, exclusive mode (#11).

    Returns the same words, in the same order, with ``speaker`` filled (``None`` only if there are
    no turns). ``config`` is the ``fusion`` section. See :mod:`src.fusion.assignment`.
    """
    return _assign_speakers(words, turns, exclusive_turns, config)
