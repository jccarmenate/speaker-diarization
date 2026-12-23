"""P4 — Word-speaker fusion and A1 (owner: LianetSoto). Issues #11, #12, #23.

Public entry points of the block. Keep the signatures: the golden tests (tests/fusion/) and the PR
sample report call them. The implementation lives in the other modules of this package.
"""

from __future__ import annotations

from src.core.contracts import ExclusiveTurns, IdentityMap, Turns, Words

from .assignment import assign_speakers as _assign_speakers
from .style import SpeakerStyle
from .style import speech_style as _speech_style
from .transcript import format_script, group_utterances


def assign_speakers(
    words: Words, turns: Turns, exclusive_turns: ExclusiveTurns | None, config: dict
) -> Words:
    """Assign each word to a speaker: max temporal intersection, nearest turn, exclusive mode (#11).

    Returns the same words, in the same order, with ``speaker`` filled (``None`` only if there are
    no turns). ``config`` is the ``fusion`` section. See :mod:`src.fusion.assignment`.
    """
    return _assign_speakers(words, turns, exclusive_turns, config)


def script_transcript(words: Words, identity: IdentityMap | None = None) -> str:
    """Script-style transcript of the assigned words: one ``[start → end] SPEAKER: "text"`` line
    per run of consecutive words of the same speaker (#11). See :mod:`src.fusion.transcript`.

    ``identity`` (P5, optional) replaces the anonymous labels by the enrolled subjects' names.
    """
    return format_script(group_utterances(words), identity)


def speech_style(words: Words, turns: Turns, config: dict) -> dict[str, SpeakerStyle]:
    """Style and fluency features per speaker: speaking time, turns, interruptions, words per
    minute and pauses (#11). ``words`` are the assigned words; ``config`` is the ``fusion``
    section. See :mod:`src.fusion.style`.
    """
    return _speech_style(words, turns, config)
