"""Speech style and fluency features per speaker (issue #11).

Design doc, Table 2 ("Velocidad de habla, pausas, tiempo de habla, turnos e interrupciones"), and
docs/fundamentals/08 §8.1: computed directly from the system outputs, with no model.

From the diarization (the speaker's turns):

- ``speaking_time_s``: length of the union of the speaker's turns;
- ``speaking_share``: that time over the sum of every speaker's speaking time;
- ``turns`` and ``mean_turn_s``: number of turns and their mean length (speaking time / turns);
- ``interruptions``: turns that start while another speaker is talking and outlast that speaker's
  turn (the other one stops first: the floor is taken). A turn that starts and ends inside
  someone else's turn (a backchannel such as "Mm-hmm") is not an interruption.

From the ASR (the speaker's words, after :func:`assign_speakers`):

- ``words``: number of words;
- ``words_per_minute``: words over the time spanned by the speaker's utterances (each run of
  consecutive words in the script, first word start to last word end), so pauses within an
  utterance count but the silences while others talk do not. Only utterances of at least
  ``min_rate_utterance_s`` count: a lone "Yeah" spans a fraction of a second and would push the
  rate far above the speaker's real pace. ``None`` if the speaker has no such utterance;
- ``pauses`` and ``mean_pause_s``: silent gaps of at least ``min_pause_s`` between consecutive
  words of the same utterance.

Words without speaker are ignored. Undefined averages (no words, no pauses) are ``None``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from src.core.contracts import Turn, Turns, Words

from .assignment import FusionConfig
from .transcript import group_utterances

#: Times closer than this (seconds) count as equal.
_EPS = 1e-9


@dataclass(frozen=True)
class SpeakerStyle:
    speaking_time_s: float
    speaking_share: float
    turns: int
    mean_turn_s: float | None
    interruptions: int
    words: int
    words_per_minute: float | None
    pauses: int
    mean_pause_s: float | None


def speech_style(words: Words, turns: Turns, config: dict) -> dict[str, SpeakerStyle]:
    """Style and fluency features of every speaker found in ``turns`` or in ``words``.

    ``words`` are the assigned words; ``config`` is the ``fusion`` section (``min_pause_s``,
    ``min_rate_utterance_s``).
    """
    cfg = FusionConfig.from_dict(config)
    turns_of: dict[str, list[Turn]] = defaultdict(list)
    for t in turns.turns:
        turns_of[t.speaker].append(t)
    utterances_of = defaultdict(list)
    for u in group_utterances(words):
        if u.speaker is not None:
            utterances_of[u.speaker].append(u)

    speakers = sorted(set(turns_of) | set(utterances_of))
    time = {s: _union_length(turns_of[s]) for s in speakers}
    total = sum(time.values())
    interrupting = _interruptions(turns)

    style = {}
    for s in speakers:
        n_turns = len(turns_of[s])
        n_words = sum(len(u.words) for u in utterances_of[s])
        timed = [u for u in utterances_of[s] if u.end - u.start >= cfg.min_rate_utterance_s - _EPS]
        timed_words = sum(len(u.words) for u in timed)
        span = sum(u.end - u.start for u in timed)
        gaps = [
            b.start - a.end
            for u in utterances_of[s]
            for a, b in zip(u.words, u.words[1:])
            if b.start - a.end >= cfg.min_pause_s - _EPS
        ]
        style[s] = SpeakerStyle(
            speaking_time_s=time[s],
            speaking_share=time[s] / total if total > 0 else 0.0,
            turns=n_turns,
            mean_turn_s=time[s] / n_turns if n_turns else None,
            interruptions=interrupting[s],
            words=n_words,
            words_per_minute=60 * timed_words / span if timed_words and span > 0 else None,
            pauses=len(gaps),
            mean_pause_s=float(np.mean(gaps)) if gaps else None,
        )
    return style


def _union_length(turns: list[Turn]) -> float:
    """Seconds covered by at least one of ``turns`` (overlaps counted once)."""
    length, covered_until = 0.0, -np.inf
    for t in sorted(turns):
        start = max(t.start, covered_until)
        if t.end > start:
            length += t.end - start
        covered_until = max(covered_until, t.end)
    return length


def _interruptions(turns: Turns) -> dict[str, int]:
    """Per speaker, turns that start inside another speaker's turn and end after it."""
    start = np.array([t.start for t in turns.turns], dtype=float)
    end = np.array([t.end for t in turns.turns], dtype=float)
    speaker = np.array([t.speaker for t in turns.turns], dtype=object)
    counts: dict[str, int] = defaultdict(int)
    for t in turns.turns:
        interrupted = (
            (speaker != t.speaker)
            & (start < t.start - _EPS)
            & (end > t.start + _EPS)
            & (end < t.end - _EPS)
        )
        if interrupted.any():
            counts[t.speaker] += 1
    return counts
