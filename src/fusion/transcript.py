"""Script-style transcript (issue #11): consecutive words of the same speaker become one line.

Design doc (word-speaker fusion) and docs/fundamentals/07 §7.3::

    [00:12.4 → 00:15.1] SPEAKER_00: "Deberíamos lanzar la beta la próxima semana."

- An utterance (one line) is a maximal run of consecutive words with the same speaker: a new line
  starts every time the speaker changes, and nothing else splits it, as in the design.
- It starts at its first word and ends at the latest end of its words.
- With P5's :class:`IdentityMap`, a label matched to an enrolled subject is shown with the
  subject's name; otherwise the anonymous label is kept. Words without speaker (there were no
  turns) are shown as ``UNKNOWN``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from src.core.contracts import IdentityMap, Word, Words

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Utterance:
    """One line of the script: consecutive words of one speaker."""

    speaker: str | None
    start: float
    end: float
    words: tuple[Word, ...]

    @property
    def text(self) -> str:
        return " ".join(w.word for w in self.words)


def group_utterances(words: Words) -> list[Utterance]:
    """Group the (already assigned) words into utterances, in time order."""
    utterances = []
    for speaker, run in groupby(words.words, key=lambda w: w.speaker):
        run = tuple(run)
        utterances.append(Utterance(speaker, run[0].start, max(w.end for w in run), run))
    return utterances


def format_script(utterances: list[Utterance], identity: IdentityMap | None = None) -> str:
    """One ``[start → end] SPEAKER: "text"`` line per utterance (empty string if there are none)."""
    lines = [
        f'[{_clock(u.start)} → {_clock(u.end)}] {_name(u.speaker, identity)}: "{u.text}"'
        for u in utterances
    ]
    return "".join(line + "\n" for line in lines)


def _name(label: str | None, identity: IdentityMap | None) -> str:
    if label is None:
        return UNKNOWN
    subject = identity.subject_of(label) if identity is not None else None
    return subject or label


def _clock(seconds: float) -> str:
    """``mm:ss.d`` (tenths of a second), with ``h:`` in front from one hour on."""
    tenths = round(seconds * 10)
    hours, tenths = divmod(tenths, 36_000)
    minutes, tenths = divmod(tenths, 600)
    clock = f"{minutes:02d}:{tenths // 10:02d}.{tenths % 10}"
    return f"{hours}:{clock}" if hours else clock
