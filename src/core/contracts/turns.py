"""Turns contract — producer P1 (reconstruction) → consumers P3 (voice regions), P4, P6.

Speaker turns as RTTM (``SPEAKER <uri> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>``):

- :class:`Turns` (``turns.rttm``): normal diarization, overlapping turns allowed;
- :class:`ExclusiveTurns` (``turns_exclusive.rttm``): at most one speaker at any time (K_f <= 1),
  used by the word–speaker fusion to resolve overlaps (consumers P4, P6 only).

The union of all turns is the voice indicator V_f (Key idea 1): see :meth:`Turns.speech_regions`.
The same classes hold reference (oracle) turns.

Speaker labels of system turns: global cluster ``i`` (row ``i`` of ``SpeakerEmbeddings.mu_c``,
value ``i`` in ``pi_w``) is labelled ``SPEAKER_{i:02d}``. P5 relies on this to find the centroid of
each speaker. Labels are **not** renumbered: if a cluster ends up with no turns, its label is
simply missing (e.g. ``SPEAKER_00`` and ``SPEAKER_02`` only). This differs from the last step of
``pyannote``'s ``SpeakerDiarization.apply``, which renames the clusters that have turns to
consecutive labels (and reorders its centroids to match). Because some clusters may have no turns,
the speakers of a recording are :attr:`Turns.speakers`, not the rows of ``mu_c``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, NamedTuple

from .base import Contract, check
from .mocks import MockContext, mock_builder


class Turn(NamedTuple):
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Turns(Contract):
    uri: str
    turns: list[Turn] = field(default_factory=list)

    filename: ClassVar[str] = "turns.rttm"
    _name: ClassVar[str] = "Turns"

    def __post_init__(self) -> None:
        self.turns = sorted(Turn(float(a), float(b), str(s)) for a, b, s in self.turns)

    @property
    def speakers(self) -> list[str]:
        return sorted({t.speaker for t in self.turns})

    def speech_regions(self, min_gap: float = 0.0) -> list[tuple[float, float]]:
        """Union of all turns (voice indicator V_f), merging regions separated by < ``min_gap``."""
        regions: list[list[float]] = []
        for t in self.turns:
            if regions and t.start <= regions[-1][1] + min_gap:
                regions[-1][1] = max(regions[-1][1], t.end)
            else:
                regions.append([t.start, t.end])
        return [(a, b) for a, b in regions]

    def validate(self) -> None:
        c = self._name
        check(bool(self.uri) and " " not in self.uri, c, "`uri` must be a non-empty word")
        for t in self.turns:
            check(t.start >= 0 and t.end > t.start, c, f"invalid turn {t}")
            # RTTM stores milliseconds (see _write): a turn that rounds to 0 ms would be written
            # with duration 0.000 and then fail to load, so reject it here, at the producer.
            check(
                round(t.end * 1000) > round(t.start * 1000),
                c,
                f"turn shorter than 1 ms (RTTM resolution): {t}",
            )
            check(bool(t.speaker) and " " not in t.speaker, c, f"invalid speaker label in {t}")

    def _write(self, path: Path) -> None:
        # Round start and end to milliseconds and derive the duration from them, so that
        # start + duration on reload gives back the rounded end. Rounding start and duration
        # separately can make a turn end 1 ms after the next one starts, which breaks
        # ExclusiveTurns.load for adjacent turns.
        lines = []
        for t in self.turns:
            start_ms, end_ms = round(t.start * 1000), round(t.end * 1000)
            lines.append(
                f"SPEAKER {self.uri} 1 {start_ms / 1000:.3f} {(end_ms - start_ms) / 1000:.3f}"
                f" <NA> <NA> {t.speaker} <NA> <NA>"
            )
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def _read(cls, path: Path) -> Turns:
        uri, turns = path.parent.name, []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts or parts[0] != "SPEAKER":
                continue
            uri, start, duration = parts[1], float(parts[3]), float(parts[4])
            turns.append(Turn(start, start + duration, parts[7]))
        return cls(uri=uri, turns=turns)


@dataclass
class ExclusiveTurns(Turns):
    """Turns with at most one active speaker at any time."""

    filename: ClassVar[str] = "turns_exclusive.rttm"
    _name: ClassVar[str] = "ExclusiveTurns"

    def validate(self) -> None:
        super().validate()
        for prev, nxt in zip(self.turns, self.turns[1:]):
            check(nxt.start >= prev.end - 1e-3, self._name, f"overlapping turns {prev} and {nxt}")


@mock_builder(Turns)
def make_mock(ctx: MockContext) -> Turns:
    return Turns(uri=ctx.uri, turns=ctx.turns)


@mock_builder(ExclusiveTurns)
def make_exclusive_mock(ctx: MockContext) -> ExclusiveTurns:
    return ExclusiveTurns(uri=ctx.uri, turns=ctx.exclusive_turns)
