"""Word-speaker assignment by maximum temporal intersection (issue #11).

Rules (design doc, integration section; docs/fundamentals/07):

1. each word goes to the speaker whose turns overlap its interval the most;
2. if several speakers are active during the word, the exclusive turns (one speaker at a time)
   decide, when ``use_exclusive`` is on and they are given;
3. a word that overlaps no turn (or has zero length) goes to the nearest turn in time.

``tolerance_s`` widens every word on both sides before intersecting.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from src.core.contracts import ExclusiveTurns, Turns, Words

#: Two overlaps closer than this (seconds) count as equal.
_EPS = 1e-9


@dataclass(frozen=True)
class FusionConfig:
    """The ``fusion`` section of configs/pipeline.yaml."""

    use_exclusive: bool = True
    tolerance_s: float = 0.0
    min_pause_s: float = 0.25  # used by the style features (src/fusion/style.py)
    min_rate_utterance_s: float = 1.0  # idem: shortest utterance counted in the speech rate

    @classmethod
    def from_dict(cls, config: dict | None) -> FusionConfig:
        config = dict(config or {})
        unknown = set(config) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown fusion parameters: {sorted(unknown)}")
        cfg = cls(**config)
        if cfg.tolerance_s < 0:
            raise ValueError("fusion.tolerance_s must be >= 0")
        if cfg.min_pause_s <= 0:
            raise ValueError("fusion.min_pause_s must be > 0")
        if cfg.min_rate_utterance_s < 0:
            raise ValueError("fusion.min_rate_utterance_s must be >= 0")
        return cfg


class _TurnTable:
    """Turns as numpy arrays, for vectorised intersection with one word at a time."""

    def __init__(self, turns: Turns, speakers: list[str]) -> None:
        index = {s: i for i, s in enumerate(speakers)}
        self.n_speakers = len(speakers)
        self.start = np.array([t.start for t in turns.turns], dtype=float)
        self.end = np.array([t.end for t in turns.turns], dtype=float)
        self.spk = np.array([index[t.speaker] for t in turns.turns], dtype=int)

    def __len__(self) -> int:
        return self.start.size

    def overlap(self, start: float, end: float) -> np.ndarray:
        """Seconds of [start, end] covered by each speaker's turns, shape (n_speakers,)."""
        inter = np.clip(np.minimum(self.end, end) - np.maximum(self.start, start), 0.0, None)
        return np.bincount(self.spk, weights=inter, minlength=self.n_speakers)

    def nearest(self, start: float, end: float) -> int:
        """Speaker of the turn closest to [start, end] (gap 0 if they touch or overlap)."""
        gaps = np.maximum(np.maximum(self.start - end, start - self.end), 0.0)
        return int(self.spk[np.argmin(gaps)])

    def closest_centre(self, start: float, end: float, candidates: np.ndarray) -> int:
        """Among ``candidates``, the speaker with an overlapping turn centred closest to the word."""
        covering = (self.start < end) & (self.end > start) & np.isin(self.spk, candidates)
        centre_gap = np.abs((self.start + self.end) / 2 - (start + end) / 2)
        return int(self.spk[covering][np.argmin(centre_gap[covering])])


def _winners(scores: np.ndarray) -> np.ndarray:
    """Speakers with the maximum positive score (empty if every score is zero)."""
    top = scores.max(initial=0.0)
    return np.flatnonzero(scores >= top - _EPS) if top > _EPS else np.array([], dtype=int)


def assign_speakers(
    words: Words, turns: Turns, exclusive_turns: ExclusiveTurns | None, config: dict
) -> Words:
    """Return a copy of ``words`` with ``speaker`` filled; the input is not modified."""
    cfg = FusionConfig.from_dict(config)
    use_exclusive = cfg.use_exclusive and exclusive_turns is not None
    speakers = sorted(set(turns.speakers) | set(exclusive_turns.speakers if use_exclusive else []))
    normal = _TurnTable(turns, speakers)
    exclusive = _TurnTable(exclusive_turns, speakers) if use_exclusive else None

    assigned = []
    for w in words.words:
        start, end = max(w.start - cfg.tolerance_s, 0.0), w.end + cfg.tolerance_s
        index = _speaker_index(start, end, normal, exclusive)
        assigned.append(replace(w, speaker=None if index is None else speakers[index]))
    return replace(words, words=assigned)


def _speaker_index(
    start: float,
    end: float,
    normal: _TurnTable,
    exclusive: _TurnTable | None,
) -> int | None:
    """Index of the speaker of the word [start, end]; ``None`` only if there are no turns."""
    if len(normal) == 0:
        return None

    if end > start:
        overlap = normal.overlap(start, end)
        table, winners = normal, _winners(overlap)
        # Rule 2: several speakers active during the word -> the exclusive turns decide
        if exclusive is not None and np.count_nonzero(overlap > _EPS) > 1:
            decided = _winners(exclusive.overlap(start, end))
            if decided.size:
                table, winners = exclusive, decided
        if winners.size == 1:
            return int(winners[0])
        if winners.size > 1:  # exact tie: break it in the turns that produced it
            return table.closest_centre(start, end, winners)

    # Rule 3: no intersection (or zero-length word) -> nearest turn. The exclusive turns cover
    # the same speech with one speaker at a time, so they also settle zero-length words in overlaps.
    table = exclusive if exclusive is not None and len(exclusive) else normal
    return table.nearest(start, end)
