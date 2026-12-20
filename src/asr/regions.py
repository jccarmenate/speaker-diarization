"""Speech regions for Whisper.

The ASR branch has no VAD of its own: it transcribes where the diarization says someone speaks,
V_f = 1[K_f >= 1], which is the union of all speaker turns (:meth:`Turns.speech_regions`). So
oracle speech (reduction R2) is just the reference turns, and pyannote's VAD the pyannote turns.

Before Whisper, those regions are reshaped:

- regions separated by less than ``min_gap`` (tau_sep) are merged, so Whisper keeps the context
  across short pauses, as long as the merged region stays within ``max_duration`` (30 s, the
  context window of Whisper);
- a single region longer than ``max_duration`` (continuous speech) is split into equal parts no
  longer than it. Such a cut may fall inside a word; the CTC alignment works on absolute times,
  so only that word is affected;
- a region shorter than ``min_duration`` (a lone "yeah", a cough) is joined to its nearest
  neighbour, gap included, if the gap is at most ``max_join_gap`` and the result still fits in
  ``max_duration``: Whisper then hears it with some context instead of alone, where it is more
  prone to invent text. The gap cap keeps long silences (V_f = 0) out of Whisper's input, where
  it hallucinates most. The region is never dropped: if no neighbour qualifies, it stays as it
  is. ``min_duration = 0`` turns this off.

Times are absolute seconds from the start of the recording, as in every contract.
"""

from __future__ import annotations

import math

from src.core.contracts import Turns

Region = tuple[float, float]


def speech_regions(
    turns: Turns,
    min_gap: float,
    max_duration: float,
    min_duration: float = 0.0,
    max_join_gap: float = 0.0,
) -> list[Region]:
    """Regions to transcribe: union of ``turns``, merged across gaps < ``min_gap``, each region
    at most ``max_duration`` seconds long, regions shorter than ``min_duration`` joined to a
    neighbour at most ``max_join_gap`` seconds away when possible. Sorted and non-overlapping."""
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")
    if max_duration <= 0:
        raise ValueError(f"max_duration must be > 0, got {max_duration}")
    if not 0 <= min_duration <= max_duration:
        raise ValueError(f"min_duration must be in [0, max_duration], got {min_duration}")
    if max_join_gap < 0:
        raise ValueError(f"max_join_gap must be >= 0, got {max_join_gap}")
    pieces = [
        piece
        for start, end in turns.speech_regions(0.0)
        for piece in split_region(start, end, max_duration)
    ]
    merged: list[list[float]] = []
    for start, end in pieces:
        if merged and start - merged[-1][1] < min_gap and end - merged[-1][0] <= max_duration:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    regions = [(start, end) for start, end in merged]
    return attach_short_regions(regions, min_duration, max_duration, max_join_gap)


def attach_short_regions(
    regions: list[Region], min_duration: float, max_duration: float, max_join_gap: float
) -> list[Region]:
    """Join every region shorter than ``min_duration`` to the neighbour with the smaller gap
    among those at most ``max_join_gap`` away that it fits with (merged length <=
    ``max_duration``); keep it alone otherwise."""
    result = [list(region) for region in regions]
    i = 0
    while i < len(result):
        start, end = result[i]
        if end - start >= min_duration:
            i += 1
            continue
        options = []  # (gap, neighbour index)
        if i > 0 and end - result[i - 1][0] <= max_duration:
            options.append((start - result[i - 1][1], i - 1))
        if i + 1 < len(result) and result[i + 1][1] - start <= max_duration:
            options.append((result[i + 1][0] - end, i + 1))
        options = [(gap, j) for gap, j in options if gap <= max_join_gap]
        if not options:
            i += 1
            continue
        first, second = sorted((i, min(options)[1]))
        result[first][1] = result[second][1]
        del result[second]
        i = first  # the joined region may still be short: check it again
    return [(start, end) for start, end in result]


def split_region(start: float, end: float, max_duration: float) -> list[Region]:
    """Split ``[start, end]`` into the fewest equal consecutive parts of at most ``max_duration``."""
    n = max(1, math.ceil((end - start) / max_duration))
    bounds = [start + i * (end - start) / n for i in range(n)] + [end]
    return list(zip(bounds, bounds[1:]))


def regions_from_config(turns: Turns, config: dict) -> list[Region]:
    """:func:`speech_regions` with the ``asr`` section of configs/pipeline.yaml."""
    return speech_regions(
        turns,
        config["min_region_gap_s"],
        config["max_region_duration_s"],
        config["min_region_duration_s"],
        config["max_join_gap_s"],
    )
