"""Speech regions for Whisper.

The ASR branch has no VAD of its own: it transcribes where the diarization says someone speaks,
V_f = 1[K_f >= 1], which is the union of all speaker turns (:meth:`Turns.speech_regions`). So
oracle speech (reduction R2) is just the reference turns, and pyannote's VAD the pyannote turns.

Before Whisper, those regions are reshaped:

- regions separated by less than ``min_gap`` (tau_sep) are merged, so Whisper keeps the context
  across short pauses, as long as the merged region stays within ``max_duration`` (30 s, the
  context window of Whisper);
- a single region longer than ``max_duration`` (continuous speech) is split into equal parts no
  longer than it. Such a cut may fall inside a word; the CTC alignment (#10) works on absolute
  times, so only that word is affected.

Times are absolute seconds from the start of the recording, as in every contract.
"""

from __future__ import annotations

import math

from src.core.contracts import Turns

Region = tuple[float, float]


def speech_regions(turns: Turns, min_gap: float, max_duration: float) -> list[Region]:
    """Regions to transcribe: union of ``turns``, merged across gaps < ``min_gap``, each region
    at most ``max_duration`` seconds long. Sorted and non-overlapping."""
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")
    if max_duration <= 0:
        raise ValueError(f"max_duration must be > 0, got {max_duration}")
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
    return [(start, end) for start, end in merged]


def split_region(start: float, end: float, max_duration: float) -> list[Region]:
    """Split ``[start, end]`` into the fewest equal consecutive parts of at most ``max_duration``."""
    n = max(1, math.ceil((end - start) / max_duration))
    bounds = [start + i * (end - start) / n for i in range(n)] + [end]
    return list(zip(bounds, bounds[1:]))


def regions_from_config(turns: Turns, config: dict) -> list[Region]:
    """:func:`speech_regions` with the ``asr`` section of configs/pipeline.yaml."""
    return speech_regions(turns, config["min_region_gap_s"], config["max_region_duration_s"])
