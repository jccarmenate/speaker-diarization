"""Times for the words the CTC alignment could not place.

The CTC model only knows letters, so a word written without any (``"20"``, ``"%"``, ``"1.000"``)
gets no frames, and when Whisper's text does not fit in the audio no word gets any. Those words
are kept, with times estimated from their neighbours (``interpolated=True`` in the Words
contract), so that the fusion can still give them a speaker.

``linear_neighbors``: a run of consecutive unaligned words fills the gap between the end of the
previous aligned word and the start of the next one; at the edges of the region, the region
bounds take their place. The gap is shared in proportion to the number of letters and digits of
each word (at least one), i.e. time is interpolated linearly along the characters of the run.
If the neighbours touch, the gap is empty and those words get a zero duration at that instant.

Times are in seconds; the aligned words are left as they are.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Span = tuple[float, float]

METHODS = ("linear_neighbors",)


def interpolate_unaligned(
    spans: Sequence[Span | None],
    words: Sequence[str],
    region: Span,
    method: str = "linear_neighbors",
) -> list[Span]:
    """Times of every word of a region: ``spans[i]`` if aligned, estimated if None.

    ``spans`` must be sorted and inside ``region``, as the CTC alignment gives them; ``words``
    are the texts, used to weigh each unaligned word by its length.
    """
    if method not in METHODS:
        raise ValueError(f"unknown interpolation method {method!r}, expected one of {METHODS}")
    if len(spans) != len(words):
        raise ValueError(f"{len(spans)} spans for {len(words)} words")
    result = list(spans)
    i = 0
    while i < len(spans):
        if spans[i] is not None:
            i += 1
            continue
        j = i  # unaligned run: words i..j-1
        while j < len(spans) and spans[j] is None:
            j += 1
        left = spans[i - 1][1] if i > 0 else region[0]
        right = max(spans[j][0] if j < len(spans) else region[1], left)
        weights = np.array([_weight(word) for word in words[i:j]], dtype=np.float64)
        bounds = left + (right - left) * np.concatenate([[0.0], np.cumsum(weights)]) / weights.sum()
        bounds[-1] = right  # exact, despite rounding
        for k in range(i, j):
            result[k] = (float(bounds[k - i]), float(bounds[k - i + 1]))
        i = j
    return result


def _weight(word: str) -> int:
    """Length used to share a gap: letters and digits of the word, at least 1."""
    return max(1, sum(char.isalnum() for char in word))
