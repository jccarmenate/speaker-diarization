"""R3, oracle local segmentation (#6): the segmentation of every window, taken from the reference.

It replaces the network (phase 1), so the error that is left comes from the embeddings, the
clustering and the reconstruction. It keeps what the network cannot avoid:

- the same capacity limits: at most K = 3 local speakers per window and 2 talking at once;
- a random local index per window, so the clustering still has to find out who is who.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.core.contracts import Segmentation, Turns

from .reference_activity import reference_activity

# most people talking at once in a frame that the network can express (its powerset classes)
MAX_SIMULTANEOUS = 2


def most_talkative(activity: np.ndarray, max_speakers: int) -> np.ndarray:
    """Who stays in one window: the people who talk most in it.

    - ``activity`` (F, P): 0/1 of every person in the frames of the window;
    - ``max_speakers``: how many may stay (K, local speakers per window).

    Returns their columns in ``activity``, from most to least talkative. People who are silent in
    the window are left out, so there may be fewer than ``max_speakers``.
    """
    # frames that each person talks in this window, (P,)
    frames_talked = activity.sum(axis=0)
    # columns from most to least talkative ("stable": in a tie, the lower column first)
    order = np.argsort(-frames_talked, kind="stable")
    # without the silent people, and at most max_speakers
    return order[frames_talked[order] > 0][:max_speakers]


def limit_overlap(activity: np.ndarray, max_simultaneous: int = MAX_SIMULTANEOUS) -> np.ndarray:
    """Silences the people who are too many in a frame.

    - ``activity`` (F, L): 0/1 of the L people who stay in the window, with the columns from most
      to least talkative (:func:`most_talkative`).

    Returns the same (F, L) table with at most ``max_simultaneous`` ones in each row: in a frame
    with too many people, those who talk most in the window keep their 1.
    """
    # position of each person among those who talk in the frame, counting from the left: 1, 2, 3...
    position = np.cumsum(activity, axis=1)
    # the columns go from most to least talkative: the first ones stay
    return np.where(position <= max_simultaneous, activity, 0)


def oracle_segmentation(segmentation: Segmentation, reference: Turns, config: dict) -> Segmentation:
    """R3: the segmentation a perfect network would give.

    - ``segmentation``: only a template, for the timing and the number of local speakers K; its
      ``s`` and ``b`` are not used;
    - ``reference``: true turns of the recording;
    - ``config``: the ``oracle`` section of configs/pipeline.yaml (``seed``: random local indices;
      the same seed always gives the same result).

    Returns a :class:`Segmentation` with the timing of the template. In its ``b``, every local
    speaker is one real person, after the capacity limits; ``s`` is ``b`` as float, because the
    oracle is certain (its probabilities are 0 or 1).
    """
    rng = np.random.default_rng(config.get("seed", 0))
    # who really talks in every frame of every window, (C, F, P)
    activity = reference_activity(segmentation, reference)

    b = np.zeros_like(segmentation.b, dtype=np.uint8)  # (C, F, K), all silent at the start
    for c in range(segmentation.num_windows):
        # the people who stay in this window, from most to least talkative, at most K
        people = most_talkative(activity[c], segmentation.num_local_speakers)
        # their activity, with at most 2 talking at once, (F, L)
        kept = limit_overlap(activity[c][:, people])

        # a different random order of the local indices 0..K-1 in each window
        local_indices = rng.permutation(segmentation.num_local_speakers)
        for i in range(len(people)):
            b[c, :, local_indices[i]] = kept[:, i]

    return replace(segmentation, s=b.astype(np.float32), b=b)
