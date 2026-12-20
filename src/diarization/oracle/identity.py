"""R4, oracle global identity (#6): which real person every local speaker is.

It replaces the decision of the clustering (phase 3), so the error that is left comes from the
segmentation and the reconstruction. It works on the ``b`` of the network or on the one of R3.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.core.contracts import Segmentation, SpeakerEmbeddings, Turns

from .reference_activity import reference_activity

# value of pi_w for a local speaker that never talks in its window
SILENT = -1


def match_people(b: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """The real person that every local speaker is.

    - ``b`` (C, F, K): 0/1 of every local speaker (network or R3);
    - ``activity`` (C, F, P): 0/1 of every real person (``reference_activity``).

    Returns (C, K): for every local speaker, a column of ``activity``, or -1 if it is silent.

    Each local speaker gets the person it shares the most speech frames with in its window. In a
    tie, the one with the larger overlap ratio: frames where both talk / frames where either talks.
    Without it, someone who talks during the whole window would tie with the right person.

    Two local speakers of a window may get the same person (the network split one person in two).
    A local speaker that shares no frame with anybody still gets one (the first): its frames are
    false alarm whatever its person, and R4 only fixes the identity, not the voice.
    """
    num_windows, _, num_local = b.shape
    people = np.full((num_windows, num_local), SILENT, dtype=np.int64)

    for c in range(num_windows):
        local = b[c].astype(np.int64)  # (F, K); int so the counts below do not overflow uint8
        real = activity[c].astype(np.int64)  # (F, P)

        # frames where local speaker k and person p talk at the same time, (K, P)
        shared = local.T @ real
        # frames where at least one of the two talks, (K, P)
        either = local.sum(axis=0)[:, None] + real.sum(axis=0)[None, :] - shared
        # how much the two look alike, from 0 (never together) to 1 (always together), (K, P)
        ratio = shared / np.maximum(either, 1)

        for k in range(num_local):
            if local[:, k].sum() == 0:
                continue  # silent: stays -1
            # the people it shares the most frames with (more than one if they tie)
            candidates = shared[k] == shared[k].max()
            # among them, the one with the largest ratio
            people[c, k] = np.where(candidates, ratio[k], -1.0).argmax()

    return people


def person_centroids(e: np.ndarray, pi_w: np.ndarray, num_people: int) -> np.ndarray:
    """The centroid of every person (``mu_c`` of the contract).

    - ``e`` (C, K, D): embedding of every local speaker (NaN = no embedding, ignored);
    - ``pi_w`` (C, K): person of every local speaker (:func:`match_people`);
    - ``num_people``: P, number of people in the reference.

    Returns (P, D): row p is the plain mean of the embeddings of the local speakers of person p,
    as the clustering does with ``centroid_weighting: uniform``. A person without any embedding
    gets a row of NaN, as ``e`` does for a local speaker without one.
    """
    dimension = e.shape[-1]
    centroids = np.full((num_people, dimension), np.nan, dtype=np.float32)
    # local speakers that have an embedding, (C, K)
    has_embedding = ~np.isnan(e).any(axis=-1)

    for p in range(num_people):
        # embeddings of the local speakers of person p, (M, D)
        own = e[(pi_w == p) & has_embedding]
        if len(own) > 0:
            centroids[p] = own.mean(axis=0)

    return centroids


def oracle_identity(
    segmentation: Segmentation, embeddings: SpeakerEmbeddings, reference: Turns
) -> SpeakerEmbeddings:
    """R4: the same embeddings with the true identity, instead of the output of the clustering.

    - ``segmentation``: ``b`` and the timing of the windows (network or R3);
    - ``embeddings``: computed on the windows of ``segmentation``; ``e`` and ``n_wk`` are kept;
    - ``reference``: true turns of the recording.

    Returns a :class:`SpeakerEmbeddings` with ``pi_w`` (:func:`match_people`) and ``mu_c``
    (:func:`person_centroids`) instead of the ones of the clustering. Cluster i is the person
    ``reference.speakers[i]``.
    """
    # who really talks in every frame of every window, (C, F, P)
    activity = reference_activity(segmentation, reference)
    pi_w = match_people(segmentation.b, activity)
    mu_c = person_centroids(embeddings.e, pi_w, len(reference.speakers))
    return replace(embeddings, pi_w=pi_w, mu_c=mu_c)
