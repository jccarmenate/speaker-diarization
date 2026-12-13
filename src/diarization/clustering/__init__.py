"""P2 — Embeddings and clustering (owner: MaureenSales). Issues #7, #8.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/diarization/clustering/) and the PR sample report call them.
"""

from __future__ import annotations

import numpy as np

from src.core.contracts import Audio, Segmentation, SpeakerEmbeddings

from . import ahc


def embed(audio: Audio, segmentation: Segmentation, config: dict) -> SpeakerEmbeddings:
    """Phase 2: clean-speech masks + WeSpeaker ResNet34 -> ``e`` and ``n_wk`` (issue #7).

    Returns embeddings without ``pi_w``/``mu_c``. ``config`` is the ``embeddings`` section.
    """
    raise NotImplementedError("P2 #7: embed")


def cluster(
    embeddings: SpeakerEmbeddings, segmentation: Segmentation, config: dict
) -> SpeakerEmbeddings:
    """Phase 3: centroid AHC + per-window assignment -> ``pi_w`` and ``mu_c`` (issue #8).

    ``config`` is the ``clustering`` section of configs/pipeline.yaml (see :mod:`.ahc`):
    ``linkage``, ``threshold``, ``min_cluster_size``, ``num_speakers`` (R1),
    ``centroid_weighting`` (``uniform`` | ``duration``) and ``assignment``
    (``nearest`` = pyannote 3.1 | ``hungarian`` = Key idea 3).
    """
    e, n_wk = embeddings.e, embeddings.n_wk
    weighting = config.get("centroid_weighting", "uniform")
    if weighting not in ahc.WEIGHTINGS:
        raise ValueError(f"centroid_weighting must be one of {ahc.WEIGHTINGS}, got {weighting!r}")

    train = ahc.training_mask(e, segmentation.b)
    if not train.any():  # nothing to cluster: every local speaker stays unassigned
        return SpeakerEmbeddings(
            e=e,
            n_wk=n_wk,
            pi_w=np.full(n_wk.shape, -1, dtype=np.int32),
            mu_c=np.zeros((0, e.shape[-1]), dtype=np.float32),
        )
    x = e[train]
    labels = ahc.agglomerate(
        x,
        threshold=float(config.get("threshold", 0.7045654963945799)),
        linkage_method=config.get("linkage", "centroid"),
        min_cluster_size=int(config.get("min_cluster_size", 12)),
        num_clusters=config.get("num_speakers"),
    )
    mu = ahc.centroids(x, labels, weights=n_wk[train] if weighting == "duration" else None)
    pi = ahc.assign(ahc.affinity(e, mu), train, config.get("assignment", "nearest"))
    return SpeakerEmbeddings(e=e, n_wk=n_wk, pi_w=pi, mu_c=mu.astype(np.float32))
