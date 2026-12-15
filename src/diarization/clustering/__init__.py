"""P2 — Embeddings and clustering (owner: MaureenSales). Issues #7, #8.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/diarization/clustering/) and the PR sample report call them.
"""

from __future__ import annotations

from src.core.contracts import Audio, Segmentation, SpeakerEmbeddings


def embed(audio: Audio, segmentation: Segmentation, config: dict) -> SpeakerEmbeddings:
    """Phase 2: clean-speech masks + WeSpeaker ResNet34 -> ``e`` and ``n_wk`` (issue #7).

    Returns embeddings without ``pi_w``/``mu_c``. ``config`` is the ``embeddings`` section.
    """
    raise NotImplementedError("P2 #7: embed")


def cluster(
    embeddings: SpeakerEmbeddings, segmentation: Segmentation, config: dict
) -> SpeakerEmbeddings:
    """Phase 3: centroid AHC + per-window Hungarian assignment -> ``pi_w`` and ``mu_c`` (issue #8).

    ``config`` is the ``clustering`` section of configs/pipeline.yaml.
    """
    raise NotImplementedError("P2 #8: cluster")
