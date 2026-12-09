"""P1 — Segmentation and reconstruction (owner: Bazan49). Issues #4, #5, #6.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/diarization/segmentation/) and the PR sample report call them.
"""

from __future__ import annotations

from src.core.contracts import Audio, ExclusiveTurns, Segmentation, SpeakerEmbeddings, Turns


def segment(audio: Audio, config: dict) -> Segmentation:
    """Phase 1: sliding-window powerset segmentation -> ``s`` and ``b`` (issue #4).

    ``config`` is the ``segmentation`` section of configs/pipeline.yaml.
    """
    raise NotImplementedError("P1 #4: segment")


def reconstruct(
    segmentation: Segmentation,
    embeddings: SpeakerEmbeddings,
    config: dict,
    exclusive: bool = False,
) -> Turns | ExclusiveTurns:
    """Reconstruction: K_f, S(f, c), top-K_f clusters, turns (issue #5).

    Uses ``embeddings.pi_w``. With ``exclusive=True`` returns :class:`ExclusiveTurns` (K_f <= 1).
    ``config`` is the ``reconstruction`` section of configs/pipeline.yaml.
    """
    raise NotImplementedError("P1 #5: reconstruct")
