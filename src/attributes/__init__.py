"""P5 — Vocal attributes, A3 and speaker identity (owner: sebagonz106). Issues #13, #14, #25.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/attributes/) and the PR sample report call them.
"""

from __future__ import annotations

from src.core.contracts import Attributes, Audio, IdentityMap, SpeakerEmbeddings, Turns


def estimate_attributes(
    audio: Audio, turns: Turns, embeddings: SpeakerEmbeddings, config: dict
) -> Attributes:
    """Calibrated sex / age / accent distributions per speaker (issue #13).

    ``config`` is the ``attributes`` section of configs/pipeline.yaml.
    """
    raise NotImplementedError("P5 #13: estimate_attributes")


def match_identities(
    audio: Audio,
    turns: Turns,
    embeddings: SpeakerEmbeddings,
    enrollment: dict[str, Audio],
    config: dict,
) -> IdentityMap:
    """Map diarization labels to enrolled subjects ``{subject_id: enrollment audio}`` (issue #14).

    ``config`` is the ``identity`` section of configs/pipeline.yaml.
    """
    raise NotImplementedError("P5 #14: match_identities")
