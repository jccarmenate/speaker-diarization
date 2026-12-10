"""Interface contracts between blocks (see CONTRIBUTING.md §5).

Read inputs and write outputs **only** through these classes::

    from src.core.contracts import Segmentation, SpeakerEmbeddings

    seg = Segmentation.load("data/mocks/ami_sample")        # validates on load
    emb = SpeakerEmbeddings(e=..., n_wk=..., pi_w=..., mu_c=...)
    emb.save(out_dir)                                       # validates on save

| Contract            | File                  | Producer → consumers |
|---------------------|-----------------------|----------------------|
| Audio               | audio.wav             | P3 → all             |
| Segmentation        | segmentation.npz      | P1 → P2              |
| SpeakerEmbeddings   | embeddings.npz        | P2 → P1, P5          |
| Turns               | turns.rttm            | P1 → P3, P4, P6      |
| ExclusiveTurns      | turns_exclusive.rttm  | P1 → P4, P6          |
| ClusterScores       | cluster_scores.npz    | P1 → P4              |
| Words               | words.json            | P3 → P4              |
| Attributes          | attributes.json       | P5 → P6              |
| IdentityMap         | identity_map.json     | P5 → P4, P6          |
"""

from .attributes import Attributes, SpeakerAttributes
from .audio import SAMPLE_RATE, Audio
from .base import Contract, ContractError
from .embeddings import SpeakerEmbeddings
from .identity import Identity, IdentityMap
from .mocks import MOCK_BUILDERS, MockContext, ReferenceSpeaker
from .scores import ClusterScores
from .segmentation import Segmentation
from .turns import ExclusiveTurns, Turn, Turns
from .words import Word, Words

#: Every contract, in pipeline order. Contract tests and the mock generator iterate over this.
CONTRACTS: tuple[type[Contract], ...] = (
    Audio,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    ExclusiveTurns,
    ClusterScores,
    Words,
    Attributes,
    IdentityMap,
)

__all__ = [
    "CONTRACTS",
    "MOCK_BUILDERS",
    "SAMPLE_RATE",
    "Attributes",
    "Audio",
    "ClusterScores",
    "Contract",
    "ContractError",
    "ExclusiveTurns",
    "Identity",
    "IdentityMap",
    "MockContext",
    "ReferenceSpeaker",
    "Segmentation",
    "SpeakerAttributes",
    "SpeakerEmbeddings",
    "Turn",
    "Turns",
    "Word",
    "Words",
]
