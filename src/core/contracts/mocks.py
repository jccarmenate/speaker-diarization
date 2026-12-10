"""Mock generation registry.

Each contract module registers a builder with ``@mock_builder(ContractClass)``. A builder receives a
:class:`MockContext` (plain numpy/python data: the sample audio, the oracle reference and the
intermediate outputs of pyannote 3.1) and returns an instance of its contract.

``scripts/make_mocks.py`` fills the context once (running pyannote) and calls every registered
builder, so **changing a contract = updating its builder + re-running the script**.
This module never imports torch or pyannote: contracts stay light.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import Contract

MockBuilder = Callable[["MockContext"], Contract]
MOCK_BUILDERS: dict[type[Contract], MockBuilder] = {}


def mock_builder(contract: type[Contract]) -> Callable[[MockBuilder], MockBuilder]:
    """Register the function that builds the mock of ``contract``."""

    def decorator(fn: MockBuilder) -> MockBuilder:
        MOCK_BUILDERS[contract] = fn
        return fn

    return decorator


@dataclass
class ReferenceSpeaker:
    """Oracle metadata of one reference speaker (from the corpus)."""

    label: str
    sex: str | None = None  # "female" | "male"
    age: float | None = None
    native_language: str | None = None


@dataclass
class MockContext:
    """Everything a mock builder may need, already computed (no models here)."""

    uri: str
    sample_rate: int
    waveform: np.ndarray  # (T,) float32, mono 16 kHz

    # Oracle reference
    reference_turns: list[tuple[float, float, str]]  # (start, end, speaker)
    reference_words: list[dict[str, Any]]  # {word, start, end, speaker}
    reference_speakers: list[ReferenceSpeaker]

    # pyannote 3.1 intermediate outputs (see scripts/make_mocks.py)
    seg_soft: np.ndarray  # (C, F, K) speaker marginals of the powerset output
    seg_hard: np.ndarray  # (C, F, K) binarized (most probable powerset class)
    window_starts: np.ndarray  # (C,)
    window_duration: float
    window_step: float
    frame_start: float
    frame_duration: float
    frame_step: float
    embeddings: np.ndarray  # (C, K, D), NaN for inactive local speakers
    n_wk: np.ndarray  # (C, K) frames of the mask used for each embedding
    hard_clusters: np.ndarray  # (C, K), -1 for inactive
    centroids: np.ndarray  # (N, D)
    turns: list[tuple[float, float, str]]  # pyannote diarization
    exclusive_turns: list[tuple[float, float, str]]  # pyannote diarization with K_f <= 1

    #: pyannote speaker label -> reference speaker label (optimal mapping), for oracle-based mocks
    label_to_reference: dict[str, str] = field(default_factory=dict)
