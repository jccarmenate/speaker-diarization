"""Helpers for golden tests and the PR sample report (numpy only, no models).

The official metrics suite is P6's (issue #16). These are small, dependency-free versions used to
check every block against pyannote 3.1 / the oracle reference on the committed sample.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import ROOT
from .contracts import (
    Attributes,
    Audio,
    ClusterScores,
    ExclusiveTurns,
    IdentityMap,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    Words,
)

SAMPLE_DIR = ROOT / "data" / "mocks" / "ami_sample"
R = TypeVar("R")


# ----------------------------------------------------------------------------- sample


@dataclass
class Sample:
    """The committed sample: mocks (pyannote 3.1 / oracle) + oracle reference."""

    audio: Audio
    segmentation: Segmentation
    embeddings: SpeakerEmbeddings
    turns: Turns
    exclusive_turns: ExclusiveTurns
    cluster_scores: ClusterScores
    words: Words
    attributes: Attributes
    identity: IdentityMap
    reference_turns: Turns
    reference_words: Words


def load_sample(path: str | Path = SAMPLE_DIR) -> Sample:
    path = Path(path)
    return Sample(
        audio=Audio.load(path),
        segmentation=Segmentation.load(path),
        embeddings=SpeakerEmbeddings.load(path),
        turns=Turns.load(path),
        exclusive_turns=ExclusiveTurns.load(path),
        cluster_scores=ClusterScores.load(path),
        words=Words.load(path),
        attributes=Attributes.load(path),
        identity=IdentityMap.load(path),
        reference_turns=Turns.load(path / "reference"),
        reference_words=Words.load(path / "reference"),
    )


def try_stage(fn: Callable[..., R], *args: Any, **kwargs: Any) -> R | None:
    """Run a block entry point; ``None`` if it is still a ``NotImplementedError`` stub."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        return None


# ----------------------------------------------------------------------------- diarization


def _activity(turns: Turns, speakers: list[str], n: int, step: float) -> np.ndarray:
    act = np.zeros((len(speakers), n), dtype=bool)
    for t in turns.turns:
        act[speakers.index(t.speaker), int(round(t.start / step)) : int(round(t.end / step))] = True
    return act


def diarization_error(reference: Turns, hypothesis: Turns, step: float = 0.01) -> dict[str, float]:
    """Frame-based DER without collar, overlap included, optimal speaker mapping.

    Returns ``{"der", "false_alarm", "miss", "confusion"}`` as fractions of reference speech.
    """
    end = max([t.end for t in reference.turns + hypothesis.turns] + [0.0])
    n = int(round(end / step)) + 1
    ref_spk, hyp_spk = reference.speakers, hypothesis.speakers
    ref = _activity(reference, ref_spk, n, step)
    hyp = _activity(hypothesis, hyp_spk, n, step)
    n_ref, n_hyp = ref.sum(0), hyp.sum(0)
    total = n_ref.sum()
    if total == 0:
        return {"der": float(n_hyp.sum() > 0), "false_alarm": 0.0, "miss": 0.0, "confusion": 0.0}
    overlap = ref.astype(np.int64) @ hyp.T.astype(np.int64)
    rows, cols = linear_sum_assignment(-overlap) if overlap.size else ([], [])
    correct = overlap[rows, cols].sum() if len(rows) else 0
    miss = np.maximum(n_ref - n_hyp, 0).sum()
    fa = np.maximum(n_hyp - n_ref, 0).sum()
    conf = np.minimum(n_ref, n_hyp).sum() - correct
    return {
        "der": float((miss + fa + conf) / total),
        "false_alarm": float(fa / total),
        "miss": float(miss / total),
        "confusion": float(conf / total),
    }


def partition_agreement(predicted: np.ndarray, expected: np.ndarray) -> float:
    """Fraction of active local speakers (``expected >= 0``) whose cluster matches, up to relabelling."""
    mask = expected >= 0
    if not mask.any():
        return 1.0
    p, e = predicted[mask], expected[mask]
    p_ids, e_ids = np.unique(p[p >= 0]), np.unique(e)
    if len(p_ids) == 0:
        return 0.0
    table = np.array([[np.sum((p == i) & (e == j)) for j in e_ids] for i in p_ids])
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / mask.sum())


# ----------------------------------------------------------------------------- words


def attribution_accuracy(reference: Words, hypothesis: Words) -> float:
    """Fraction of words given the right speaker (same word list, optimal label mapping)."""
    if len(reference.words) != len(hypothesis.words):
        raise ValueError("attribution_accuracy needs the same word sequence in both")
    ref = [w.speaker for w in reference.words]
    hyp = [w.speaker for w in hypothesis.words]
    r_ids, h_ids = sorted(set(ref) - {None}), sorted(set(hyp) - {None})
    if not ref or not h_ids:
        return 0.0
    table = np.array(
        [[sum(a == r and b == h for a, b in zip(ref, hyp)) for h in h_ids] for r in r_ids]
    )
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / len(ref))


def normalize_text(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER on normalised text (lower case, no punctuation)."""
    r, h = normalize_text(reference), normalize_text(hypothesis)
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return float(d[len(h)] / max(len(r), 1))
