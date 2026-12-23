"""Official metrics suite (design doc §4, §7.1 eqs. 9, 10, 13, 14).

One function per metric, reading the standard contracts (``Turns``, ``Words``) or plain arrays.
Everything is numpy/scipy only so it runs in the light CI install; ``tcpwer`` is the one metric
delegated to MeetEval (``pip install -e ".[evaluation]"``). ``tests/evaluation`` checks the
native versions against pyannote.metrics, jiwer and MeetEval when those are installed.

Conventions: DER/JER without collar and with overlapped speech scored; WER family on text
normalised by :func:`normalize`; rates are fractions (not percentages).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.contracts import Turns, Words

# ----------------------------------------------------------------------------- diarization

DIARIZATION_COMPONENTS = ("total", "correct", "false_alarm", "miss", "confusion")


def _speaker_activity(turns: Turns, bounds: np.ndarray) -> np.ndarray:
    """(speaker, elementary segment) activity matrix, speakers in ``turns.speakers`` order."""
    speakers = turns.speakers
    act = np.zeros((len(speakers), len(bounds) - 1), dtype=bool)
    for t in turns.turns:
        i, j = np.searchsorted(bounds, [t.start, t.end])
        act[speakers.index(t.speaker), i:j] = True
    return act


def diarization_error(reference: Turns, hypothesis: Turns) -> dict[str, float]:
    """DER and JER of one recording: no collar, overlap scored, optimal 1-to-1 speaker mapping.

    Exact (segment-based, not framed), as ``pyannote.metrics``. Returns the components in seconds
    (``total`` = reference speech, counted once per active speaker) plus ``der``, ``jer`` and
    ``speakers`` (number of reference speakers, the weight of ``jer`` in :func:`aggregate`).
    """
    bounds = np.unique([b for t in reference.turns + hypothesis.turns for b in (t.start, t.end)])
    if len(bounds) < 2:
        bounds = np.array([0.0, 0.0])
    dur = np.diff(bounds)
    ref = _speaker_activity(reference, bounds)
    hyp = _speaker_activity(hypothesis, bounds)
    overlap = (ref * dur) @ hyp.T.astype(float)  # seconds both speakers are active
    rows, cols = linear_sum_assignment(overlap, maximize=True)

    n_ref, n_hyp = ref.sum(0), hyp.sum(0)
    matched = (ref[rows] & hyp[cols]).sum(0)  # mapped pairs active in each segment
    total = float(n_ref @ dur)
    correct = float(matched @ dur)
    miss = float(np.maximum(n_ref - n_hyp, 0) @ dur)
    fa = float(np.maximum(n_hyp - n_ref, 0) @ dur)
    confusion = float((np.minimum(n_ref, n_hyp) - matched) @ dur)  # per segment: exact 0 if none

    # JER: 1 - |ref_k ∩ hyp_map(k)| / |ref_k ∪ hyp_map(k)|, mean over reference speakers.
    ref_time, hyp_time = ref @ dur, hyp @ dur
    jaccard = np.zeros(len(ref))
    union = ref_time[rows] + hyp_time[cols] - overlap[rows, cols]
    jaccard[rows] = np.divide(overlap[rows, cols], union, out=np.zeros(len(rows)), where=union > 0)
    jer = float(np.mean(1 - jaccard)) if len(ref) else 0.0

    return {
        "total": total,
        "correct": correct,
        "false_alarm": fa,
        "miss": miss,
        "confusion": confusion,
        "der": (fa + miss + confusion) / total if total else float(fa > 0),
        "jer": jer,
        "speakers": len(ref),
    }


def aggregate(results: Iterable[dict[str, float]]) -> dict[str, float]:
    """Corpus-level DER/JER from :func:`diarization_error` results (time-weighted, as pyannote).

    DER sums the components over recordings; JER averages over all reference speakers.
    """
    results = list(results)
    out = {k: float(sum(r[k] for r in results)) for k in DIARIZATION_COMPONENTS}
    errors = out["false_alarm"] + out["miss"] + out["confusion"]
    out["der"] = errors / out["total"] if out["total"] else float(errors > 0)
    speakers = sum(r["speakers"] for r in results)
    out["jer"] = sum(r["jer"] * r["speakers"] for r in results) / speakers if speakers else 0.0
    out["speakers"] = speakers
    for k in ("false_alarm", "miss", "confusion"):
        out[f"{k}_rate"] = out[k] / out["total"] if out["total"] else 0.0
    return out


def speaker_count_error(reference: Sequence[int], hypothesis: Sequence[int]) -> dict[str, float]:
    """Speaker-count accuracy (share of recordings with K̂ = K) and MAE |K̂ - K|."""
    k, k_hat = np.asarray(reference), np.asarray(hypothesis)
    return {"accuracy": float(np.mean(k == k_hat)), "mae": float(np.mean(np.abs(k - k_hat)))}


# ----------------------------------------------------------------------------- words

Token = tuple[str, str | None]  # (normalised word, speaker)


def normalize(text: str) -> list[str]:
    """Lower case, punctuation removed (apostrophes kept), split on whitespace."""
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def _tokens(words: Words | str) -> list[Token]:
    if isinstance(words, str):
        return [(w, None) for w in normalize(words)]
    return [(t, w.speaker) for w in words.words for t in normalize(w.word)]


def _distance(r: Sequence[str], h: Sequence[str]) -> int:
    """Levenshtein distance, one numpy row at a time (memory O(len(h)))."""
    if not r or not h:
        return len(r) + len(h)
    h_arr, idx = np.array(h, dtype=object), np.arange(len(h) + 1)
    d = idx.copy()
    for i, word in enumerate(r, 1):
        sub = d[:-1] + (h_arr != word)
        best = np.concatenate([[i], np.minimum(d[1:] + 1, sub)])
        d = np.minimum.accumulate(best - idx) + idx  # insertions: d[j] = min(best[j], d[j-1] + 1)
    return int(d[-1])


def _alignment(r: Sequence[str], h: Sequence[str]) -> list[tuple[int, int]]:
    """Index pairs aligned as correct or substitution by a minimum-edit alignment."""
    # shortcut: full DP table is O(len(r)·len(h)) memory (≈150 MB for 6k words); fine for one
    # meeting, switch to jiwer's alignment if WDER is ever needed on longer sessions.
    n, m = len(r), len(h)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    h_arr, idx = np.array(h, dtype=object), np.arange(m + 1)
    for i in range(1, n + 1):
        sub = d[i - 1, :-1] + (h_arr != r[i - 1])
        best = np.concatenate([[i], np.minimum(d[i - 1, 1:] + 1, sub)])
        d[i] = np.minimum.accumulate(best - idx) + idx
    pairs, i, j = [], n, m
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def wer(reference: Words | str, hypothesis: Words | str) -> float:
    """Word error rate on normalised text (speakers ignored)."""
    r = [w for w, _ in _tokens(reference)]
    h = [w for w, _ in _tokens(hypothesis)]
    return _distance(r, h) / max(len(r), 1)


def wder(reference: Words, hypothesis: Words) -> float:
    """Word diarization error rate (Shafey et al., 2019).

    Share of aligned words (correct + substituted) whose hypothesis speaker is wrong, after the
    optimal 1-to-1 mapping between hypothesis and reference speakers. Unattributed hypothesis
    words (``speaker=None``) always count as wrong.
    """
    r, h = _tokens(reference), _tokens(hypothesis)
    pairs = _alignment([w for w, _ in r], [w for w, _ in h])
    if not pairs:
        return 0.0
    ref_spk = sorted({r[i][1] for i, _ in pairs}, key=str)
    hyp_spk = sorted({h[j][1] for _, j in pairs if h[j][1] is not None}, key=str)
    counts = np.zeros((len(ref_spk), len(hyp_spk)))
    for i, j in pairs:
        if h[j][1] is not None:
            counts[ref_spk.index(r[i][1]), hyp_spk.index(h[j][1])] += 1
    rows, cols = linear_sum_assignment(counts, maximize=True)
    return float(1 - counts[rows, cols].sum() / len(pairs))


def _by_speaker(tokens: list[Token]) -> list[list[str]]:
    streams: dict[str | None, list[str]] = {}
    for word, spk in tokens:
        streams.setdefault(spk, []).append(word)
    return list(streams.values())


def cpwer(reference: Words, hypothesis: Words) -> float:
    """Concatenated minimum-permutation WER (CHiME-6): per-speaker streams, best 1-to-1 pairing.

    Unpaired reference streams count as deletions and unpaired hypothesis streams as
    insertions, as in MeetEval.
    """
    ref, hyp = _by_speaker(_tokens(reference)), _by_speaker(_tokens(hypothesis))
    n_ref = sum(map(len, ref))
    # Pad to a square matrix with empty streams so unmatched speakers cost their length.
    k = max(len(ref), len(hyp))
    ref += [[]] * (k - len(ref))
    hyp += [[]] * (k - len(hyp))
    cost = np.array([[_distance(a, b) for b in hyp] for a in ref])
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum() / max(n_ref, 1))


def tcpwer(reference: Words, hypothesis: Words, collar: float = 5.0) -> float:
    """Time-constrained cpWER (MeetEval): a word only matches within ``collar`` seconds."""
    from meeteval.io import SegLST  # optional: evaluation extra
    from meeteval.wer import tcpwer as _tcpwer

    def seglst(words: Words) -> SegLST:
        return SegLST(
            [
                {
                    "session_id": words.uri,
                    "speaker": str(w.speaker),
                    "start_time": w.start,
                    "end_time": w.end,
                    "words": token,
                }
                for w in words.words
                for token in normalize(w.word)
            ]
        )

    result = _tcpwer(reference=seglst(reference), hypothesis=seglst(hypothesis), collar=collar)
    return float(result[reference.uri].error_rate)


# ----------------------------------------------------------------------------- attributes


def uar(y_true: Sequence, y_pred: Sequence) -> float:
    """Unweighted average recall: mean recall over the classes present in ``y_true``."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Mean F1 over every class seen in ``y_true`` or ``y_pred`` (sklearn's ``average='macro'``)."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for c in np.union1d(t, p):
        tp = np.sum((t == c) & (p == c))
        denom = np.sum(t == c) + np.sum(p == c)
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error (age in years)."""
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def ece(y_true: Sequence[int], probs: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-1 class (Guo et al., 2017), equal-width bins.

    ``probs`` is (n, classes); ``y_true`` holds class indices.
    """
    probs = np.asarray(probs, float)
    conf, pred = probs.max(1), probs.argmax(1)
    hit = pred == np.asarray(y_true)
    which = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    return float(
        sum(
            np.mean(which == b) * abs(hit[which == b].mean() - conf[which == b].mean())
            for b in np.unique(which)
        )
    )


# ----------------------------------------------------------------------------- cost


def rtf(processing_seconds: float, audio_seconds: float) -> float:
    """Real-time factor: processing time / audio duration (< 1 is faster than real time)."""
    return processing_seconds / audio_seconds
