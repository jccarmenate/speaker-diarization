"""CTC forced alignment with Viterbi (the WhisperX approach).

Whisper gives the text of a region but not reliable word times. A wav2vec 2.0 model fine-tuned
with CTC gives, for every frame t (20 ms) of the same audio, the log-probabilities log y[t, v] of
each character v of its vocabulary and of a *blank* ("no new character here"). Since the text is
already known, the word times come from the most probable way of laying its characters on the
frames.

CTC topology (Graves et al., 2006). The L tokens c_1..c_L are interleaved with blanks,
``states = (blank, c_1, blank, c_2, ..., blank, c_L, blank)``, S = 2L + 1 states. A path visits
one state per frame:

- it starts in state 0 (blank) or 1 (c_1) and ends in S-1 (blank) or S-2 (c_L);
- from state s it stays in s, moves to s+1, or jumps to s+2 skipping a blank, but only if that
  blank separates two *different* characters: "ll" needs a blank between both "l" (otherwise CTC
  would read a single "l"), so a path needs at least L + (number of repeated neighbours) frames.

Viterbi = dynamic programming over (frame, state)::

    delta[0, s] = log y[0, states[s]]                                      for s in {0, 1}
    delta[t, s] = log y[t, states[s]] + max(delta[t-1, s], delta[t-1, s-1], delta[t-1, s-2] *)

(* only where the skip is allowed), remembering which predecessor won in order to backtrack the
best path from the best final state. The frames the path spends in the state of c_k are the span
of that character, and its score is the mean posterior y[t, c_k] over them. A word takes the span
of its characters and the mean of their scores, as in WhisperX.

Written in numpy on purpose, to keep every step visible (torchaudio.functional.forced_align finds
the same path, but it is being deprecated). Times here are frame indices: turning them into
seconds belongs to the caller, which knows the frame rate of the model and the region offset.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

STAY, STEP, SKIP = 0, 1, 2  # backpointers: from s, s-1 or s-2


class AlignmentError(ValueError):
    """The text cannot be laid on the frames (too many characters for too few frames)."""


@dataclass(frozen=True)
class TokenSpan:
    """Frames ``[start, end)`` that the best path spends on one token, and its mean posterior."""

    token: int
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class WordAlignment:
    """A word as Whisper wrote it, with its frames ``[start, end)``; None if it was not aligned."""

    word: str
    start: int | None = None
    end: int | None = None
    score: float | None = None

    @property
    def aligned(self) -> bool:
        return self.start is not None


def ctc_viterbi(log_probs: np.ndarray, tokens: Sequence[int], blank: int = 0) -> np.ndarray:
    """Most probable CTC path of ``tokens`` through ``log_probs`` (frames x classes, log-softmax).

    Returns, for each frame, the index of its state in ``(blank, c_1, blank, ..., c_L, blank)``:
    odd states 2k + 1 are the token c_{k+1}, even states are blanks.
    """
    emissions = _check_emissions(log_probs)
    n_frames, n_classes = emissions.shape
    labels = np.asarray(tokens, dtype=np.int64).reshape(-1)
    if not 0 <= blank < n_classes:
        raise ValueError(f"blank {blank} is not a class of the {n_classes}-class emissions")
    if labels.size and (labels.min() < 0 or labels.max() >= n_classes):
        raise ValueError(f"tokens must be class ids in [0, {n_classes})")
    if np.any(labels == blank):
        raise ValueError("tokens cannot contain the blank")
    repeated = labels[1:] == labels[:-1]
    needed = labels.size + int(repeated.sum())
    if n_frames < max(needed, 1):
        raise AlignmentError(f"{labels.size} tokens need at least {needed} frames, got {n_frames}")

    states = np.full(2 * labels.size + 1, blank, dtype=np.int64)
    states[1::2] = labels
    n_states = states.size
    can_skip = np.zeros(n_states, dtype=bool)
    can_skip[3::2] = ~repeated  # c_k -> c_{k+1} without a blank, if they differ

    delta = np.full(n_states, -np.inf)
    delta[:2] = emissions[0, states[:2]]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    candidates = np.full((3, n_states), -np.inf)  # rows: STAY, STEP, SKIP
    columns = np.arange(n_states)
    for t in range(1, n_frames):
        candidates[STAY] = delta
        candidates[STEP, 1:] = delta[:-1]
        candidates[SKIP, 2:] = np.where(can_skip[2:], delta[:-2], -np.inf)
        back[t] = np.argmax(candidates, axis=0)
        delta = candidates[back[t], columns] + emissions[t, states]

    finals = [n_states - 1] if n_states == 1 else [n_states - 2, n_states - 1]
    state = max(finals, key=lambda s: delta[s])
    if not np.isfinite(delta[state]):
        raise AlignmentError("no path has a nonzero probability")
    path = np.empty(n_frames, dtype=np.int64)
    for t in range(n_frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])  # int(): int8 arithmetic would overflow past 127 states
    return path


def ctc_forced_align(
    log_probs: np.ndarray, tokens: Sequence[int], blank: int = 0
) -> list[TokenSpan]:
    """Frame span and score of every token on the best CTC path (see :func:`ctc_viterbi`)."""
    emissions = _check_emissions(log_probs)
    path = ctc_viterbi(emissions, tokens, blank)
    spans = []
    for k, token in enumerate(tokens):
        frames = np.flatnonzero(path == 2 * k + 1)  # never empty: a path cannot skip a token
        posterior = np.exp(emissions[frames, token])
        spans.append(
            TokenSpan(int(token), int(frames[0]), int(frames[-1]) + 1, float(posterior.mean()))
        )
    return spans


def char_token(char: str, vocabulary: Mapping[str, int]) -> int | None:
    """Token id of ``char``: as written, in lower or upper case, or without its accent ("é" ->
    "e") if the model does not know it. None if the vocabulary has no such character (digits,
    punctuation, symbols)."""
    char = char.replace("’", "'")  # typographic apostrophe
    base = unicodedata.normalize("NFKD", char)[0]
    for candidate in (char, char.lower(), char.upper(), base, base.lower(), base.upper()):
        if candidate in vocabulary:
            return vocabulary[candidate]
    return None


def align_words(
    log_probs: np.ndarray,
    words: Sequence[str],
    vocabulary: Mapping[str, int],
    blank: int,
    delimiter: str | None = "|",
) -> list[WordAlignment]:
    """Align Whisper's ``words`` (as written, with punctuation) to the emissions of one region.

    Each word keeps only the characters the CTC vocabulary knows (:func:`char_token`). A word left
    with none, such as "20" or "%", cannot be aligned: it comes back with ``start``, ``end`` and
    ``score`` None, to be interpolated later. Consecutive aligned words are separated by the word
    delimiter token (``"|"`` in wav2vec 2.0 vocabularies) when the vocabulary has one. If the
    emissions are too short for the text (e.g. a hallucination longer than the audio), no word is
    aligned.
    """
    delimiter_id = vocabulary.get(delimiter) if delimiter else None
    tokens: list[int] = []
    owners: list[int | None] = []  # word index of each token, None for delimiters
    for i, word in enumerate(words):
        ids = [char_token(c, vocabulary) for c in word]
        ids = [t for t in ids if t is not None and t != blank and t != delimiter_id]
        if not ids:
            continue
        if tokens and delimiter_id is not None:
            tokens.append(delimiter_id)
            owners.append(None)
        tokens += ids
        owners += [i] * len(ids)

    unaligned = [WordAlignment(word) for word in words]
    if not tokens:
        return unaligned
    try:
        spans = ctc_forced_align(log_probs, tokens, blank)
    except AlignmentError:
        return unaligned

    by_word: dict[int, list[TokenSpan]] = {}
    for owner, span in zip(owners, spans):
        if owner is not None:
            by_word.setdefault(owner, []).append(span)
    result = []
    for i, word in enumerate(words):
        chars = by_word.get(i)
        if chars:
            score = float(np.mean([c.score for c in chars]))
            result.append(WordAlignment(word, chars[0].start, chars[-1].end, score))
        else:
            result.append(unaligned[i])
    return result


def _check_emissions(log_probs: np.ndarray) -> np.ndarray:
    emissions = np.asarray(log_probs, dtype=np.float64)
    if emissions.ndim != 2 or 0 in emissions.shape:
        raise ValueError(
            f"log_probs must be a non-empty (frames, classes) array, got {emissions.shape}"
        )
    if np.isnan(emissions).any():
        raise ValueError("log_probs contain NaN")
    if not np.allclose(logsumexp(emissions, axis=1), 0.0, atol=1e-3):
        raise ValueError("log_probs must be log-softmax: the probabilities of a frame sum to 1")
    return emissions
