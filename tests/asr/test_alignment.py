"""Fast tests of the CTC forced alignment: synthetic emissions, no model needed."""

import itertools

import numpy as np
import pytest
from scipy.special import log_softmax

from src.asr.alignment import (
    AlignmentError,
    TokenSpan,
    WordAlignment,
    align_words,
    char_token,
    ctc_forced_align,
    ctc_viterbi,
)

BLANK, A, B, C = 0, 1, 2, 3


def emissions(labels, n_classes=4, p=0.9):
    """Log-posteriors where frame t gives probability ``p`` to ``labels[t]`` and shares the rest."""
    probs = np.full((len(labels), n_classes), (1 - p) / (n_classes - 1))
    probs[np.arange(len(labels)), labels] = p
    return np.log(probs)


def random_emissions(n_frames, n_classes, seed):
    return log_softmax(np.random.default_rng(seed).normal(size=(n_frames, n_classes)), axis=1)


def states_of(tokens, blank=BLANK):
    states = [blank] * (2 * len(tokens) + 1)
    states[1::2] = tokens
    return states


def is_valid_path(path, tokens):
    """CTC rules: start in 0/1, end in the last token or last blank, steps of 0, 1 or a 2-skip
    over a blank between different tokens."""
    states = states_of(tokens)
    if path[0] > 1 or path[-1] < len(states) - 2:
        return False
    for s, s_next in zip(path, path[1:]):
        jump = s_next - s
        if jump == 2 and states[s_next] != BLANK and states[s_next] != states[s_next - 2]:
            continue
        if jump not in (0, 1):
            return False
    return True


def path_score(log_probs, path, tokens):
    states = states_of(tokens)
    return sum(log_probs[t, states[s]] for t, s in enumerate(path))


def test_spans_follow_the_emissions():
    log_probs = emissions([BLANK, A, A, BLANK, B, BLANK])
    spans = ctc_forced_align(log_probs, [A, B])
    assert spans == [
        TokenSpan(A, 1, 3, pytest.approx(0.9)),
        TokenSpan(B, 4, 5, pytest.approx(0.9)),
    ]


def test_score_is_the_mean_posterior_of_the_span():
    log_probs = emissions([A, A, BLANK])
    log_probs[1] = np.log([0.3, 0.5, 0.1, 0.1])  # second frame of "a": posterior 0.5
    (span,) = ctc_forced_align(log_probs, [A])
    assert (span.start, span.end) == (0, 2)
    assert span.score == pytest.approx((0.9 + 0.5) / 2)


def test_repeated_tokens_need_a_blank_between_them():
    spans = ctc_forced_align(emissions([A, BLANK, A]), [A, A])
    assert [(s.start, s.end) for s in spans] == [(0, 1), (2, 3)]
    assert ctc_forced_align(emissions([A, B]), [A, B])  # different tokens: 2 frames suffice
    with pytest.raises(AlignmentError, match="at least 3 frames"):
        ctc_forced_align(emissions([A, A]), [A, A])


def test_long_text():
    """Hundreds of states, as in a 30 s region (indices beyond the int8 backpointers)."""
    tokens = [A, B, C] * 100
    labels = [label for token in tokens for label in (BLANK, token)]
    spans = ctc_forced_align(emissions(labels), tokens)
    assert [(s.start, s.end) for s in spans] == [(2 * k + 1, 2 * k + 2) for k in range(300)]


def test_no_tokens_is_all_blank():
    assert ctc_viterbi(emissions([BLANK, BLANK]), []).tolist() == [0, 0]
    assert ctc_forced_align(emissions([BLANK]), []) == []


@pytest.mark.parametrize("tokens", [[A], [A, B], [A, A], [A, B, A], [B, B, C]])
@pytest.mark.parametrize("seed", range(3))
def test_viterbi_finds_the_best_valid_path(tokens, seed):
    """Brute force: try every state sequence on 5 frames, keep the valid ones, compare."""
    n_frames = 5
    log_probs = random_emissions(n_frames, 4, seed)
    path = ctc_viterbi(log_probs, tokens).tolist()
    assert is_valid_path(path, tokens)
    n_states = 2 * len(tokens) + 1
    best = max(
        path_score(log_probs, candidate, tokens)
        for candidate in itertools.product(range(n_states), repeat=n_frames)
        if is_valid_path(candidate, tokens)
    )
    assert path_score(log_probs, path, tokens) == pytest.approx(best)


def test_matches_torchaudio_forced_align():
    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torchaudio.functional")
    if not hasattr(functional, "forced_align"):
        pytest.skip("this torchaudio has no forced_align")
    tokens = [A, B, B, C, A]
    log_probs = random_emissions(40, 4, seed=7).astype(np.float32)
    labels, _ = functional.forced_align(
        torch.from_numpy(log_probs[None]), torch.tensor([tokens], dtype=torch.int32), blank=BLANK
    )
    theirs = log_probs[np.arange(40), labels[0].numpy()].sum()
    ours = path_score(log_probs, ctc_viterbi(log_probs, tokens).tolist(), tokens)
    assert ours == pytest.approx(theirs, abs=1e-3)


@pytest.mark.parametrize(
    ("tokens", "blank", "log_probs", "match"),
    [
        ([A, BLANK], BLANK, emissions([A, A, A]), "blank"),
        ([A, 9], BLANK, emissions([A, A, A]), "class ids"),
        ([A], 9, emissions([A, A]), "blank 9"),
        ([A], BLANK, np.zeros((3, 4)), "log-softmax"),
        ([A], BLANK, np.zeros(4), "frames, classes"),
        ([A], BLANK, np.full((2, 4), np.nan), "NaN"),
    ],
)
def test_invalid_inputs(tokens, blank, log_probs, match):
    with pytest.raises(ValueError, match=match):
        ctc_viterbi(log_probs, tokens, blank)


VOCAB = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4, "'": 5, "e": 6}


def test_char_token():
    assert char_token("a", VOCAB) == 2
    assert char_token("A", VOCAB) == 2  # case
    assert char_token("É", VOCAB) == 6  # accent the model does not know
    assert char_token("’", VOCAB) == 5  # typographic apostrophe
    assert char_token("7", VOCAB) is None
    assert char_token(",", VOCAB) is None


def test_align_words_keeps_text_and_skips_what_the_model_cannot_read():
    # tokens: a b | c ' e   (the "|" separates the two aligned words; "20" has no known char)
    labels = [0, 2, 3, 0, 1, 4, 5, 6, 6, 0]
    words = align_words(emissions(labels, n_classes=7), ["Ab,", "20", "c'é."], VOCAB, blank=0)
    assert [w.word for w in words] == ["Ab,", "20", "c'é."]
    assert (words[0].start, words[0].end) == (1, 3)
    assert words[1] == WordAlignment("20")
    assert not words[1].aligned
    assert (words[2].start, words[2].end) == (5, 9)
    assert words[2].score == pytest.approx(0.9)


def test_align_words_without_delimiter():
    vocab = {k: v for k, v in VOCAB.items() if k != "|"}
    words = align_words(emissions([2, 0, 3], n_classes=7), ["a", "b"], vocab, blank=0)
    assert [(w.start, w.end) for w in words] == [(0, 1), (2, 3)]


def test_align_words_gives_up_when_the_text_does_not_fit():
    words = align_words(emissions([2, 3], n_classes=7), ["abc", "cab"], VOCAB, blank=0)
    assert not any(w.aligned for w in words)


def test_align_words_with_nothing_to_align():
    assert align_words(emissions([0], n_classes=7), [], VOCAB, blank=0) == []
    words = align_words(emissions([0], n_classes=7), ["42", "%"], VOCAB, blank=0)
    assert words == [WordAlignment("42"), WordAlignment("%")]
