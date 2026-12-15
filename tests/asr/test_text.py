"""Fast tests of the text normalisation and the WER (issue #10)."""

import pytest

from src.asr.text import WordErrors, normalize_words, word_error_rate, word_errors
from src.core.testing import word_error_rate as simple_wer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Okay, you wanna integrate", ["okay", "you", "wanna", "integrate"]),
        ("Use all the ones", ["use", "all", "the", "ones"]),
        ("programme T_V_ and videos", ["programme", "tv", "and", "videos"]),
        ("I don't think, 'cause it's", ["i", "don't", "think", "cause", "it's"]),
        ("on, off, volume up-and-down.", ["on", "off", "volume", "up", "and", "down"]),
        ("¿Sí? Él dijo: «sí»…", ["sí", "él", "dijo", "sí"]),
        ("next exit", ["next", "exit"]),
        ("¡¡!!", []),
    ],
)
def test_normalize_words(text, expected):
    assert normalize_words(text) == expected


def test_fillers_are_removed_per_language():
    text = "So uh. Mm-hmm. that um basically, Mm."
    assert normalize_words(text, "en") == ["so", "that", "basically"]
    # without a language there is no filler list: "mm-hmm" is split like any hyphenated word
    assert normalize_words(text) == ["so", "uh", "mm", "hmm", "that", "um", "basically", "mm"]
    assert normalize_words("eh bueno ehm vale", "es") == ["bueno", "vale"]


def test_accents_are_kept():
    assert normalize_words("si sí") == ["si", "sí"]


def test_word_errors_counts_each_kind():
    ref = "the cat sat on the mat".split()
    assert word_errors(ref, ref) == WordErrors(0, 0, 0, 6)
    assert word_errors(ref, "the dog sat on the mat".split()) == WordErrors(1, 0, 0, 6)
    assert word_errors(ref, "the cat on the mat".split()) == WordErrors(0, 1, 0, 6)
    assert word_errors(ref, "the cat sat on the red mat".split()) == WordErrors(0, 0, 1, 6)


def test_substitution_preferred_on_ties():
    # "a b" -> "b c": 2 errors either way (2 S, or delete "a" + insert "c"); report substitutions
    assert word_errors(["a", "b"], ["b", "c"]) == WordErrors(2, 0, 0, 2)


def test_wer_can_exceed_one_and_handles_empty_texts():
    assert word_errors(["a"], ["b", "c", "d"]).wer == 3.0
    assert word_errors([], []).wer == 0.0
    assert word_errors([], ["a"]).wer == 1.0
    assert word_errors(["a", "b"], []).wer == 1.0


def test_corpus_wer_adds_counts_not_rates():
    total = WordErrors(1, 0, 0, 10) + WordErrors(0, 1, 1, 2)
    assert total == WordErrors(1, 1, 1, 12)
    assert total.wer == pytest.approx(3 / 12)  # not the mean of 0.1 and 1.0


def test_word_error_rate_normalises_both_texts():
    errors = word_error_rate("Okay, Mm-hmm. Use T_V_ uh.", "okay use TV", language="en")
    assert errors == WordErrors(0, 0, 0, 3)


def test_agrees_with_the_shared_simple_wer(sample):
    """Without fillers, our WER equals the one of src.core.testing used by the golden tests."""
    ref = sample.reference_words.text()
    hyp = " ".join(ref.split()[5:-5])  # drop words at both ends
    assert word_error_rate(ref, hyp).wer == pytest.approx(simple_wer(ref, hyp))
