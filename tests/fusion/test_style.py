"""Fast tests of the speech style and fluency features (issue #11)."""

import pytest

from src.core.contracts import Turns, Word, Words
from src.fusion import assign_speakers, speech_style

CFG = {"min_pause_s": 0.25, "min_rate_utterance_s": 1.0}


def words(*items):
    """``(start, end, speaker), ...`` -> Words."""
    return Words(
        "x", "es", [Word(f"w{i}", s, e, speaker=spk) for i, (s, e, spk) in enumerate(items)]
    )


def test_speaking_time_share_and_turns():
    turns = Turns("x", [(0, 2, "A"), (1, 3, "A"), (4, 5, "B")])  # A's turns overlap: 3 s, not 4
    style = speech_style(words(), turns, CFG)

    assert style["A"].speaking_time_s == pytest.approx(3.0)
    assert style["A"].speaking_share == pytest.approx(0.75)
    assert (style["A"].turns, style["A"].mean_turn_s) == (2, pytest.approx(1.5))
    assert style["B"].speaking_share == pytest.approx(0.25)


def test_interruption_takes_the_floor_backchannel_does_not():
    turns = Turns(
        "x",
        [
            (0, 5, "A"),
            (2, 3, "B"),  # starts and ends inside A's turn: backchannel
            (4, 7, "C"),  # starts inside A's turn and A stops first: interruption
            (8, 9, "A"),
            (8, 9.5, "B"),  # same start as A: nobody was talking yet
        ],
    )
    style = speech_style(words(), turns, CFG)

    assert {s: style[s].interruptions for s in "ABC"} == {"A": 0, "B": 0, "C": 1}


def test_words_per_minute_and_pauses_within_utterances():
    assigned = words(
        (0.0, 0.5, "A"),
        (0.6, 1.0, "A"),  # 0.1 s gap: no pause
        (1.5, 2.0, "A"),  # 0.5 s gap: pause
        (2.1, 2.5, "B"),
        (3.0, 3.25, "A"),  # new utterance: the 1 s since A's last word is not a pause
        (3.5, 3.6, "A"),  # 0.25 s gap: pause (threshold included)
    )
    style = speech_style(assigned, Turns("x", []), {**CFG, "min_rate_utterance_s": 0})["A"]

    assert style.words == 5
    assert style.words_per_minute == pytest.approx(60 * 5 / (2.0 + 0.6))
    assert (style.pauses, style.mean_pause_s) == (2, pytest.approx(0.375))


def test_short_utterances_do_not_inflate_the_speech_rate():
    assigned = words(
        (0.0, 0.5, "A"),
        (0.5, 1.0, "A"),
        (1.0, 2.0, "A"),  # 3 words in 2 s: 90 wpm
        (2.0, 2.8, "B"),
        (3.0, 3.2, "A"),  # a lone "Yeah": 1 word in 0.2 s would be 300 wpm
        (3.2, 3.9, "B"),
    )
    style = speech_style(assigned, Turns("x", []), CFG)

    assert style["A"].words == 4  # still counted as a word
    assert style["A"].words_per_minute == pytest.approx(60 * 3 / 2.0)
    assert style["B"].words_per_minute is None  # only utterances shorter than 1 s
    with_all = speech_style(assigned, Turns("x", []), {**CFG, "min_rate_utterance_s": 0})
    assert with_all["A"].words_per_minute == pytest.approx(60 * 4 / 2.2)


def test_missing_data_gives_none_not_zero_division():
    style = speech_style(words((0.0, 0.5, "B")), Turns("x", [(0, 1, "A")]), CFG)

    assert (style["A"].words, style["A"].words_per_minute, style["A"].mean_pause_s) == (
        0,
        None,
        None,
    )
    assert (style["B"].turns, style["B"].mean_turn_s, style["B"].speaking_share) == (0, None, 0.0)


def test_words_without_speaker_are_ignored():
    assert speech_style(words((0.0, 0.5, None)), Turns("x", []), CFG) == {}


def test_invalid_min_pause_is_rejected():
    with pytest.raises(ValueError):
        speech_style(words(), Turns("x", []), {"min_pause_s": 0})
    with pytest.raises(ValueError):
        speech_style(words(), Turns("x", []), {"min_rate_utterance_s": -1})


def test_sample_style_is_consistent(sample, cfg):
    """On the AMI sample, after the fusion: every speaker is described, shares add up to 1 and
    every assigned word is counted once."""
    assigned = assign_speakers(sample.words, sample.turns, sample.exclusive_turns, cfg("fusion"))
    style = speech_style(assigned, sample.turns, cfg("fusion"))

    assert sorted(style) == sample.turns.speakers
    assert sum(s.speaking_share for s in style.values()) == pytest.approx(1.0)
    assert sum(s.words for s in style.values()) == len(assigned.words)
    assert all(s.words_per_minute is None or 0 < s.words_per_minute < 400 for s in style.values())
