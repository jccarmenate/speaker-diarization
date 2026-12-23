"""Fast tests of the script-style transcript (issue #11)."""

import pytest

from src.core.contracts import Identity, IdentityMap, Word, Words
from src.fusion import assign_speakers, script_transcript
from src.fusion.transcript import _clock, group_utterances


def words(*items):
    """``("hola", 0.0, 0.4, "A"), ...`` -> Words."""
    return Words("x", "es", [Word(w, s, e, speaker=spk) for w, s, e, spk in items])


def test_consecutive_words_of_one_speaker_are_one_utterance():
    result = group_utterances(
        words(
            ("Hola,", 0.0, 0.4, "A"),
            ("¿qué", 0.5, 0.7, "A"),
            ("tal?", 0.7, 1.0, "A"),
            ("Bien.", 1.2, 1.5, "B"),
            ("Vale.", 1.6, 1.9, "A"),
        )
    )
    assert [(u.speaker, u.start, u.end, u.text) for u in result] == [
        ("A", 0.0, 1.0, "Hola, ¿qué tal?"),
        ("B", 1.2, 1.5, "Bien."),
        ("A", 1.6, 1.9, "Vale."),
    ]


def test_utterance_ends_at_the_latest_word_end():
    # Sorted by start, but the first word ends after the second one.
    (utterance,) = group_utterances(words(("largo", 0.0, 2.0, "A"), ("corto", 0.5, 0.8, "A")))
    assert (utterance.start, utterance.end) == (0.0, 2.0)


def test_script_line_format():
    script = script_transcript(
        words(("Deberíamos", 12.44, 13.0, "SPEAKER_00"), ("lanzar.", 13.0, 15.06, "SPEAKER_00"))
    )
    assert script == '[00:12.4 → 00:15.1] SPEAKER_00: "Deberíamos lanzar."\n'


@pytest.mark.parametrize(
    ("seconds", "clock"),
    [
        (0.0, "00:00.0"),
        (9.96, "00:10.0"),
        (75.06, "01:15.1"),
        (3599.94, "59:59.9"),
        (3725.3, "1:02:05.3"),
    ],
)
def test_clock(seconds, clock):
    assert _clock(seconds) == clock


def test_identity_names_known_speakers_only():
    identity = IdentityMap(
        "x",
        0.5,
        {"SPEAKER_00": Identity("FEE013", 0.9), "SPEAKER_01": Identity(None, 0.2)},
    )
    script = script_transcript(
        words(("hola", 0.0, 0.5, "SPEAKER_00"), ("adiós", 1.0, 1.5, "SPEAKER_01")), identity
    )
    assert [line.split("]")[1].split(":")[0].strip() for line in script.splitlines()] == [
        "FEE013",
        "SPEAKER_01",
    ]


def test_words_without_speaker_are_unknown():
    assert (
        script_transcript(words(("hola", 0.0, 0.5, None)))
        == '[00:00.0 → 00:00.5] UNKNOWN: "hola"\n'
    )


def test_no_words_no_lines():
    assert group_utterances(words()) == []
    assert script_transcript(words()) == ""


def test_sample_transcript_keeps_every_word_in_order(sample, cfg):
    """On the AMI sample, after the fusion: no word is lost or reordered, and the speaker changes
    from one line to the next."""
    assigned = assign_speakers(sample.words, sample.turns, sample.exclusive_turns, cfg("fusion"))
    utterances = group_utterances(assigned)

    assert [w for u in utterances for w in u.words] == assigned.words
    assert all(a.speaker != b.speaker for a, b in zip(utterances, utterances[1:]))
    assert len(script_transcript(assigned, sample.identity).splitlines()) == len(utterances)
