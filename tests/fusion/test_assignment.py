"""Unit tests of the word-speaker assignment rules (#11) on small synthetic cases."""

import pytest

from src.core.contracts import ExclusiveTurns, Turns, Word, Words
from src.fusion import assign_speakers


def words(*intervals):
    return Words("x", "es", [Word(f"w{i}", a, b) for i, (a, b) in enumerate(intervals)])


def speakers(result):
    return [w.speaker for w in result.words]


def test_max_intersection_design_example():
    # docs/fundamentals/07: "beta" 1.90-2.30, A ends at 2.20, B starts at 2.10 -> A (0.30 s vs 0.20 s)
    turns = Turns("x", [(0.0, 2.2, "A"), (2.1, 4.0, "B")])
    assert speakers(assign_speakers(words((1.9, 2.3)), turns, None, {})) == ["A"]


def test_word_in_a_gap_goes_to_nearest_turn():
    turns = Turns("x", [(0.0, 1.0, "A"), (2.0, 3.0, "B")])
    assert speakers(assign_speakers(words((1.1, 1.2), (1.8, 1.9)), turns, None, {})) == ["A", "B"]


def test_overlap_is_resolved_by_exclusive_turns():
    # A and B both cover the word completely (0.3 s each): a tie in max intersection
    turns = Turns("x", [(0.0, 3.0, "A"), (1.0, 1.6, "B")])
    w = words((1.2, 1.5))
    to_b = ExclusiveTurns("x", [(0.0, 1.0, "A"), (1.0, 1.6, "B"), (1.6, 3.0, "A")])
    to_a = ExclusiveTurns("x", [(0.0, 3.0, "A")])
    assert speakers(assign_speakers(w, turns, to_b, {"use_exclusive": True})) == ["B"]
    assert speakers(assign_speakers(w, turns, to_a, {"use_exclusive": True})) == ["A"]
    # exclusive turns off or missing: the turn centred closest to the word wins (B, centre 1.3)
    assert speakers(assign_speakers(w, turns, to_a, {"use_exclusive": False})) == ["B"]
    assert speakers(assign_speakers(w, turns, None, {"use_exclusive": True})) == ["B"]


def test_tie_in_exclusive_turns_is_broken_in_exclusive_turns():
    # A and B overlap the word; the exclusive turns split it 0.1 s / 0.1 s between C and D,
    # speakers with no normal turn there: the tie is broken among C and D (C's centre is closer)
    turns = Turns("x", [(0.0, 3.0, "A"), (1.0, 2.0, "B")])
    exclusive = ExclusiveTurns("x", [(0.5, 1.5, "C"), (1.5, 3.0, "D")])
    assert speakers(assign_speakers(words((1.4, 1.6)), turns, exclusive, {})) == ["C"]


def test_exclusive_turns_are_not_used_without_overlap():
    turns = Turns("x", [(0.0, 1.0, "A"), (1.0, 2.0, "B")])
    exclusive = ExclusiveTurns("x", [(0.0, 2.0, "B")])  # deliberately inconsistent
    assert speakers(assign_speakers(words((0.2, 0.4)), turns, exclusive, {})) == ["A"]


def test_zero_length_word_inside_a_turn():
    turns = Turns("x", [(0.0, 1.0, "A"), (1.0, 2.0, "B")])
    assert speakers(assign_speakers(words((1.5, 1.5)), turns, None, {})) == ["B"]


def test_tolerance_widens_words():
    turns = Turns("x", [(0.0, 0.9, "A"), (1.25, 1.3, "B")])
    # 1.00-1.20 touches neither turn: the nearest is B (0.05 s away; A is 0.10 s away) ...
    assert speakers(assign_speakers(words((1.0, 1.2)), turns, None, {})) == ["B"]
    # ... widened by 0.3 s (0.70-1.50) it overlaps A for 0.20 s and B for only 0.05 s
    assert speakers(assign_speakers(words((1.0, 1.2)), turns, None, {"tolerance_s": 0.3})) == ["A"]


def test_input_is_not_modified_and_other_fields_are_kept():
    w = Words("x", "es", [Word("Hola.", 0.1, 0.3, conf=0.8, interpolated=True)])
    result = assign_speakers(w, Turns("x", [(0.0, 1.0, "A")]), None, {})
    assert w.words[0].speaker is None
    assert result.words[0] == Word("Hola.", 0.1, 0.3, conf=0.8, interpolated=True, speaker="A")
    result.validate()


def test_no_turns_leaves_every_word_unassigned():
    assert speakers(assign_speakers(words((0.0, 1.0)), Turns("x", []), None, {})) == [None]


@pytest.mark.parametrize("config", [{"unknown": 1}, {"tolerance_s": -0.1}], ids=str)
def test_invalid_config_is_rejected(config):
    with pytest.raises(ValueError):
        assign_speakers(words((0.0, 1.0)), Turns("x", [(0.0, 1.0, "A")]), None, config)
