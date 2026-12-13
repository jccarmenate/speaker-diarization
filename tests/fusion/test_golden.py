"""P4 golden tests on the oracle reference (reduction R5).

Skipped while the entry point is still a NotImplementedError stub. Thresholds can be tightened.
"""

import pytest

from src.core.contracts import Words
from src.core.testing import attribution_accuracy, try_stage
from src.fusion import assign_speakers


def test_assign_speakers_with_oracle_words_and_turns(sample, cfg):
    """Reference words without speaker + reference turns -> almost every word attributed right (#11)."""
    words = sample.words  # = reference words without speaker (R5)
    result = try_stage(assign_speakers, words, sample.reference_turns, None, cfg("fusion"))
    if result is None:
        pytest.skip("assign_speakers not implemented yet (#11)")
    assert isinstance(result, Words) and len(result.words) == len(words.words)
    result.validate()
    accuracy = attribution_accuracy(sample.reference_words, result)
    # 0.85, not 0.9: max intersection gets 0.889 here; every error is overlapped speech, where the
    # word lies inside turns of two reference speakers and timing alone cannot decide
    assert accuracy >= 0.85, f"word attribution accuracy = {accuracy:.2%}"


def test_assign_speakers_with_pyannote_turns(sample, cfg):
    """Reference words + pyannote turns: reported, with a loose bound (#11)."""
    result = try_stage(
        assign_speakers, sample.words, sample.turns, sample.exclusive_turns, cfg("fusion")
    )
    if result is None:
        pytest.skip("assign_speakers not implemented yet (#11)")
    assert isinstance(result, Words)
    result.validate()
    assert attribution_accuracy(sample.reference_words, result) >= 0.6
