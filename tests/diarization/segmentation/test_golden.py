"""P1 golden tests: compare against pyannote 3.1 on the committed sample.

Skipped while the entry point is still a NotImplementedError stub. Thresholds can be tightened.
"""

import numpy as np
import pytest

from src.core.contracts import ExclusiveTurns, Segmentation, Turns
from src.core.testing import diarization_error, try_stage
from src.diarization.segmentation import reconstruct, segment


def test_reconstruct_matches_pyannote(sample, cfg):
    """Given pyannote's segmentation and clusters, the turns must match pyannote's (#5)."""
    turns = try_stage(reconstruct, sample.segmentation, sample.embeddings, cfg("reconstruction"))
    if turns is None:
        pytest.skip("reconstruct not implemented yet (#5)")
    assert isinstance(turns, Turns)
    turns.validate()
    der = diarization_error(sample.turns, turns)["der"]
    assert der <= 0.02, f"DER vs pyannote 3.1 = {der:.2%}"


def test_exclusive_reconstruct_matches_pyannote(sample, cfg):
    turns = try_stage(
        reconstruct, sample.segmentation, sample.embeddings, cfg("reconstruction"), exclusive=True
    )
    if turns is None:
        pytest.skip("reconstruct not implemented yet (#5)")
    assert isinstance(turns, ExclusiveTurns)
    turns.validate()
    der = diarization_error(sample.exclusive_turns, turns)["der"]
    assert der <= 0.02, f"DER vs pyannote 3.1 (exclusive) = {der:.2%}"


@pytest.mark.slow
def test_segment_matches_pyannote(sample, cfg):
    """Needs the pyannote/segmentation-3.0 weights (#4)."""
    seg = try_stage(segment, sample.audio, cfg("segmentation"))
    if seg is None:
        pytest.skip("segment not implemented yet (#4)")
    assert isinstance(seg, Segmentation)
    seg.validate()
    expected = sample.segmentation
    assert seg.s.shape == expected.s.shape
    assert np.mean(seg.b == expected.b) >= 0.99
    assert np.abs(seg.s - expected.s).max() <= 0.05
