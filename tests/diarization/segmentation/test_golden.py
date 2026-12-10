"""P1 golden tests: compare against pyannote 3.1 on the committed sample.

Skipped while the entry point is still a NotImplementedError stub. Thresholds can be tightened.
"""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from src.core.contracts import ClusterScores, ExclusiveTurns, Segmentation, Turns
from src.core.testing import diarization_error, try_stage
from src.diarization.segmentation import reconstruct, score_clusters, segment


def check_labels(turns: Turns, expected: Turns, step: float = 0.01) -> None:
    """Labelling rule of the Turns contract: cluster i -> SPEAKER_{i:02d}.

    The mock turns follow it (make_mocks.py labels them with the cluster index, before pyannote
    renumbers). The DER pairs labels by maximum overlap, so it cannot catch a wrong label: here
    that pairing must be the identity (my SPEAKER_k with the mock's SPEAKER_k).
    """
    assert turns.speakers == expected.speakers
    n = int(max(t.end for t in turns.turns + expected.turns) / step) + 1
    mine = activity(turns, turns.speakers, n, step)
    ref = activity(expected, turns.speakers, n, step)
    rows, cols = linear_sum_assignment(-(ref @ mine.T))  # same pairing as the DER
    pairs = {turns.speakers[c]: expected.speakers[r] for r, c in zip(rows, cols)}
    assert all(mine_label == ref_label for mine_label, ref_label in pairs.items()), (
        f"wrong labelling: {pairs}"
    )


def activity(turns: Turns, speakers: list[str], n: int, step: float) -> np.ndarray:
    """(speakers, frames) matrix: 1 where each speaker talks, in frames of ``step`` seconds."""
    act = np.zeros((len(speakers), n))
    for t in turns.turns:
        act[speakers.index(t.speaker), int(t.start / step) : int(t.end / step)] = 1
    return act


def test_reconstruct_matches_pyannote(sample, cfg):
    """Given pyannote's segmentation and clusters, the turns must match pyannote's (#5)."""
    turns = try_stage(reconstruct, sample.segmentation, sample.embeddings, cfg("reconstruction"))
    if turns is None:
        pytest.skip("reconstruct not implemented yet (#5)")
    assert isinstance(turns, Turns)
    turns.validate()
    der = diarization_error(sample.turns, turns)["der"]
    assert der <= 0.02, f"DER vs pyannote 3.1 = {der:.2%}"
    check_labels(turns, sample.turns)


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
    check_labels(turns, sample.exclusive_turns)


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


def test_score_clusters_matches_reference(sample, cfg):
    """S(f, c) from s and pi_w equals the reference on pyannote's grid (#5, for A1 #23)."""
    scores = try_stage(
        score_clusters, sample.segmentation, sample.embeddings, cfg("reconstruction")
    )
    if scores is None:
        pytest.skip("score_clusters not implemented yet (#5)")
    assert isinstance(scores, ClusterScores)
    scores.validate()
    expected = sample.cluster_scores
    assert scores.scores.shape == expected.scores.shape
    assert np.array_equal(scores.coverage, expected.coverage)
    assert abs(scores.frame_start - expected.frame_start) < 1e-6
    assert np.abs(scores.scores - expected.scores).max() <= 1e-3
