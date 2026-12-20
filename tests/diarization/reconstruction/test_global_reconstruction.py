"""Unit tests for the reconstruction entry points (#5): config, edge cases. No model.

The comparison with pyannote is in test_golden.py. Here: that ``reconstruct`` reads every key of
its config section and passes it to the right step, and the inputs that need special care.
"""

import dataclasses

import numpy as np
import pytest

from src.core.contracts import ExclusiveTurns, Turns
from src.diarization.reconstruction import reconstruct, score_clusters

# the reconstruction section of configs/pipeline.yaml with its default values
DEFAULTS = {"border_discard": 0.0, "min_duration_off_s": 0.0, "min_duration_on_s": 0.0}


def test_min_duration_off_s_fills_short_pauses(sample):
    """min_duration_off_s reaches fill_gaps: the 21 turns of the mock become 19."""
    config = {**DEFAULTS, "min_duration_off_s": 0.1}
    turns = reconstruct(sample.segmentation, sample.embeddings, config).turns
    # two pauses of the mock are shorter than 0.1 s (1 and 2 frames): they are filled
    assert len(turns) == 19


def test_min_duration_on_s_drops_short_turns(sample):
    """min_duration_on_s reaches drop_short: a value just above the shortest turn removes it."""
    seg, emb = sample.segmentation, sample.embeddings
    shortest = min(turn.duration for turn in reconstruct(seg, emb, DEFAULTS).turns)
    config = {**DEFAULTS, "min_duration_on_s": shortest + 1e-6}
    assert len(reconstruct(seg, emb, config).turns) == 20


def test_border_discard_reaches_the_speaker_count(sample):
    """border_discard reaches speaker_count: with 0.1, nobody talks in the first second."""
    config = {**DEFAULTS, "border_discard": 0.1}
    turns = reconstruct(sample.segmentation, sample.embeddings, config).turns
    # the first second is only covered by the border of window 0, which is ignored
    # (with the defaults, the first turn starts at 0.03 s)
    assert len(turns) == 20
    assert turns[0].start > 1.0


def test_missing_keys_take_the_defaults(sample):
    """An empty config section gives the same turns as the default values."""
    seg, emb = sample.segmentation, sample.embeddings
    assert reconstruct(seg, emb, {}).turns == reconstruct(seg, emb, DEFAULTS).turns


def test_exclusive_turns_never_overlap_with_filled_pauses(sample):
    """reconstruct passes ``exclusive`` to fill_gaps: filling pauses never makes turns overlap."""
    config = {**DEFAULTS, "min_duration_off_s": 1.0}
    turns = reconstruct(sample.segmentation, sample.embeddings, config, exclusive=True)
    # validate() only checks for overlaps in ExclusiveTurns
    assert isinstance(turns, ExclusiveTurns)
    turns.validate()


def test_no_clusters_gives_no_turns_and_empty_scores(sample):
    """With no global cluster there are no turns, and the scores have no columns."""
    emb = sample.embeddings
    no_clusters = dataclasses.replace(emb, pi_w=np.full_like(emb.pi_w, -1), mu_c=emb.mu_c[:0])
    turns = reconstruct(sample.segmentation, no_clusters, DEFAULTS)
    assert isinstance(turns, Turns) and turns.turns == []
    turns.validate()
    scores = score_clusters(sample.segmentation, no_clusters, DEFAULTS)
    assert scores.scores.shape == (3557, 0)
    scores.validate()


def test_needs_the_clustering(sample):
    """Without pi_w (clustering not run yet), both entry points fail with a clear error."""
    before_clustering = dataclasses.replace(sample.embeddings, pi_w=None, mu_c=None)
    with pytest.raises(ValueError, match="clustering"):
        reconstruct(sample.segmentation, before_clustering, DEFAULTS)
    with pytest.raises(ValueError, match="clustering"):
        score_clusters(sample.segmentation, before_clustering, DEFAULTS)
