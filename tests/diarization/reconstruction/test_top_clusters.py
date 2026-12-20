"""Unit tests for step 3 of the reconstruction (#5): keep the K_f most active clusters. No model.

Small example, the one of test_cluster_activations: 9 global frames and two people, Ana (cluster 0)
and Beto (cluster 1). ACTIVATIONS are their votes (step 2: how many windows hear each of them) and
COUNT is K_f (step 1: how many people talk in each frame).
"""

import numpy as np

from src.core.testing import SAMPLE_DIR
from src.diarization.reconstruction.cluster_activations import cluster_activations
from src.diarization.reconstruction.frame_grid import num_global_frames, window_offsets
from src.diarization.reconstruction.speaker_count import speaker_count
from src.diarization.reconstruction.top_clusters import select_top_clusters

# votes of every person in each global frame of the example, (T, N) = (9, 2)
ACTIVATIONS = np.array(
    [
        [1, 1, 2, 2, 1, 0, 0, 0, 0],  # Ana
        [0, 0, 0, 0, 2, 2, 1, 1, 0],  # Beto
    ]
).T
# K_f of the example: how many people talk in each global frame, (T,)
COUNT = np.array([1, 1, 1, 1, 2, 1, 1, 1, 0])


def test_the_k_most_voted_clusters_talk():
    """In each frame, the K_f people with the most votes are marked as talking."""
    selected = select_top_clusters(ACTIVATIONS, COUNT)
    # global frame 4: K = 2, both talk; global frame 8: K = 0, nobody talks
    assert selected.T.tolist() == [
        [1, 1, 1, 1, 1, 0, 0, 0, 0],  # Ana
        [0, 0, 0, 0, 1, 1, 1, 1, 0],  # Beto
    ]


def test_exclusive_count_keeps_the_most_voted_cluster():
    """With K_f cut to 1 (exclusive turns), only the most voted person talks in each frame."""
    selected = select_top_clusters(ACTIVATIONS, np.minimum(COUNT, 1))
    # global frame 4: Beto has more votes than Ana (2 > 1), so only Beto talks
    assert selected.T.tolist() == [
        [1, 1, 1, 1, 0, 0, 0, 0, 0],  # Ana
        [0, 0, 0, 0, 1, 1, 1, 1, 0],  # Beto
    ]


def test_a_tie_keeps_the_lower_cluster():
    """Two people with the same votes at the cut: the lower cluster wins, as in pyannote."""
    # votes [0, 1, 1] and K = 1: clusters 1 and 2 tie, cluster 1 talks
    selected = select_top_clusters(np.array([[0, 1, 1]]), np.array([1]))
    assert selected.tolist() == [[0, 1, 0]]


def test_count_is_capped_at_the_number_of_clusters():
    """K_f larger than the number of people marks all of them, never a person who does not exist."""
    # one person only; K = 2 in the first frame and 0 in the second
    selected = select_top_clusters(np.array([[3], [2]]), np.array([2, 0]))
    assert selected.tolist() == [[1], [0]]


def test_sample_matches_pyannote(sample):
    """On the mock, steps 0 to 3 give pyannote's ``discrete`` in all 3557 frames.

    Exact, frame by frame: it also checks step 2 with max over b (summing instead changes 6 frames,
    which the golden tests of reconstruct, with a 2 % DER margin, let through) and the 44 ties.
    """
    seg, emb = sample.segmentation, sample.embeddings
    offsets = window_offsets(seg.window_starts, seg.frame_step)
    num_frames = num_global_frames(
        seg.window_duration, seg.window_step, seg.num_windows, seg.frame_step
    )
    count = speaker_count(seg.b, offsets, num_frames)
    activations = cluster_activations(
        seg.b, emb.pi_w, emb.mu_c.shape[0], offsets, num_frames, "max"
    )

    selected = select_top_clusters(activations, count)
    golden = np.load(SAMPLE_DIR / "golden" / "pyannote.npz")
    np.testing.assert_array_equal(selected, golden["discrete"])
