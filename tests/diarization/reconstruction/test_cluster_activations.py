"""Unit tests for step 2 of the reconstruction (#5): activity of every cluster per frame. No model.

Small example, the same grid as test_frame_grid: 3 windows of 4 frames that start at global frames
0, 2 and 4 (9 global frames), and two people, Ana (cluster 0) and Beto (cluster 1). Each window
numbers its voices its own way: in window 1, local speaker 0 is Beto and local speaker 1 is Ana.
"""

import numpy as np

from src.diarization.reconstruction.cluster_activations import cluster_activations, to_clusters

OFFSETS = np.array([0, 2, 4])  # global start frame of each window of the example


def test_activations_count_the_windows_that_hear_each_cluster():
    """Each local speaker goes to its cluster, and the windows are added up on the global grid."""
    b = np.zeros((3, 4, 3), dtype=np.uint8)
    b[0, :, 0] = [1, 1, 1, 1]  # window 0, local 0 = Ana
    b[1, :, 0] = [0, 0, 1, 1]  # window 1, local 0 = Beto
    b[1, :, 1] = [1, 1, 1, 0]  # window 1, local 1 = Ana
    b[2, :, 0] = [1, 1, 1, 1]  # window 2, local 0 = Beto
    # cluster of every local speaker of every window (-1: silent, not used)
    pi_w = np.array([[0, -1, -1], [1, 0, -1], [1, -1, -1]])

    activations = cluster_activations(b, pi_w, 2, OFFSETS, num_frames=9)
    # one row per person: how many windows hear them in each global frame;
    # global frame 4: Ana and Beto talk at the same time
    assert activations.T.tolist() == [
        [1, 1, 2, 2, 1, 0, 0, 0, 0],  # Ana
        [0, 0, 0, 0, 2, 2, 1, 1, 0],  # Beto
    ]


def test_two_local_speakers_of_a_cluster_keep_the_larger_value():
    """Two local speakers of a window in the same cluster: the larger value of each frame."""
    s = np.zeros((1, 4, 3))  # one window of 4 frames
    s[0, :, 0] = [0.9, 0.8, 0.1, 0.0]  # local speakers 0 and 1 are both cluster 0
    s[0, :, 1] = [0.0, 0.6, 0.7, 0.0]
    pi_w = np.array([[0, 0, -1]])

    # frame 1: both talk, and the window still counts once (0.8, not 0.8 + 0.6)
    assert to_clusters(s, pi_w, 1)[0, :, 0].tolist() == [0.9, 0.8, 0.7, 0.0]


def test_unassigned_local_speakers_are_ignored():
    """A local speaker with pi_w = -1 counts in no cluster, even if it talks."""
    values = np.zeros((1, 4, 3))  # one window of 4 frames
    values[0, :, 0] = [1, 0, 0, 1]  # cluster 0
    values[0, :, 2] = [1, 1, 1, 1]  # unassigned (-1), talks in every frame
    pi_w = np.array([[0, -1, -1]])

    per_cluster = to_clusters(values, pi_w, 2)
    # numpy would read -1 as the last cluster: cluster 1 must stay 0
    assert per_cluster[0].T.tolist() == [[1, 0, 0, 1], [0, 0, 0, 0]]
