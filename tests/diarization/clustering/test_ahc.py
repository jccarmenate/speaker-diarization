"""Unit tests of the clustering steps on small synthetic data (issue #8)."""

import numpy as np
import pytest

from src.core.contracts import Segmentation, SpeakerEmbeddings
from src.diarization.clustering import ahc, cluster

RNG = np.random.default_rng(0)
D = 16


def blobs(sizes, spread=0.05):
    """Points around len(sizes) orthogonal directions; returns (x, true labels)."""
    x, y = [], []
    for k, n in enumerate(sizes):
        direction = np.eye(D)[k]
        x.append(direction + spread * RNG.standard_normal((n, D)))
        y += [k] * n
    return np.vstack(x), np.array(y)


def same_partition(a, b):
    return all(len(set(b[a == k])) == 1 for k in np.unique(a)) and len(np.unique(a)) == len(
        np.unique(b)
    )


def test_separated_speakers_are_recovered():
    x, y = blobs([20, 20, 20])
    assert same_partition(ahc.agglomerate(x, threshold=0.7), y)


def test_small_cluster_joins_its_nearest_large_cluster():
    x, _ = blobs([20, 20])
    outliers = np.eye(D)[0] + 0.6 * np.eye(D)[5] + 0.01 * RNG.standard_normal((3, D))
    labels = ahc.agglomerate(np.vstack([x, outliers]), threshold=0.3, min_cluster_size=12)
    assert len(np.unique(labels)) == 2
    assert (labels[-3:] == labels[0]).all()  # the 3 outliers go to the cluster of direction 0


def test_known_number_of_speakers_forces_the_cut():
    x, _ = blobs([20, 20, 20])
    assert len(np.unique(ahc.agglomerate(x, threshold=1.9, num_clusters=3))) == 3
    assert len(np.unique(ahc.agglomerate(x, threshold=0.01, num_clusters=2))) == 2


def test_single_embedding():
    assert ahc.agglomerate(np.ones((1, D)), threshold=0.7).tolist() == [0]


def test_nearest_may_share_a_cluster_hungarian_never_does():
    scores = np.array([[[1.9, 1.0], [1.8, 1.5]]])  # both local speakers prefer cluster 0
    active = np.ones((1, 2), bool)
    assert ahc.assign(scores, active, "nearest").tolist() == [[0, 0]]
    assert ahc.assign(scores, active, "hungarian").tolist() == [[0, 1]]  # 1.9 + 1.5 > 1.0 + 1.8


def test_hungarian_with_more_speakers_than_clusters_leaves_one_unassigned():
    scores = np.array([[[1.9], [1.5], [1.2]]])
    pi = ahc.assign(scores, np.ones((1, 3), bool), "hungarian")
    assert pi.tolist() == [[0, -1, -1]]


def test_inactive_and_nan_speakers_are_unassigned():
    scores = np.array([[[1.9, 1.0], [np.nan, np.nan], [1.0, 1.9]]])
    active = np.array([[True, True, False]])
    for method in ahc.ASSIGNMENTS:
        assert ahc.assign(scores, active, method).tolist() == [[0, -1, -1]]


def test_duration_weighting_follows_the_long_embedding():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    mu = ahc.centroids(x, np.array([0, 0]), weights=np.array([99, 1]))
    assert mu[0, 0] > 0.95
    assert np.allclose(ahc.centroids(x, np.array([0, 0])), [[0.5, 0.5]])  # uniform = plain mean


def test_invalid_options_are_rejected():
    x, _ = blobs([5, 5])
    with pytest.raises(ValueError, match="linkage"):
        ahc.agglomerate(x, threshold=0.7, linkage_method="single")
    with pytest.raises(ValueError, match="assignment"):
        ahc.assign(np.zeros((1, 1, 1)), np.ones((1, 1), bool), "greedy")


def _toy_inputs():
    """3 windows x 3 local speakers; speaker 2 is silent everywhere."""
    C, F, K = 3, 10, 3
    b = np.zeros((C, F, K), np.uint8)
    b[:, :, 0] = 1
    b[:, :5, 1] = 1
    e = np.full((C, K, D), np.nan, np.float32)
    e[:, 0] = np.eye(D)[0]
    e[:, 1] = np.eye(D)[1]
    seg = Segmentation(
        s=b.astype(np.float32),
        b=b,
        window_starts=np.arange(C, dtype=float),
        frame_duration=0.1,
        frame_step=0.1,
    )
    n_wk = b.sum(axis=1).astype(np.int32)
    return SpeakerEmbeddings(e=e, n_wk=n_wk), seg


def test_cluster_returns_a_valid_contract():
    emb, seg = _toy_inputs()
    for assignment in ahc.ASSIGNMENTS:
        result = cluster(
            emb, seg, {"threshold": 0.7, "min_cluster_size": 1, "assignment": assignment}
        )
        result.validate()
        assert result.num_clusters == 2
        assert (result.pi_w[:, 2] == -1).all()  # silent speaker
        assert result.is_injective()


def test_cluster_with_nobody_active():
    emb, seg = _toy_inputs()
    seg.b[:] = 0
    result = cluster(emb, seg, {})
    result.validate()
    assert result.num_clusters == 0 and (result.pi_w == -1).all()
