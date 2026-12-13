"""Phase 3: global clustering of local-speaker embeddings (issue #8, design doc §3.3).

Reference = pyannote 3.1 (``pyannote.audio.pipelines.clustering.AgglomerativeClustering``):

1. keep the local speakers that are active in the segmentation and have an embedding;
2. L2-normalise them and build a centroid-linkage (UPGMC) dendrogram, cut at height ``threshold``;
3. clusters smaller than ``min(min_cluster_size, max(1, round(0.1 N)))`` join, as a block, the
   large cluster whose centroid is closest (cosine); with a known K (R1) the cut is chosen so that
   K large clusters remain;
4. centroids ``mu_c`` = mean of the (raw) embeddings of each cluster;
5. every active local speaker gets the cluster of highest affinity ``2 - d_cos(e, mu_c)``:
   independently (``nearest``, pyannote) or with one Hungarian assignment per window
   (``hungarian``, Key idea 3: two local speakers of a window never share a cluster).

All functions are pure numpy/scipy and work on plain arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

LINKAGES = ("centroid", "average", "ward")
ASSIGNMENTS = ("nearest", "hungarian")
WEIGHTINGS = ("uniform", "duration")


def training_mask(e: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(C, K) local speakers used to build the clusters: active in ``b`` and with an embedding."""
    active = b.sum(axis=1) > 0
    valid = ~np.isnan(e).any(axis=-1)
    return active & valid


def effective_min_cluster_size(min_cluster_size: int, num_embeddings: int) -> int:
    """pyannote's reduction of ``min_cluster_size`` for short recordings."""
    return min(min_cluster_size, max(1, round(0.1 * num_embeddings)))


def agglomerate(
    x: np.ndarray,
    threshold: float,
    linkage_method: str = "centroid",
    min_cluster_size: int = 12,
    num_clusters: int | None = None,
) -> np.ndarray:
    """Cluster the rows of ``x`` (N, D). Returns 0-based cluster labels (N,).

    ``num_clusters`` forces the number of large clusters (R1), as pyannote does.
    """
    if linkage_method not in LINKAGES:
        raise ValueError(f"linkage must be one of {LINKAGES}, got {linkage_method!r}")
    n = x.shape[0]
    if n == 1:
        return np.zeros(1, dtype=int)
    size = effective_min_cluster_size(min_cluster_size, n)

    if linkage_method in ("centroid", "ward"):  # euclidean-only methods: work on the unit sphere
        with np.errstate(divide="ignore", invalid="ignore"):
            x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        dendrogram = linkage(x, method=linkage_method, metric="euclidean")
    else:
        dendrogram = linkage(x, method=linkage_method, metric="cosine")

    clusters = fcluster(dendrogram, threshold, criterion="distance") - 1
    ids, counts = np.unique(clusters, return_counts=True)
    large = ids[counts >= size]

    if num_clusters is not None:
        num_clusters = max(1, min(n, num_clusters))
        if len(large) != num_clusters:
            clusters = _cut_for(dendrogram, threshold, size, num_clusters)
            ids, counts = np.unique(clusters, return_counts=True)
            large = ids[counts >= size]

    if len(large) == 0:
        return np.zeros(n, dtype=int)
    small = ids[counts < size]
    if len(small):
        large_c = np.vstack([x[clusters == k].mean(axis=0) for k in large])
        small_c = np.vstack([x[clusters == k].mean(axis=0) for k in small])
        nearest = np.argmin(cdist(large_c, small_c, metric="cosine"), axis=0)
        for s, target in zip(small, large[nearest]):
            clusters[clusters == s] = target
    return np.unique(clusters, return_inverse=True)[1]


def _cut_for(dendrogram: np.ndarray, threshold: float, size: int, target: int) -> np.ndarray:
    """Dendrogram cut whose number of large clusters is closest to ``target`` (pyannote's search).

    Merges are visited from the closest to the furthest from ``threshold``; the stopping criterion
    becomes the merge index instead of the merge height.
    """
    n = dendrogram.shape[0] + 1
    by_index = dendrogram.copy()
    by_index[:, 2] = np.arange(n - 1)
    best_iteration, best_large = n - 1, 1
    for iteration in np.argsort(np.abs(dendrogram[:, 2] - threshold)):
        if by_index[iteration, 3] < size:
            continue
        clusters = fcluster(by_index, iteration, criterion="distance") - 1
        _, counts = np.unique(clusters, return_counts=True)
        num_large = int((counts >= size).sum())
        if abs(num_large - target) < abs(best_large - target):
            best_iteration, best_large = iteration, num_large
        if num_large == target:
            return clusters
    return fcluster(by_index, best_iteration, criterion="distance") - 1


def centroids(x: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(M, D) centroid of every cluster.

    ``weights=None`` = plain mean of the raw embeddings (pyannote). With weights (e.g. ``n_wk``,
    Key idea 2) the embeddings are L2-normalised first, so the weight is the only thing that counts.
    """
    num = int(labels.max()) + 1
    if weights is None:
        return np.vstack([x[labels == k].mean(axis=0) for k in range(num)])
    unit = x / np.linalg.norm(x, axis=-1, keepdims=True)
    w = np.maximum(weights.astype(float), 1e-12)
    return np.vstack(
        [np.average(unit[labels == k], axis=0, weights=w[labels == k]) for k in range(num)]
    )


def affinity(e: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(C, K, M) affinity ``2 - cosine distance`` (in [0, 2]); NaN where ``e`` is NaN."""
    C, K, D = e.shape
    with np.errstate(invalid="ignore"):
        return 2 - cdist(e.reshape(C * K, D), mu, metric="cosine").reshape(C, K, -1)


def assign(scores: np.ndarray, active: np.ndarray, method: str = "nearest") -> np.ndarray:
    """(C, K) cluster of every local speaker, -1 where inactive or left unassigned.

    ``nearest``: each local speaker independently (pyannote 3.1).
    ``hungarian``: per window, the injective assignment of maximum total affinity; if a window has
    more active speakers than clusters, the extra ones stay at -1.
    """
    if method not in ASSIGNMENTS:
        raise ValueError(f"assignment must be one of {ASSIGNMENTS}, got {method!r}")
    C, K, _ = scores.shape
    ok = active & ~np.isnan(scores).any(axis=-1)
    pi = np.full((C, K), -1, dtype=np.int32)
    if method == "nearest":
        best = np.argmax(np.nan_to_num(scores, nan=-np.inf), axis=-1)
        pi[ok] = best[ok]
        return pi
    for w in range(C):
        speakers = np.flatnonzero(ok[w])
        if len(speakers) == 0:
            continue
        rows, cols = linear_sum_assignment(scores[w, speakers], maximize=True)
        pi[w, speakers[rows]] = cols
    return pi
