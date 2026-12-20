"""Step 2 of the reconstruction (#5): activity of every global cluster in every global frame.

Clustering (P2) gave each local speaker a global cluster, ``pi_w[c, k]`` (-1 = none). This step
moves the activity of the local speakers to their clusters, window by window, and then adds the
windows up on the global grid. When two local speakers of one window share a cluster:

- ``reconstruct`` uses ``b`` and takes the **max** (pyannote);
- ``score_clusters`` uses ``s`` and takes the **sum** (S(f, c) of the ``ClusterScores`` contract).

What comes out, for global frame f and cluster n:

- with ``b`` and max: **how many windows hear cluster n talk in frame f** (an integer, from 0 to
  the number of windows that cover the frame).
- with ``s`` and sum: the sum of the probabilities that the windows give to cluster n in frame f.

Reference: pyannote 3.4.0, ``pyannote/audio/pipelines/speaker_diarization.py``,
``SpeakerDiarization.reconstruct``; src/core/contracts/scores.py for S(f, c).
"""

from __future__ import annotations

import numpy as np

from .frame_grid import overlap_add

# ways of joining two local speakers of one window that belong to the same cluster
REDUCTIONS = ("max", "sum")


def to_clusters(values: np.ndarray, pi_w: np.ndarray, num_clusters: int, reduce: str) -> np.ndarray:
    """Per local speaker -> per global cluster, inside each window: (C, F, K) -> (C, F, N).

    - ``values`` (C, F, K): ``b`` (0/1) or ``s`` (probabilities) of every local speaker;
    - ``pi_w`` (C, K): global cluster of every local speaker; -1 is ignored;
    - ``num_clusters``: N, number of global clusters (rows of ``SpeakerEmbeddings.mu_c``);
    - ``reduce``: ``"max"`` or ``"sum"``, see :data:`REDUCTIONS`.

    A cluster that no local speaker of a window belongs to gets 0 in that window.
    """
    if reduce not in REDUCTIONS:
        raise ValueError(f"reduce must be one of {REDUCTIONS}, got {reduce!r}")

    # C windows, F frames per window, K local speakers per window
    num_windows, frames_per_window, num_local = values.shape

    # one column per global cluster, all 0 at the start, (C, F, N)
    per_cluster = np.zeros((num_windows, frames_per_window, num_clusters))

    for c in range(num_windows):
        for k in range(num_local):
            # who local speaker k is in window c: one global cluster for the whole window,
            # from the clustering (-1: silent or unassigned, not used)
            cluster = pi_w[c, k]
            if cluster < 0:
                continue

            # what the segmentation says about local speaker k in all the frames of window c, (F,)
            local_values = values[c, :, k]

            # ":" = all the frames of the window at once (a Python loop over them is much slower)
            if reduce == "max":
                # pyannote: if two local speakers of the window are the same cluster,
                # keep the larger value of each frame (with b: 1 if either of them talks)
                per_cluster[c, :, cluster] = np.maximum(per_cluster[c, :, cluster], local_values)
            else:
                # ClusterScores contract: if two local speakers of the window are the same
                # cluster, add their values frame by frame
                per_cluster[c, :, cluster] += local_values
    return per_cluster


def cluster_activations(
    values: np.ndarray,
    pi_w: np.ndarray,
    num_clusters: int,
    offsets: np.ndarray,
    num_frames: int,
    reduce: str,
) -> np.ndarray:
    """(T, N): :func:`to_clusters` added up over the windows on the global grid.

    - ``values``, ``pi_w``, ``num_clusters``, ``reduce``: as in :func:`to_clusters`;
    - ``offsets`` (C,): global frame where each window starts (``frame_grid.window_offsets``);
    - ``num_frames``: T (``frame_grid.num_global_frames``).
    """
    # activity of every cluster in each frame of each window, (C, F, N)
    per_cluster = to_clusters(values, pi_w, num_clusters, reduce)

    # what all the windows say about each global frame, cluster by cluster, (T, N)
    return overlap_add(per_cluster, offsets, num_frames)
