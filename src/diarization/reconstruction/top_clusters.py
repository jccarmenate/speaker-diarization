"""Step 3 of the reconstruction (#5): in each global frame, keep the K_f most active clusters.

Reference: pyannote 3.4.0, ``pyannote/audio/pipelines/speaker_diarization.py``,
``SpeakerDiarization.to_diarization``.
"""

from __future__ import annotations

import numpy as np


def select_top_clusters(activations: np.ndarray, count: np.ndarray) -> np.ndarray:
    """(T, N) uint8: 1 for the ``count[t]`` clusters with the highest activation in frame t.

    - ``activations`` (T, N): activity of every cluster per frame (step 2, max over ``b``);
    - ``count`` (T,): K_f, how many clusters to keep in each frame (step 1; ``min(K_f, 1)`` for
      the exclusive turns).

    Ties are broken as in pyannote (``np.argsort(-activations)``), so the 44 frames of the mock
    with a tie at the cut give the same clusters. K_f is capped at N: there is never a column for
    a cluster that does not exist.
    """
    num_frames, num_clusters = activations.shape
    # clusters of every frame, from the most to the least active, (T, N)
    ranking = np.argsort(-activations, axis=-1)
    selected = np.zeros((num_frames, num_clusters), dtype=np.uint8)
    for t in range(num_frames):
        # how many clusters talk in frame t: K_f, never more than the clusters that exist
        keep = min(int(count[t]), num_clusters)
        for i in range(keep):
            # the i-th most active cluster of frame t talks
            selected[t, ranking[t, i]] = 1
    return selected
