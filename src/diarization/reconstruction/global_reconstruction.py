"""Entry points of the reconstruction (end of phase 3, #5): from the windows to the whole recording.

- :func:`reconstruct` returns the speaker turns, who talks from when to when (``Turns``, or
  ``ExclusiveTurns`` with at most one speaker at a time). Used by P3, P4 and P6.
- :func:`score_clusters` returns how strongly each global cluster talks in each global frame
  (``ClusterScores``), so that A1 (P4, #23) can see where the network was unsure.

Both join the steps of the other modules of this package:

0. ``frame_grid``           where each window falls on the global frame grid
1. ``speaker_count``        K_f: how many speakers talk in each global frame
2. ``cluster_activations``  how many windows hear each global cluster in each frame
3. ``top_clusters``         keep the K_f most heard clusters in each frame
4. ``frames_to_turns``      runs of active frames -> turns, then ``min_duration_off`` / ``on``

``reconstruct`` runs all of them; ``score_clusters`` only steps 0 and 2, with the probabilities
``s`` instead of ``b``.
"""

from __future__ import annotations

import numpy as np

from src.core.contracts import (
    ClusterScores,
    ExclusiveTurns,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
)

from .cluster_activations import cluster_activations
from .frame_grid import coverage, num_global_frames, window_offsets
from .frames_to_turns import drop_short, fill_gaps, frames_to_turns
from .speaker_count import speaker_count
from .top_clusters import select_top_clusters

# recording name of the turns: neither input carries it, whoever runs the pipeline sets the real one
RECORDING_URI = "recording"


def global_grid(segmentation: Segmentation) -> tuple[np.ndarray, int]:
    """Step 0: global frame where every window starts, (C,), and number of global frames, T."""
    offsets = window_offsets(segmentation.window_starts, segmentation.frame_step)
    num_frames = num_global_frames(
        segmentation.window_duration,
        segmentation.window_step,
        segmentation.num_windows,
        segmentation.frame_step,
    )
    return offsets, num_frames


def check_clustering(embeddings: SpeakerEmbeddings) -> None:
    """Both entry points need the global cluster of every local speaker (phase 3)."""
    if embeddings.pi_w is None:
        raise ValueError("embeddings.pi_w is missing: run the clustering (P2) first")


def reconstruct(
    segmentation: Segmentation,
    embeddings: SpeakerEmbeddings,
    config: dict,
    exclusive: bool = False,
) -> Turns | ExclusiveTurns:
    """Speaker turns of the whole recording: who talks from when to when (issue #5).

    Returns :class:`Turns` (several speakers may talk at once), or :class:`ExclusiveTurns` (at
    most one speaker at a time) if ``exclusive``. Runs steps 0 to 4 (see the module docstring).

    - ``segmentation``: ``b`` of every window and the timing of windows and frames (phase 1);
    - ``embeddings``: ``pi_w``, the global cluster of every local speaker (phase 3);
    - ``config``: the ``reconstruction`` section of configs/pipeline.yaml (``border_discard``,
      ``min_duration_off_s``, ``min_duration_on_s``);
    - ``exclusive``: if True, at most one speaker per frame (``min(K_f, 1)``) and the result is
      :class:`ExclusiveTurns`.

    Neither input carries the recording name, so the turns get ``uri = RECORDING_URI``: whoever
    runs the whole pipeline replaces it with the real one (``audio.uri``).
    """
    check_clustering(embeddings)
    border_discard = float(config.get("border_discard", 0.0))
    min_duration_off = float(config.get("min_duration_off_s", 0.0))
    min_duration_on = float(config.get("min_duration_on_s", 0.0))

    # step 0: where each window falls on the global frame grid
    offsets, num_frames = global_grid(segmentation)

    # step 1: how many speakers talk in each global frame (at most 1 for the exclusive turns)
    count = speaker_count(segmentation.b, offsets, num_frames, border_discard)
    if exclusive:
        count = np.minimum(count, 1)

    # step 2: how many windows hear each cluster in each global frame
    activations = cluster_activations(
        segmentation.b, embeddings.pi_w, embeddings.num_clusters, offsets, num_frames
    )

    # step 3: in each frame, the count[t] clusters with the most votes talk
    discrete = select_top_clusters(activations, count)

    # step 4: runs of active frames -> turns; then fill short pauses and drop short turns.
    # The global grid starts with the first window (not at segmentation.frame_start).
    turns = frames_to_turns(
        discrete,
        float(segmentation.window_starts[0]),
        segmentation.frame_step,
        segmentation.frame_duration,
    )
    turns = fill_gaps(turns, min_duration_off, exclusive)
    turns = drop_short(turns, min_duration_on)

    result = ExclusiveTurns if exclusive else Turns
    return result(uri=RECORDING_URI, turns=turns)


def score_clusters(
    segmentation: Segmentation, embeddings: SpeakerEmbeddings, config: dict
) -> ClusterScores:
    """How strongly each global cluster talks in each global frame, for A1 (P4, issue #23).

    Returns :class:`ClusterScores`: S(f, c), the sum of the probabilities ``s`` that the windows
    covering frame f give to cluster c (one per window: the largest, if several of its local
    speakers belong to c), and how many windows cover each frame (``average()`` divides by it).
    Unlike :func:`reconstruct`, nothing is decided here: the scores keep how sure the network is,
    also where it doubts. Runs steps 0 and 2 (see the module docstring).

    - ``segmentation``: ``s`` of every window and the timing of windows and frames (phase 1);
    - ``embeddings``: ``pi_w``, the global cluster of every local speaker (phase 3);
    - ``config``: the ``reconstruction`` section of configs/pipeline.yaml (not used).

    Column c is cluster c of ``embeddings`` (``SPEAKER_{c:02d}``).
    """
    check_clustering(embeddings)

    # step 0: where each window falls on the global frame grid
    offsets, num_frames = global_grid(segmentation)

    # step 2 with the probabilities s: S(f, c) of the contract
    scores = cluster_activations(
        segmentation.s, embeddings.pi_w, embeddings.num_clusters, offsets, num_frames
    )

    # number of windows covering each global frame (segmentation.num_frames: frames per window)
    windows_per_frame = coverage(offsets, segmentation.num_frames, num_frames)

    return ClusterScores(
        scores=scores.astype(np.float32),
        coverage=windows_per_frame,
        frame_start=float(segmentation.window_starts[0]),
        frame_step=segmentation.frame_step,
        frame_duration=segmentation.frame_duration,
    )
