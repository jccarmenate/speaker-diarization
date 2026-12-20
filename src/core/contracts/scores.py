"""Cluster scores contract — producer P1 (reconstruction) → consumer P4 (A1, issue #23).

Frame-level score of every global cluster, step 2 of the reconstruction
(docs/fundamentals/06 §6.6), computed from the speaker **probabilities** ``s``, not from the
binarized ``b``, so A1 can see where the network was unsure:

    S(f, c) = Σ_{w ∈ W_f} max_{k : π_w(k) = c} s_w(f, k)

When several local speakers of a window belong to c, the window contributes only the largest of
their probabilities, as pyannote does in ``reconstruct``; when none does, it contributes 0. So each
window adds at most 1 and ``scores <= coverage``.

- ``scores[f, c]`` (T × N, float32): S(f, c) on the global frame grid. Column ``c`` is cluster
  ``c`` of :class:`SpeakerEmbeddings` and is labelled ``SPEAKER_{c:02d}`` in the turns;
- ``coverage[f]`` (T,): number of windows covering frame f, ``|W_f|``. ``S / coverage`` (see
  :meth:`ClusterScores.average`) is the mean probability, comparable between the borders and the
  middle of the recording.

Global frame f covers ``[frame_start + f * frame_step, frame_start + f * frame_step + frame_duration]``.
The grid and the window-to-frame mapping are pyannote's (``Inference.aggregate``): window w starts
at global frame ``round((window_starts[w] - window_starts[0]) / frame_step)`` and ``frame_start``
is ``window_starts[0]``. Windows are added up without averaging (``skip_average=True``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from .base import Contract, check, check_array
from .mocks import MockContext, mock_builder


@dataclass
class ClusterScores(Contract):
    scores: np.ndarray  # (T, N) float32
    coverage: np.ndarray  # (T,) int
    frame_start: float = 0.0
    frame_step: float = 0.0
    frame_duration: float = 0.0

    filename: ClassVar[str] = "cluster_scores.npz"

    @property
    def num_frames(self) -> int:
        return self.scores.shape[0]

    @property
    def num_clusters(self) -> int:
        return self.scores.shape[1]

    @property
    def labels(self) -> list[str]:
        """Speaker label of every column, as written in the turns."""
        return [f"SPEAKER_{c:02d}" for c in range(self.num_clusters)]

    def frame_times(self) -> np.ndarray:
        """Start time (s) of every global frame."""
        return self.frame_start + np.arange(self.num_frames) * self.frame_step

    def average(self) -> np.ndarray:
        """Mean probability per covering window, S(f, c) / |W_f| (0 where no window covers f)."""
        return self.scores / np.maximum(self.coverage, 1)[:, None]

    def validate(self) -> None:
        c = "ClusterScores"
        check_array(c, "scores", self.scores, ndim=2, kind="f")
        check_array(c, "coverage", self.coverage, shape=(self.scores.shape[0],), kind="iu")
        check(self.scores.shape[0] > 0, c, "no frames")
        check(bool(np.isfinite(self.scores).all()), c, "`scores` has NaN/inf")
        check(float(self.scores.min(initial=0.0)) >= -1e-6, c, "`scores` must be >= 0")
        uncovered = self.coverage == 0
        check(
            bool((self.scores[uncovered] <= 1e-6).all()), c, "a frame no window covers has a score"
        )
        # each window adds at most 1 to a cluster (1e-4: rounding of the sums in float32)
        check(
            bool((self.scores <= self.coverage[:, None] + 1e-4).all()),
            c,
            "`scores` must be <= `coverage` (at most 1 per window)",
        )
        check(self.frame_step > 0 and self.frame_duration > 0, c, "frame step/duration must be > 0")

    def _write(self, path: Path) -> None:
        np.savez_compressed(
            path,
            scores=self.scores.astype(np.float32),
            coverage=self.coverage.astype(np.int32),
            meta=np.array([self.frame_start, self.frame_step, self.frame_duration]),
        )

    @classmethod
    def _read(cls, path: Path) -> ClusterScores:
        with np.load(path) as z:
            start, step, duration = (float(x) for x in z["meta"])
            return cls(
                scores=z["scores"],
                coverage=z["coverage"],
                frame_start=start,
                frame_step=step,
                frame_duration=duration,
            )


@mock_builder(ClusterScores)
def make_mock(ctx: MockContext) -> ClusterScores:
    """Reference S(f, c) from pyannote 3.1's probabilities ``s`` and clusters ``pi_w``."""
    C, F, K = ctx.seg_soft.shape
    N = ctx.centroids.shape[0]
    step = ctx.frame_step
    offsets = np.rint((ctx.window_starts - ctx.window_starts[0]) / step).astype(int)
    T = int(np.rint((ctx.window_duration + (C - 1) * ctx.window_step) / step)) + 1
    scores = np.zeros((T, N), dtype=np.float64)
    coverage = np.zeros(T, dtype=np.int32)
    for w in range(C):
        rows = slice(offsets[w], offsets[w] + F)
        coverage[rows] += 1
        # what window w gives to every cluster: the largest s of its local speakers
        window_scores = np.zeros((F, N))
        for k in range(K):
            cluster = ctx.hard_clusters[w, k]
            if cluster >= 0:
                window_scores[:, cluster] = np.maximum(
                    window_scores[:, cluster], ctx.seg_soft[w, :, k]
                )
        scores[rows] += window_scores
    return ClusterScores(
        scores=scores.astype(np.float32),
        coverage=coverage,
        frame_start=float(ctx.window_starts[0]),
        frame_step=step,
        frame_duration=ctx.frame_duration,
    )
