"""Embeddings & clustering contract — producer P2 → consumers P1 (reconstruction), P5 (attributes).

Output of Phases 2-3 (design doc §3.2-3.3, Key ideas 2-3):

- ``e[c, k]``: 256-d embedding of local speaker k in window c, computed on clean speech
  (NaN when the local speaker is inactive, i.e. silent in the window: ``n_wk == 0``);
- ``n_wk[c, k]``: number of frames of the mask actually used to compute ``e[c, k]``: the
  clean-speech (non-overlapped) frames, or all active frames when there are too few clean ones
  (``full_mask_fallback``, as pyannote 3.1 does). It is the weight of duration-weighted centroids;
- ``pi_w[c, k]``: global cluster of local speaker k in window c (-1 = inactive / unassigned).
  pyannote 3.1 assigns each local speaker to its nearest centroid without constraint, so two
  local speakers of one window *may* share a cluster; the design (Key idea 3) makes it injective
  with the Hungarian algorithm — check it with :meth:`SpeakerEmbeddings.is_injective`;
- ``mu_c[i]``: centroid of global cluster i.

``pi_w`` and ``mu_c`` are optional so the embedding step can save before clustering runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from .base import Contract, check, check_array
from .mocks import MockContext, mock_builder


@dataclass
class SpeakerEmbeddings(Contract):
    e: np.ndarray  # (C, K, D) float32, NaN rows for inactive speakers
    n_wk: np.ndarray  # (C, K) int
    pi_w: np.ndarray | None = None  # (C, K) int, -1 = inactive
    mu_c: np.ndarray | None = None  # (N, D) float32

    filename: ClassVar[str] = "embeddings.npz"

    @property
    def num_clusters(self) -> int:
        return 0 if self.mu_c is None else self.mu_c.shape[0]

    @property
    def active(self) -> np.ndarray:
        """(C, K) bool mask of local speakers that have an embedding."""
        return ~np.isnan(self.e).any(axis=-1)

    def validate(self) -> None:
        c = "SpeakerEmbeddings"
        check_array(c, "e", self.e, ndim=3, kind="f")
        C, K, D = self.e.shape
        check_array(c, "n_wk", self.n_wk, shape=(C, K), kind="iu")
        check(bool((self.n_wk >= 0).all()), c, "`n_wk` must be >= 0")
        check(
            bool(~(self.active & (self.n_wk == 0)).any()),
            c,
            "a local speaker with `n_wk == 0` (silent) must have a NaN embedding",
        )
        check((self.pi_w is None) == (self.mu_c is None), c, "`pi_w` and `mu_c` go together")
        if self.pi_w is None:
            return
        check_array(c, "pi_w", self.pi_w, shape=(C, K), kind="iu")
        check_array(c, "mu_c", self.mu_c, ndim=2, kind="f")
        check(self.mu_c.shape[1] == D, c, f"`mu_c` must have dimension {D}")
        n = self.mu_c.shape[0]
        check(bool(((self.pi_w >= -1) & (self.pi_w < n)).all()), c, f"`pi_w` must be in [-1, {n})")
        # Not checked here (design choices, not format): injectivity per window (see is_injective)
        # and NaN embeddings with pi_w >= 0 (a speaker too short to embed may still be assigned).

    def is_injective(self) -> bool:
        """True if no two local speakers of the same window share a cluster (Key idea 3)."""
        if self.pi_w is None:
            return True
        for row in self.pi_w:
            assigned = row[row >= 0].tolist()
            if len(assigned) != len(set(assigned)):
                return False
        return True

    def _write(self, path: Path) -> None:
        arrays = {"e": self.e.astype(np.float32), "n_wk": self.n_wk.astype(np.int32)}
        if self.pi_w is not None:
            arrays |= {"pi_w": self.pi_w.astype(np.int32), "mu_c": self.mu_c.astype(np.float32)}
        np.savez_compressed(path, **arrays)

    @classmethod
    def _read(cls, path: Path) -> SpeakerEmbeddings:
        with np.load(path) as z:
            return cls(
                e=z["e"],
                n_wk=z["n_wk"],
                pi_w=z["pi_w"] if "pi_w" in z else None,
                mu_c=z["mu_c"] if "mu_c" in z else None,
            )


@mock_builder(SpeakerEmbeddings)
def make_mock(ctx: MockContext) -> SpeakerEmbeddings:
    return SpeakerEmbeddings(
        e=ctx.embeddings, n_wk=ctx.n_wk, pi_w=ctx.hard_clusters, mu_c=ctx.centroids
    )
