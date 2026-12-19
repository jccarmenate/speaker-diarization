"""P1 — Reconstruction (owner: Bazan49). Issue #5.

Last part of phase 3 (global processing), after the clustering (P2): joins the windows of the
segmentation into one timeline and gives the speaker turns (``reconstruct``) and the cluster scores
(``score_clusters``).
Steps in :mod:`.global_reconstruction`.
"""

from .global_reconstruction import reconstruct, score_clusters

__all__ = ["reconstruct", "score_clusters"]
