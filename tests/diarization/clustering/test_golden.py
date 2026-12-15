"""P2 golden tests: compare against pyannote 3.1 on the committed sample.

Skipped while the entry point is still a NotImplementedError stub. Thresholds can be tightened.
"""

import numpy as np
import pytest

from src.core.contracts import SpeakerEmbeddings
from src.core.testing import partition_agreement, try_stage
from src.diarization.clustering import cluster, embed


def test_cluster_matches_pyannote(sample, cfg):
    """Given pyannote's embeddings, the clustering must reproduce pyannote's pi_w (#8)."""
    unclustered = SpeakerEmbeddings(e=sample.embeddings.e, n_wk=sample.embeddings.n_wk)
    result = try_stage(cluster, unclustered, sample.segmentation, cfg("clustering"))
    if result is None:
        pytest.skip("cluster not implemented yet (#8)")
    assert isinstance(result, SpeakerEmbeddings)
    result.validate()
    assert result.num_clusters == sample.embeddings.num_clusters
    agreement = partition_agreement(result.pi_w, sample.embeddings.pi_w)
    assert agreement >= 0.95, f"pi_w agreement with pyannote 3.1 = {agreement:.2%}"
    if cfg("clustering").get("assignment", "nearest") == "nearest":
        # the reference configuration reproduces pyannote exactly, labels included
        assert np.array_equal(result.pi_w, sample.embeddings.pi_w)
        assert np.allclose(result.mu_c, sample.embeddings.mu_c, atol=1e-5)


@pytest.mark.slow
def test_embed_matches_pyannote(sample, cfg):
    """Needs the WeSpeaker ResNet34 weights (#7)."""
    result = try_stage(embed, sample.audio, sample.segmentation, cfg("embeddings"))
    if result is None:
        pytest.skip("embed not implemented yet (#7)")
    assert isinstance(result, SpeakerEmbeddings)
    result.validate()
    expected = sample.embeddings
    both = result.active & expected.active
    a, b = result.e[both], expected.e[both]
    cosine = np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    assert cosine.mean() >= 0.99, f"mean cosine with pyannote 3.1 = {cosine.mean():.3f}"
