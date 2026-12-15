"""P1 golden test of the segmentation: compare against pyannote 3.1 on the committed sample.

Skipped while the entry point is still a NotImplementedError stub. Thresholds can be tightened.
"""

import numpy as np
import pytest

from src.core.contracts import Segmentation
from src.core.testing import try_stage
from src.diarization.segmentation import segment


@pytest.mark.slow
def test_segment_matches_pyannote(sample, cfg):
    """Needs the pyannote/segmentation-3.0 weights (#4)."""
    seg = try_stage(segment, sample.audio, cfg("segmentation"))
    if seg is None:
        pytest.skip("segment not implemented yet (#4)")
    assert isinstance(seg, Segmentation)
    seg.validate()
    expected = sample.segmentation
    assert seg.s.shape == expected.s.shape
    assert np.mean(seg.b == expected.b) >= 0.99
    assert np.abs(seg.s - expected.s).max() <= 0.05
