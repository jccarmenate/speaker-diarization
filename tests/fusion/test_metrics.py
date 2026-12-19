"""WDER and cpWER of the fusion on the AMI sample with the oracle transcript (R5), issue #11.

Uses P6's metrics (src/evaluation/metrics.py, #16). With R5 every word is right, so WDER only
measures the speaker attribution and cpWER the attribution plus the per-speaker grouping. Real-ASR
figures need Whisper and are reported in the PR, not here (see scripts/fusion_report.py).
"""

import pytest

from src.fusion import assign_speakers

metrics = pytest.importorskip("src.evaluation.metrics", reason="P6 metrics (#16) not in develop")


@pytest.mark.parametrize(
    ("turns", "expected_wder", "expected_cpwer"),
    [
        ("reference", 0.114, 0.206),  # every error is overlapped speech
        ("pyannote", 0.268, 0.482),  # plus pyannote's missed speaker and confusions
    ],
)
def test_sample_wder_cpwer_r5(sample, cfg, turns, expected_wder, expected_cpwer):
    if turns == "reference":
        assigned = assign_speakers(sample.words, sample.reference_turns, None, cfg("fusion"))
    else:
        assigned = assign_speakers(
            sample.words, sample.turns, sample.exclusive_turns, cfg("fusion")
        )

    assert metrics.wder(sample.reference_words, assigned) == pytest.approx(expected_wder, abs=1e-3)
    assert metrics.cpwer(sample.reference_words, assigned) == pytest.approx(
        expected_cpwer, abs=1e-3
    )
