"""Slow tests of model.py with the real pyannote/segmentation-3.0 (``pytest -m slow``).

They need torch and pyannote, so they are skipped where those are not installed (the CI).
"""

import pytest

torch = pytest.importorskip("torch")

from src.core.config import load_config, section  # noqa: E402
from src.core.testing import load_sample  # noqa: E402
from src.diarization.segmentation.model import frame_timing, load_model  # noqa: E402


@pytest.mark.slow
def test_real_frame_timing_matches_the_mock():
    config = section(load_config(), "segmentation")
    mock = load_sample().segmentation
    start, step, duration = frame_timing(load_model(config["model"]))

    assert (start, step, duration) == pytest.approx(
        (mock.frame_start, mock.frame_step, mock.frame_duration)
    )
