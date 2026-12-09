"""Baselines (#17): the runner with a fake pipeline (fast) and pyannote 3.1 on the mock (slow)."""

import importlib.util
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.core.config import ROOT
from src.core.contracts import ExclusiveTurns, Turns
from src.core.testing import SAMPLE_DIR
from src.evaluation.corpora import Recording

SCRIPT = ROOT / "scripts" / "run_baseline.py"
spec = importlib.util.spec_from_file_location("run_baseline", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class FakeAnnotation:
    """Duck-typed pyannote ``Annotation`` (only ``itertracks`` is used)."""

    def __init__(self, turns: Turns, prefix: str = "SPK_"):
        self.turns, self.prefix = turns, prefix

    def itertracks(self, yield_label=True):
        for i, t in enumerate(self.turns.turns):
            yield SimpleNamespace(start=t.start, end=t.end), i, self.prefix + t.speaker
        yield SimpleNamespace(start=1.0, end=1.0004), -1, "TINY"  # below RTTM resolution


@pytest.mark.parametrize("version", ["3.x", "4.x"])
def test_run_writes_turns_and_scores(tmp_path, sample, version):
    rec = Recording("ami_sample", "ami", SAMPLE_DIR / "audio.wav", sample.reference_turns)
    seen = {}

    def pipeline(audio):
        seen.update(audio)
        diarization = FakeAnnotation(sample.reference_turns)
        if version == "3.x":
            return diarization
        exclusive = FakeAnnotation(sample.exclusive_turns)
        return SimpleNamespace(
            speaker_diarization=diarization, exclusive_speaker_diarization=exclusive
        )

    result = baseline.run(pipeline, [rec], tmp_path, as_tensor=lambda x: x)
    assert seen["sample_rate"] == 16000 and seen["waveform"].shape[0] == 1  # (channel, time)
    assert result["der"] == pytest.approx(0) and result["rtf"] > 0
    assert result["per_recording"]["ami_sample"]["speakers"] == 4
    written = Turns.load(tmp_path / "ami_sample")
    assert "TINY" not in written.speakers and written.speakers[0].startswith("SPK_")
    assert (tmp_path / "ami_sample" / ExclusiveTurns.filename).exists() == (version == "4.x")


def test_published_table_covers_both_pipelines():
    for pipeline in baseline.PIPELINES:
        assert {k[1:] for k in baseline.PUBLISHED if k[0] == pipeline} == {
            ("ami", "ihm"),
            ("ami", "sdm"),
            ("callhome", None),
        }


@pytest.mark.slow
def test_pyannote31_reproduces_the_mock(tmp_path):
    pytest.importorskip("pyannote.audio")
    if not os.environ.get("HF_TOKEN"):
        pytest.skip("HF_TOKEN not set (gated model)")
    cmd = [sys.executable, str(SCRIPT), "--pipeline", "3.1", "--sample", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True)
    run = json.loads((tmp_path / "run.json").read_text())
    manifest = json.loads((SAMPLE_DIR / "manifest.json").read_text())
    assert run["der"] == pytest.approx(manifest["pyannote_der_vs_reference"], abs=0.01)
