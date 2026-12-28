"""End-to-end pipeline (#20).

Fast tests: the stages that need models return the committed mocks, so CI checks the wiring.
Slow smoke test: the real models on the 60 s AMI sample (run by integration.yml).
"""

import copy
import json

import pytest

import src.asr
from src.core.config import load_config
from src.core.contracts import (
    Audio,
    ClusterScores,
    ExclusiveTurns,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    Words,
)
from src.core.testing import SAMPLE_DIR, diarization_error, word_error_rate
from src.diarization import clustering, segmentation
from src.pipeline import main, run_pipeline

AUDIO = SAMPLE_DIR / "audio.wav"
# every artifact of today's P0; P5 (attributes, identity) is still a stub
CONTRACTS = [
    Audio,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    ExclusiveTurns,
    ClusterScores,
    Words,
]


def check_folder(folder):
    """Every contract artifact loads (and so validates); the readable outputs are not empty."""
    for contract in CONTRACTS:
        contract.load(folder)
    assert (folder / "transcript.txt").read_text(encoding="utf-8").strip()
    assert json.loads((folder / "style.json").read_text(encoding="utf-8"))
    return json.loads((folder / "run.json").read_text(encoding="utf-8"))


@pytest.fixture
def mock_models(monkeypatch, sample):
    """The three stages that need pretrained models return the committed mocks."""
    embeddings = SpeakerEmbeddings(e=sample.embeddings.e, n_wk=sample.embeddings.n_wk)
    monkeypatch.setattr(segmentation, "segment", lambda audio, config: sample.segmentation)
    monkeypatch.setattr(clustering, "embed", lambda audio, seg, config: embeddings)
    monkeypatch.setattr(src.asr, "transcribe", lambda audio, turns, config: sample.words)


def test_pipeline_reproduces_the_reference_system(mock_models, sample):
    result = run_pipeline(AUDIO)
    assert diarization_error(sample.turns, result.turns)["der"] < 0.001
    assert diarization_error(sample.exclusive_turns, result.exclusive_turns)["der"] < 0.001
    assert result.turns.uri == result.exclusive_turns.uri == result.audio.uri == sample.audio.uri
    assert all(w.speaker in result.turns.speakers for w in result.words.words)
    assert result.rtf > 0


def test_command_writes_every_artifact(mock_models, tmp_path):
    main([str(AUDIO), "--out", str(tmp_path / "run")])
    run = check_folder(tmp_path / "run")
    assert set(run["artifacts"]) == {contract.filename for contract in CONTRACTS}
    assert run["audio_seconds"] == pytest.approx(60.0, abs=0.1)


def test_stub_blocks_are_skipped_but_reported(mock_models, monkeypatch):
    def stub(*args):
        raise NotImplementedError("P5 #13")

    monkeypatch.setattr("src.attributes.estimate_attributes", stub)
    result = run_pipeline(AUDIO)
    assert result.attributes is None
    assert "P5 #13" in result.skipped["attributes"]


def test_a_required_stage_is_never_skipped(mock_models, monkeypatch):
    def stub(*args):
        raise NotImplementedError

    monkeypatch.setattr(clustering, "embed", stub)
    with pytest.raises(NotImplementedError):
        run_pipeline(AUDIO)


def test_oracles_need_the_reference():
    config = load_config()
    config["oracle"] = {"voice": True}
    with pytest.raises(ValueError, match="--reference"):
        run_pipeline(AUDIO, config)


def test_oracle_switches_change_the_result(mock_models, sample):
    """R3 and R4 together leave (almost) no speaker confusion (#6)."""
    config = copy.deepcopy(load_config())
    config["oracle"] = {"segmentation": True, "identity": True, "seed": 0}
    result = run_pipeline(AUDIO, config, reference=sample.reference_turns)
    assert diarization_error(sample.reference_turns, result.turns)["confusion"] < 0.02


@pytest.mark.slow
def test_smoke_real_models(sample, tmp_path):
    """One command on the AMI sample with the real models: all artifacts, DER and WER in range."""
    main([str(AUDIO), "--out", str(tmp_path), "--language", "en"])
    run = check_folder(tmp_path)
    der = diarization_error(sample.reference_turns, Turns.load(tmp_path))["der"]
    wer = word_error_rate(sample.reference_words.text(), Words.load(tmp_path).text())
    print(f"DER {der:.1%}, WER {wer:.1%}, RTF {run['rtf']}")
    assert der < 0.30  # pyannote 3.1: 26.6 %
    assert wer < 0.40
