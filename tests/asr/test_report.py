"""Tests of the WER report (greedy vs beam). Fast: transcription is replaced by a fake."""

import importlib.util
import json

import pytest

from src.asr import report
from src.asr.text import WordErrors
from src.core.config import ROOT
from src.core.contracts import Words
from src.core.testing import SAMPLE_DIR


@pytest.fixture
def fake_transcribe(monkeypatch):
    """Returns the reference words; with greedy, the first 10 words are missing."""
    calls = []

    def transcribe(audio, turns, config):
        calls.append({"turns": turns, "config": config})
        reference = Words.load(SAMPLE_DIR / "reference")
        missing = 10 if config["beam_size"] == 1 else 0
        return Words(reference.uri, reference.language, reference.words[missing:])

    monkeypatch.setattr(report, "transcribe_audio", transcribe)
    return calls


def test_evaluate_uses_the_reference_language_and_beam_size(cfg, fake_transcribe):
    run = report.evaluate(SAMPLE_DIR, cfg("asr") | {"language": "es"}, beam_size=5)
    (call,) = fake_transcribe
    assert call["config"]["beam_size"] == 5
    assert call["config"]["language"] == "en"  # the sample's reference is English
    assert run.uri == "ami_sample"
    assert run.errors.errors == 0
    assert run.duration == pytest.approx(60.0, abs=0.1)
    assert run.rtf == pytest.approx(run.seconds / run.duration)


def test_turns_source(sample, cfg, fake_transcribe):
    report.evaluate(SAMPLE_DIR, cfg("asr"), 1, turns="reference")
    report.evaluate(SAMPLE_DIR, cfg("asr"), 1, turns="diarization")
    assert fake_transcribe[0]["turns"] == sample.reference_turns
    assert fake_transcribe[1]["turns"] == sample.turns
    with pytest.raises(ValueError, match="turns must be one of"):
        report.evaluate(SAMPLE_DIR, cfg("asr"), 1, turns="pyannote")


def test_wer_report_runs_every_beam_size_on_every_folder(cfg, fake_transcribe):
    seen = []
    runs = report.wer_report([SAMPLE_DIR, SAMPLE_DIR], cfg("asr"), (1, 5), on_run=seen.append)
    assert [run.beam_size for run in runs] == [1, 1, 5, 5]
    assert seen == runs
    greedy = report.corpus_errors(runs[:2])
    assert greedy.deletions > 0 and greedy.reference_words == 2 * runs[0].errors.reference_words
    with pytest.raises(ValueError, match="empty"):
        report.wer_report([SAMPLE_DIR], cfg("asr"), ())


def test_corpus_wer_adds_errors():
    runs = [
        report.Run("a", 1, WordErrors(1, 0, 0, 10), 1.0, 10.0, None),
        report.Run("b", 1, WordErrors(0, 1, 1, 2), 1.0, 10.0, None),
    ]
    assert report.corpus_errors(runs) == WordErrors(1, 1, 1, 12)
    text = report.format_report(runs, {"Whisper": "tiny"})
    assert "- **Whisper:** tiny" in text
    # corpus WER = 3 / 12 = 25 %, not the mean of 10 % and 100 %
    assert "| greedy | 2 | 12 | 1 | 1 | 1 | **25.0%** | 0.10 |" in text
    assert "| b | greedy | 2 | 0 | 1 | 1 | 100.0% | 1.0 | 0.10 |" in text


def test_decoding_name():
    assert report.decoding_name(1) == "greedy"
    assert report.decoding_name(5) == "beam 5"


def test_script_writes_the_report(tmp_path, fake_transcribe):
    path = ROOT / "scripts" / "asr_wer_report.py"
    spec = importlib.util.spec_from_file_location("asr_wer_report", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    markdown = script.main(["--out", str(tmp_path), "--whisper-model", "openai/whisper-tiny"])
    assert {call["config"]["whisper_model"] for call in fake_transcribe} == {"openai/whisper-tiny"}
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == markdown
    rows = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["runs"]
    assert [row["beam_size"] for row in rows] == [1, 5]
    assert rows[0]["deletions"] > 0 and rows[1]["wer"] == 0
    assert Words.load(tmp_path / "ami_sample" / "beam_5").words
