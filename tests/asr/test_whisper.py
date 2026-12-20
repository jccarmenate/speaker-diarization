"""Tests of the Whisper transcription of speech regions.

The fast tests replace Whisper with a fake transcriber; the slow ones load the model of
configs/pipeline.yaml.
"""

import numpy as np
import pytest

from src.asr.regions import regions_from_config
from src.asr.text import word_error_rate
from src.asr.whisper import (
    RegionText,
    WhisperTranscriber,
    longest_region,
    region_samples,
    split_words,
    transcribe_regions,
    whisper_from_config,
    whisper_regions,
)
from src.core.contracts import Audio


@pytest.fixture
def audio():
    return Audio(waveform=np.zeros(16_000 * 10, dtype=np.float32), uri="silence")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Okay, you wanna integrate.", ["Okay,", "you", "wanna", "integrate."]),
        ("  ¿Qué  tal?  ", ["¿Qué", "tal?"]),
        ("hola ... adiós", ["hola...", "adiós"]),
        ("¿ qué - pasa", ["¿qué-", "pasa"]),
        ("tengo 20 años", ["tengo", "20", "años"]),
        ("...", []),
        ("", []),
    ],
)
def test_split_words(text, expected):
    assert split_words(text) == expected
    assert RegionText(0.0, 1.0, text).words() == expected


def test_region_samples(audio):
    assert region_samples(audio, (1.0, 2.5)).size == 24_000
    assert region_samples(audio, (9.5, 12.0)).size == 8_000  # clipped to the recording


def test_longest_region():
    assert longest_region([(0.0, 1.0), (2.0, 5.0), (6.0, 7.0)]) == (2.0, 5.0)


def test_transcribe_regions_calls_the_transcriber_per_region(audio):
    seen = []

    def fake(samples):
        seen.append(samples.size)
        return f"{samples.size} samples"

    result = transcribe_regions(audio, [(0.0, 1.0), (2.0, 2.5), (11.0, 12.0)], fake)
    assert seen == [16_000, 8_000]  # the region outside the audio is not sent to Whisper
    assert result == [
        RegionText(0.0, 1.0, "16000 samples"),
        RegionText(2.0, 2.5, "8000 samples"),
        RegionText(11.0, 12.0, ""),
    ]


@pytest.mark.parametrize("beam_size", [0, -1, 2.5, "5", None])
def test_invalid_beam_size(beam_size):
    with pytest.raises(ValueError, match="beam_size"):
        WhisperTranscriber("openai/whisper-small", "es", beam_size, 16_000)


def test_whisper_from_config(cfg):
    whisper = whisper_from_config(cfg("asr"), 16_000)  # does not load the model yet
    assert whisper.model_name == cfg("asr")["whisper_model"]
    assert whisper.beam_size == cfg("asr")["beam_size"]


@pytest.fixture
def fake_whisper(monkeypatch):
    """Whisper replaced by fakes that record what they receive."""
    calls = {"detect": [], "transcribe": []}

    def detect(self, samples):
        calls["detect"].append(samples.size)
        return "en"

    def transcribe(self, samples):
        calls["transcribe"].append(self.language)
        return "hello"

    monkeypatch.setattr(WhisperTranscriber, "detect_language", detect)
    monkeypatch.setattr(WhisperTranscriber, "__call__", transcribe)
    return calls


def test_known_language_is_not_detected(audio, cfg, fake_whisper):
    config = cfg("asr") | {"language": "es"}
    language, texts = whisper_regions(audio, [(0.0, 1.0), (2.0, 3.0)], config)
    assert language == "es"
    assert fake_whisper == {"detect": [], "transcribe": ["es", "es"]}
    assert [t.text for t in texts] == ["hello", "hello"]


def test_unknown_language_is_detected_once_on_the_longest_region(audio, cfg, fake_whisper):
    config = cfg("asr") | {"language": None}
    language, _ = whisper_regions(audio, [(0.0, 1.0), (2.0, 5.0), (6.0, 7.0)], config)
    assert language == "en"
    assert fake_whisper == {"detect": [48_000], "transcribe": ["en", "en", "en"]}


def test_nothing_to_transcribe(audio, cfg, fake_whisper):
    assert whisper_regions(audio, [], cfg("asr") | {"language": None}) == (None, [])


@pytest.mark.slow
def test_whisper_on_the_sample(sample, cfg):
    config = cfg("asr") | {"language": "en"}  # the committed sample is English (AMI)
    regions = regions_from_config(sample.turns, config)
    language, texts = whisper_regions(sample.audio, regions, config)
    assert language == "en"
    assert [(t.start, t.end) for t in texts] == regions
    hypothesis = " ".join(t.text for t in texts)
    errors = word_error_rate(sample.reference_words.text(), hypothesis, language="en")
    assert errors.wer <= 0.35, f"WER on the AMI sample = {errors.wer:.1%} ({errors})"


@pytest.mark.slow
def test_whisper_detects_english(sample, cfg):
    config = cfg("asr") | {"language": None}
    whisper = whisper_from_config(config, sample.audio.sample_rate)
    region = longest_region(regions_from_config(sample.turns, config))
    assert whisper.detect_language(region_samples(sample.audio, region)) == "en"
