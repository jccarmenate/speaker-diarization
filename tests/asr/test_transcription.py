"""Tests of the whole ASR branch (regions -> Whisper -> CTC alignment -> Words).

The fast tests replace Whisper and the CTC model with fakes; the slow ones load the models of
configs/pipeline.yaml.
"""

import difflib
from types import SimpleNamespace

import numpy as np
import pytest

from src.asr import transcribe
from src.asr import transcription as module
from src.asr.text import normalize_words
from src.asr.wav2vec import CtcModel, Emissions, ctc_model_name, receptive_field
from src.asr.whisper import RegionText
from src.core.contracts import Word

VOCAB = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4}


def emissions(labels, frame_duration=0.02, p=0.9):
    """Emissions where frame t gives probability ``p`` to ``labels[t]``."""
    probs = np.full((len(labels), len(VOCAB)), (1 - p) / (len(VOCAB) - 1))
    probs[np.arange(len(labels)), labels] = p
    return Emissions(np.log(probs), frame_duration, VOCAB, blank=0, delimiter="|")


def test_words_of_region_uses_ctc_times_and_interpolates_the_rest():
    region = RegionText(10.0, 10.2, "ab, 20 c.")
    # frames:      0  1  2  3  4  5  6  7  8  9      ("ab" | "c"; "20" has no known character)
    labels = [0, 2, 3, 0, 1, 0, 4, 4, 0, 0]
    words = module.words_of_region(region, emissions(labels))
    assert words == [
        Word("ab,", 10.02, 10.06, conf=0.9),
        Word("20", 10.06, 10.12, conf=None, interpolated=True),
        Word("c.", 10.12, 10.16, conf=0.9),
    ]


def test_region_without_emissions_is_all_interpolated():
    words = module.words_of_region(RegionText(1.0, 1.01, "uh oh"), None)
    assert [(w.start, w.end, w.conf, w.interpolated) for w in words] == [
        (1.0, 1.005, None, True),  # same length: half of the region each
        (1.005, 1.01, None, True),
    ]


def test_times_stay_inside_the_region():
    # 10 frames of 21 ms = 0.21 s for a 0.2 s region: the last frame must not go past 10.2
    words = module.words_of_region(RegionText(10.0, 10.2, "c"), emissions([0] * 9 + [4], 0.021))
    assert words[0].end == 10.2


@pytest.fixture
def fakes(monkeypatch):
    """Whisper and the CTC model replaced by fakes; records the calls."""
    calls = {"whisper": [], "ctc": []}
    state = {"language": "en", "texts": None}

    def whisper_regions(audio, regions, config):
        calls["whisper"].append(len(regions))
        texts = state["texts"]
        if texts is None:
            texts = [RegionText(start, end, "ab 20 cab.") for start, end in regions]
        return state["language"], texts

    def fake_emissions(self, samples):
        calls["ctc"].append(self.model_name)
        n_frames = samples.size // 320
        uniform = np.full((n_frames, len(VOCAB)), -np.log(len(VOCAB)))
        return Emissions(uniform, 0.02, VOCAB, blank=0, delimiter="|")

    monkeypatch.setattr(module, "whisper_regions", whisper_regions)
    monkeypatch.setattr(CtcModel, "emissions", fake_emissions)
    return SimpleNamespace(calls=calls, state=state)


def test_transcribe_gives_valid_words(sample, cfg, fakes):
    config = cfg("asr") | {"language": "en"}
    words = transcribe(sample.audio, sample.reference_turns, config)
    words.validate()
    n_regions = fakes.calls["whisper"][0]
    assert (words.uri, words.language) == (sample.audio.uri, "en")
    assert fakes.calls["ctc"] == [config["ctc_model"]["en"]] * n_regions
    assert [w.word for w in words.words] == ["ab", "20", "cab."] * n_regions
    assert [w.interpolated for w in words.words] == [False, True, False] * n_regions
    assert all(w.speaker is None for w in words.words)


def test_unknown_language_fails_before_whisper(sample, cfg, fakes):
    with pytest.raises(ValueError, match="no CTC model for language 'fr'"):
        transcribe(sample.audio, sample.reference_turns, cfg("asr") | {"language": "fr"})
    assert fakes.calls["whisper"] == []


def test_detected_language_needs_a_ctc_model(sample, cfg, fakes):
    fakes.state["language"] = "fr"
    with pytest.raises(ValueError, match="no CTC model for language 'fr'"):
        transcribe(sample.audio, sample.reference_turns, cfg("asr") | {"language": None})


def test_invalid_interpolation_method_fails_before_whisper(sample, cfg, fakes):
    config = cfg("asr") | {"interpolation_fallback": "nearest"}
    with pytest.raises(ValueError, match="interpolation_fallback"):
        transcribe(sample.audio, sample.reference_turns, config)
    assert fakes.calls["whisper"] == []


def test_nothing_said(sample, cfg, fakes):
    fakes.state.update(language=None, texts=[RegionText(0.0, 1.0, "...")])
    words = transcribe(sample.audio, sample.reference_turns, cfg("asr") | {"language": None})
    assert (words.language, words.words) == ("und", [])
    assert fakes.calls["ctc"] == []  # the CTC model is not even loaded


def test_ctc_model_per_language(cfg):
    config = cfg("asr")
    assert ctc_model_name(config, "es") == config["ctc_model"]["es"]
    assert config["language"] in config["ctc_model"]
    assert all(isinstance(name, str) and name for name in config["ctc_model"].values())


def test_receptive_field_of_wav2vec2():
    wav2vec2 = SimpleNamespace(
        conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2)
    )
    assert receptive_field(wav2vec2) == 400  # 25 ms at 16 kHz


@pytest.mark.slow
def test_ctc_emissions_of_the_sample(sample, cfg):
    model = CtcModel(ctc_model_name(cfg("asr"), "en"), sample.audio.sample_rate)
    result = model.emissions(sample.audio.waveform[: 16_000 * 2])
    assert result.log_probs.shape[0] == pytest.approx(100, abs=1)  # 50 frames per second
    assert result.frame_duration == pytest.approx(0.02, abs=1e-3)
    assert np.allclose(np.exp(result.log_probs).sum(axis=1), 1.0, atol=1e-4)
    assert result.delimiter in result.vocabulary
    assert model.emissions(sample.audio.waveform[:100]) is None  # shorter than one frame


def start_errors(reference, hypothesis):
    """|start difference| (s) of the aligned hypothesis words that match a reference word, in
    order (the words both texts share, found as with ``diff``)."""

    def single_tokens(words):
        pairs = [(normalize_words(w.word, "en"), w) for w in words]
        return [(tokens[0], w) for tokens, w in pairs if len(tokens) == 1]

    ref, hyp = single_tokens(reference.words), single_tokens(hypothesis.words)
    matcher = difflib.SequenceMatcher(a=[t for t, _ in ref], b=[t for t, _ in hyp], autojunk=False)
    return np.array(
        [
            abs(hyp[block.b + k][1].start - ref[block.a + k][1].start)
            for block in matcher.get_matching_blocks()
            for k in range(block.size)
            if not hyp[block.b + k][1].interpolated
        ]
    )


@pytest.mark.slow
def test_word_times_match_the_reference(sample, cfg):
    """Word starts close to AMI's: with whisper-small, median 58 ms and 96 % within 200 ms."""
    config = cfg("asr") | {"language": "en"}  # the committed sample is English (AMI)
    words = transcribe(sample.audio, sample.reference_turns, config)
    errors = start_errors(sample.reference_words, words)
    assert len(errors) >= 100, f"only {len(errors)} words matched the reference"
    assert np.median(errors) <= 0.1, f"median start error {np.median(errors):.3f} s"
    assert np.mean(errors <= 0.2) >= 0.9, f"{np.mean(errors <= 0.2):.0%} of starts within 200 ms"
