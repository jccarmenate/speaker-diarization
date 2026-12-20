"""Whisper transcription of the speech regions (the WhisperX approach).

Whisper (Radford et al., 2022) is a multilingual encoder-decoder: the encoder reads the log-Mel
spectrogram of up to 30 s of audio, the decoder writes the text token by token. Each speech region
(at most 30 s, see :mod:`src.asr.regions`) is transcribed on its own, so Whisper never sees the
silences between them, where it tends to invent text.

- **Language.** Fixed when known (``language: "es"``): Whisper is told the language instead of
  guessing it. With ``language: null`` it is detected once, on the longest region, and then fixed
  for the whole recording (the CTC model of the alignment also depends on it).
- **Decoding.** ``beam_size: 1`` is greedy decoding (the most probable token at each step);
  ``beam_size: 5`` is beam search, which keeps the 5 best partial transcripts and returns the best
  complete one: usually better text, about twice as slow.

The text is split into words on whitespace; punctuation stays attached to its word (the Words
contract keeps it), and a token made only of punctuation (``"..."``, ``"¿"``) is glued to its
neighbour. Word times do not come from Whisper but from the CTC alignment.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.core.contracts import Audio

Region = tuple[float, float]
Transcriber = Callable[[np.ndarray], str]  # 16 kHz mono samples -> text


@dataclass(frozen=True)
class RegionText:
    """What Whisper wrote for one speech region (absolute seconds)."""

    start: float
    end: float
    text: str

    def words(self) -> list[str]:
        return split_words(self.text)


class WhisperTranscriber:
    """Whisper with a fixed model, language and beam size; the model is loaded on first use."""

    def __init__(self, model_name: str, language: str | None, beam_size: int, sample_rate: int):
        if not isinstance(beam_size, int) or beam_size < 1:
            raise ValueError(f"beam_size must be an integer >= 1 (1 = greedy), got {beam_size!r}")
        self.model_name = model_name
        self.language = language
        self.beam_size = beam_size
        self.sample_rate = sample_rate

    def __call__(self, samples: np.ndarray) -> str:
        import torch

        processor, model = _load_whisper(self.model_name)
        features = self._features(processor, model, samples)
        with torch.inference_mode():
            ids = model.generate(
                features, language=self.language, task="transcribe", num_beams=self.beam_size
            )
        text = processor.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return text.strip()

    def detect_language(self, samples: np.ndarray) -> str:
        """Language code ("es", "en"...) that Whisper hears in ``samples``."""
        import torch

        processor, model = _load_whisper(self.model_name)
        with torch.inference_mode():
            token = model.detect_language(self._features(processor, model, samples))[0]
        return processor.tokenizer.decode([int(token)]).strip("<|>")

    def _features(self, processor, model, samples: np.ndarray):
        inputs = processor(samples, sampling_rate=self.sample_rate, return_tensors="pt")
        return inputs.input_features.to(model.device, model.dtype)


def whisper_from_config(config: dict, sample_rate: int) -> WhisperTranscriber:
    """:class:`WhisperTranscriber` with the ``asr`` section of configs/pipeline.yaml."""
    return WhisperTranscriber(
        config["whisper_model"], config["language"], config["beam_size"], sample_rate
    )


def whisper_regions(
    audio: Audio, regions: Sequence[Region], config: dict
) -> tuple[str | None, list[RegionText]]:
    """Transcribe ``regions`` with the Whisper of ``config`` (``asr`` section).

    Returns the language used (detected on the longest region when ``config["language"]`` is
    null; None only if there is nothing to transcribe) and the text of every region.
    """
    whisper = whisper_from_config(config, audio.sample_rate)
    if whisper.language is None and regions:
        whisper.language = whisper.detect_language(region_samples(audio, longest_region(regions)))
    return whisper.language, transcribe_regions(audio, regions, whisper)


def region_samples(audio: Audio, region: Region) -> np.ndarray:
    """Samples of ``audio`` inside ``region`` (seconds), clipped to the recording."""
    start, end = (round(t * audio.sample_rate) for t in region)
    return audio.waveform[max(0, start) : max(0, end)]


def longest_region(regions: Sequence[Region]) -> Region:
    return max(regions, key=lambda region: region[1] - region[0])


def transcribe_regions(
    audio: Audio, regions: Sequence[Region], transcriber: Transcriber
) -> list[RegionText]:
    """Run ``transcriber`` on every region; empty regions give an empty text."""
    result = []
    for start, end in regions:
        samples = region_samples(audio, (start, end))
        text = transcriber(samples) if samples.size else ""
        result.append(RegionText(start, end, text))
    return result


def split_words(text: str) -> list[str]:
    """Whitespace words of ``text``; punctuation-only tokens are glued to their neighbour
    (``"hola ..."`` -> ``["hola..."]``, ``"¿ qué"`` -> ``["¿qué"]``)."""
    words: list[str] = []
    pending = ""  # punctuation before the first word
    for token in text.split():
        if not any(char.isalnum() for char in token):
            if words:
                words[-1] += token
            else:
                pending += token
            continue
        words.append(pending + token)
        pending = ""
    return words


@lru_cache(maxsize=2)
def _load_whisper(model_name: str):
    """Processor and model, loaded once per process (on the GPU if there is one)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device).eval()
    return processor, model
