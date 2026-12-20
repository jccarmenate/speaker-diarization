"""wav2vec 2.0 CTC emissions for the forced alignment.

A wav2vec 2.0 model fine-tuned with CTC (Baevski et al., 2020) turns the waveform into one frame
every 20 ms (320 samples at 16 kHz) and, for each frame, a probability for every character of its
vocabulary and for the blank. Those log-probabilities are what :mod:`src.asr.alignment` aligns the
text of Whisper on.

The model depends on the language: its vocabulary is the alphabet it was trained on (a Spanish
model knows "ñ" and the accents, an English one only A-Z and the apostrophe). ``asr.ctc_model`` in
configs/pipeline.yaml maps each language code to a model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Emissions:
    """CTC output for a piece of audio, with what the alignment needs to read it."""

    log_probs: np.ndarray  # (frames, classes), log-softmax
    frame_duration: float  # seconds per frame
    vocabulary: Mapping[str, int]  # character -> class id
    blank: int  # class id of the CTC blank
    delimiter: str | None  # word delimiter character ("|"), if the vocabulary has one


class CtcModel:
    """A CTC model from the Hugging Face hub; it is loaded on first use."""

    def __init__(self, model_name: str, sample_rate: int):
        self.model_name = model_name
        self.sample_rate = sample_rate

    def emissions(self, samples: np.ndarray) -> Emissions | None:
        """Emissions of ``samples`` (16 kHz mono), or None if they are too short for one frame."""
        import torch

        processor, model = _load_ctc(self.model_name)
        if samples.size < receptive_field(model.config):
            return None
        inputs = processor(samples, sampling_rate=self.sample_rate, return_tensors="pt")
        with torch.inference_mode():
            logits = model(inputs.input_values.to(model.device)).logits[0]
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        tokenizer = processor.tokenizer
        return Emissions(
            log_probs=log_probs,
            frame_duration=samples.size / self.sample_rate / len(log_probs),
            vocabulary=tokenizer.get_vocab(),
            blank=tokenizer.pad_token_id,  # Hugging Face CTC models use the padding token as blank
            delimiter=getattr(tokenizer, "word_delimiter_token", None),
        )


def ctc_model_name(config: dict, language: str) -> str:
    """CTC model of ``language`` in the ``asr`` section of configs/pipeline.yaml."""
    models = config["ctc_model"]
    if language not in models:
        raise ValueError(
            f"no CTC model for language {language!r}: add it to asr.ctc_model in "
            f"configs/pipeline.yaml (available: {sorted(models)})"
        )
    return models[language]


def receptive_field(model_config) -> int:
    """Samples needed for one output frame: 400 (25 ms) for wav2vec 2.0's convolutional encoder."""
    field, jump = 1, 1
    for kernel, stride in zip(model_config.conv_kernel, model_config.conv_stride):
        field += (kernel - 1) * jump
        jump *= stride
    return field


@lru_cache(maxsize=2)
def _load_ctc(model_name: str):
    """Processor and model, loaded once per process (on the GPU if there is one)."""
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForCTC.from_pretrained(model_name).to(device).eval()
    return processor, model
