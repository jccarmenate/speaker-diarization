"""P3 — ASR branch and audio preprocessing (owner: AmandaMedina17). Issues #9, #10.

Public entry points of the block. Replace each ``NotImplementedError`` with your implementation
(you can write it in other modules of this package and call it from here). Keep the signatures:
the golden tests (tests/asr/) and the PR sample report call them.
"""

from __future__ import annotations

from pathlib import Path

from src.core.contracts import Audio, Turns, Words

from .preprocessing import preprocess_file
from .transcription import transcribe_audio


def preprocess(path: str | Path, config: dict) -> Audio:
    """Any audio/video file -> mono 16 kHz :class:`Audio`.

    ``config`` is the ``preprocessing`` section of configs/pipeline.yaml.
    See :mod:`src.asr.preprocessing` for the steps.
    """
    return preprocess_file(path, config)


def transcribe(audio: Audio, turns: Turns, config: dict) -> Words:
    """Whisper on the voice regions (``turns.speech_regions()``) + CTC alignment.

    ``config`` is the ``asr`` section of configs/pipeline.yaml.
    See :mod:`src.asr.transcription` for the steps.
    """
    return transcribe_audio(audio, turns, config)
