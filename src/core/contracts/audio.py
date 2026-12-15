"""Audio contract — producer P3 (preprocessing) → every block.

Mono waveform at 16 kHz, float32 in [-1, 1], stored as 16-bit PCM WAV. P3 owns the preprocessing
function that converts any input (audio or video) to this format; this contract only defines and
checks the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import soundfile as sf

from .base import Contract, check, check_array
from .mocks import MockContext, mock_builder

SAMPLE_RATE = 16_000


@dataclass
class Audio(Contract):
    waveform: np.ndarray  # (T,) float32
    sample_rate: int = SAMPLE_RATE
    uri: str = ""

    filename: ClassVar[str] = "audio.wav"

    @property
    def duration(self) -> float:
        return len(self.waveform) / self.sample_rate

    def validate(self) -> None:
        c = "Audio"
        check(
            self.sample_rate == SAMPLE_RATE, c, f"sample rate must be 16000, got {self.sample_rate}"
        )
        check_array(c, "waveform", self.waveform, ndim=1, kind="f")
        check(len(self.waveform) > 0, c, "waveform is empty")
        check(bool(np.isfinite(self.waveform).all()), c, "waveform has NaN/inf")
        check(float(np.abs(self.waveform).max()) <= 1.0 + 1e-6, c, "waveform must be in [-1, 1]")

    def _write(self, path: Path) -> None:
        sf.write(path, self.waveform, self.sample_rate, subtype="PCM_16")

    @classmethod
    def _read(cls, path: Path) -> Audio:
        # Multichannel files are not mixed here: validate() rejects them so P3's preprocessing is used.
        waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        return cls(waveform=waveform, sample_rate=sample_rate, uri=path.parent.name)


@mock_builder(Audio)
def make_mock(ctx: MockContext) -> Audio:
    return Audio(waveform=ctx.waveform.astype(np.float32), sample_rate=ctx.sample_rate, uri=ctx.uri)
