"""Segmentation contract — producer P1 → consumer P2 (embeddings).

Output of Phase 1 (design doc §3.1, §6.1): for C sliding windows of ``window_duration`` seconds,
F frames per window and K local speakers,

- ``s[c, f, k]`` ∈ [0, 1]: probability that local speaker k is active in frame f of window c
  (speaker marginals of the powerset output);
- ``b[c, f, k]`` ∈ {0, 1}: binarized activity (most probable powerset class, multilabel form).

Frame f of window c covers ``[t, t + frame_duration]`` with
``t = window_starts[c] + frame_start + f * frame_step``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from .base import Contract, check, check_array
from .mocks import MockContext, mock_builder


@dataclass
class Segmentation(Contract):
    s: np.ndarray  # (C, F, K) float32
    b: np.ndarray  # (C, F, K) uint8
    window_starts: np.ndarray  # (C,) seconds
    window_duration: float = 10.0
    window_step: float = 1.0
    frame_start: float = 0.0
    frame_duration: float = 0.0
    frame_step: float = 0.0

    filename: ClassVar[str] = "segmentation.npz"

    @property
    def num_windows(self) -> int:
        return self.s.shape[0]

    @property
    def num_frames(self) -> int:
        return self.s.shape[1]

    @property
    def num_local_speakers(self) -> int:
        return self.s.shape[2]

    def frame_times(self, window: int) -> np.ndarray:
        """Start time (s) of every frame of ``window``."""
        return (
            self.window_starts[window]
            + self.frame_start
            + np.arange(self.num_frames) * self.frame_step
        )

    def validate(self) -> None:
        c = "Segmentation"
        check_array(c, "s", self.s, ndim=3, kind="f")
        check_array(c, "b", self.b, shape=self.s.shape, kind="iub")
        check_array(c, "window_starts", self.window_starts, shape=(self.s.shape[0],), kind="f")
        check(self.s.shape[0] > 0, c, "no windows")
        check(bool(np.isfinite(self.s).all()), c, "`s` has NaN/inf")
        check(
            float(self.s.min()) >= -1e-6 and float(self.s.max()) <= 1 + 1e-6, c, "`s` not in [0, 1]"
        )
        check(bool(np.isin(self.b, (0, 1)).all()), c, "`b` must be binary")
        check(bool((np.diff(self.window_starts) > 0).all()), c, "`window_starts` must increase")
        check(
            self.window_duration > 0 and self.window_step > 0, c, "window duration/step must be > 0"
        )
        # window_starts and window_step describe the same grid: they must not contradict each other
        check(
            bool(np.allclose(np.diff(self.window_starts), self.window_step, atol=1e-6)),
            c,
            f"`window_starts` must advance by `window_step` ({self.window_step} s)",
        )
        check(self.frame_duration > 0 and self.frame_step > 0, c, "frame duration/step must be > 0")

    def _write(self, path: Path) -> None:
        np.savez_compressed(
            path,
            s=self.s.astype(np.float32),
            b=self.b.astype(np.uint8),
            window_starts=self.window_starts.astype(np.float64),
            meta=np.array(
                [
                    self.window_duration,
                    self.window_step,
                    self.frame_start,
                    self.frame_duration,
                    self.frame_step,
                ]
            ),
        )

    @classmethod
    def _read(cls, path: Path) -> Segmentation:
        with np.load(path) as z:
            wd, ws, fs, fd, fst = (float(x) for x in z["meta"])
            return cls(
                s=z["s"],
                b=z["b"],
                window_starts=z["window_starts"],
                window_duration=wd,
                window_step=ws,
                frame_start=fs,
                frame_duration=fd,
                frame_step=fst,
            )


@mock_builder(Segmentation)
def make_mock(ctx: MockContext) -> Segmentation:
    return Segmentation(
        s=ctx.seg_soft,
        b=ctx.seg_hard,
        window_starts=ctx.window_starts,
        window_duration=ctx.window_duration,
        window_step=ctx.window_step,
        frame_start=ctx.frame_start,
        frame_duration=ctx.frame_duration,
        frame_step=ctx.frame_step,
    )
