"""Phase 2 (#7): one speaker embedding per (window, local speaker), on clean speech.

Design doc §3.2 eqs. (2)-(3), Key idea 2. Reference: pyannote 3.4.0,
``SpeakerDiarization.get_embeddings`` (pipelines/speaker_diarization.py) and
``PyannoteAudioPretrainedSpeakerEmbedding`` (pipelines/speaker_verification.py).

Steps, for every window c and local speaker k:

1. mask ``m^(w,k)``: the frames where k speaks (``b[c, :, k]``), minus the frames where another
   local speaker also speaks (``exclude_overlap``). When fewer than ``F_min + 1`` clean frames
   are left, the full mask is used instead (``full_mask_fallback``), as pyannote does;
2. the 10 s of audio of window c (zero-padded past the end of the file) go through WeSpeaker
   ResNet34, whose statistics pooling weights each feature frame by the mask (the network
   stretches the segmentation frames to its own with nearest-neighbour interpolation);
3. ``n_wk[c, k]`` = number of frames of the mask actually used.

Local speakers that never speak in the window (and, without the fallback, those whose clean
speech is too short) are not computed: their embedding is NaN and ``n_wk`` is 0.

The network is used as is (not retrained). torch and pyannote are imported inside the functions,
so the fast tests (CI, no models) can import this module without them.
"""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from functools import cache
from typing import Any

import numpy as np

EMBEDDING_DIM = 256  # WeSpeaker ResNet34


# --- 1. masks (pure numpy) ---------------------------------------------------------------


def min_num_frames(num_frames: int, window_samples: int, min_num_samples: int) -> int:
    """``F_min``: segmentation frames that hold the shortest audio the network accepts.

    Same formula as pyannote: ``ceil(F * min_num_samples / window_samples)``.
    With 589 frames per 10 s window and WeSpeaker's 400 samples (25 ms) -> 2 frames.
    """
    return math.ceil(num_frames * min_num_samples / window_samples)


def embedding_masks(
    b: np.ndarray,
    min_frames: int,
    exclude_overlap: bool = True,
    full_mask_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask used for each embedding.

    ``b`` is the (C, F, K) 0/1 segmentation. Returns ``(masks, n_wk, compute)``:

    - ``masks`` (C, K, F) float32: frame weights given to the network for ``e[c, k]``;
    - ``n_wk`` (C, K) int32: frames in that mask (0 when nothing is computed);
    - ``compute`` (C, K) bool: which embeddings are computed (the rest are NaN).

    With ``exclude_overlap`` the clean mask is used when it has more than ``min_frames`` frames
    (pyannote's strict ``>``); otherwise the full mask if ``full_mask_fallback``, or nothing.
    Without ``exclude_overlap`` every embedding uses the full mask.
    """
    full = np.transpose(b, (0, 2, 1)).astype(np.float32)  # (C, K, F)
    n_full = full.sum(axis=-1)

    if exclude_overlap:
        clean = full * (full.sum(axis=1, keepdims=True) < 2)  # drop frames with >= 2 speakers
        n_clean = clean.sum(axis=-1)
        use_clean = n_clean > min_frames
    else:
        clean, n_clean = full, n_full
        use_clean = np.ones(n_full.shape, dtype=bool)

    masks = np.where(use_clean[..., None], clean, full)
    n_wk = np.where(use_clean, n_clean, n_full)

    compute = n_full > 0  # silent local speakers are never embedded
    if exclude_overlap and not full_mask_fallback:
        compute &= use_clean

    n_wk = np.where(compute, n_wk, 0).astype(np.int32)
    return masks, n_wk, compute


# --- 2. audio of each window -------------------------------------------------------------


def crop_window(
    waveform: np.ndarray, sample_rate: int, start: float, duration: float
) -> np.ndarray:
    """``duration`` seconds of audio from ``start``, zero-padded past the end (float32).

    Same sample arithmetic as pyannote's ``Audio.crop(..., duration=duration, mode="pad")``:
    first sample ``floor(start * sr)``, length ``floor(duration * sr)``.
    """
    first = math.floor(start * sample_rate)
    length = math.floor(duration * sample_rate)
    out = np.zeros(length, dtype=np.float32)
    piece = waveform[first : first + length]
    out[: len(piece)] = piece
    return out


# --- 3. the network ----------------------------------------------------------------------


@cache
def load_model(name: str) -> Any:
    """Load the pretrained embedding model ``name`` (downloaded the first time, then cached).

    Token: ``HF_TOKEN`` from the environment, else the one saved by ``huggingface-cli login``.
    Needs ``pip install -e ".[diarization]"`` and access to the model on Hugging Face.
    """
    import torch
    from pyannote.audio import Model

    # Since torch 2.6 torch.load rejects the pyannote 3.x checkpoint classes unless allowlisted.
    if hasattr(torch.serialization, "safe_globals"):
        from pyannote.audio.core.task import Problem, Resolution, Specifications

        allowed = [torch.torch_version.TorchVersion, Specifications, Problem, Resolution]
        context = torch.serialization.safe_globals(allowed)
    else:
        context = nullcontext()
    with context:
        model = Model.from_pretrained(name, use_auth_token=os.environ.get("HF_TOKEN") or None)

    if model is None:  # pyannote prints a message and returns None instead of raising
        raise RuntimeError(
            f"Could not load '{name}'. Accept its conditions at https://hf.co/{name} "
            "and set HF_TOKEN or run `huggingface-cli login`."
        )
    model.eval()
    return model


@cache
def min_num_samples(model: Any) -> int:
    """Shortest input (in samples) the network accepts, found by bisection as pyannote does."""
    import warnings

    import torch

    sample_rate = model.audio.sample_rate
    lower, upper = 2, round(0.5 * sample_rate)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # too-short inputs warn before they fail
        while lower + 1 < upper:
            middle = (lower + upper) // 2
            try:
                model(torch.randn(1, 1, middle))
                upper = middle
            except Exception:
                lower = middle
    return upper


def run_model(
    model: Any,
    waveform: np.ndarray,
    sample_rate: int,
    window_starts: np.ndarray,
    window_duration: float,
    masks: np.ndarray,
    compute: np.ndarray,
    batch_size: int = 32,
) -> np.ndarray:
    """Embeddings (C, K, D) float32 of the ``compute`` pairs; NaN elsewhere.

    Each pair (c, k) is the audio of window c with frame weights ``masks[c, k]``. Pairs are sent
    ``batch_size`` at a time (speed and memory only: each embedding is independent).
    """
    import warnings

    import torch

    C, K, _ = masks.shape
    out = np.full((C, K, EMBEDDING_DIM), np.nan, dtype=np.float32)
    pairs = np.argwhere(compute)  # (n, 2) rows (c, k), window by window

    with torch.inference_mode():
        for first in range(0, len(pairs), batch_size):
            batch = pairs[first : first + batch_size]
            audio = np.stack(
                [
                    crop_window(waveform, sample_rate, window_starts[c], window_duration)
                    for c, _ in batch
                ]
            )
            weights = np.stack([masks[c, k] for c, k in batch])
            with warnings.catch_warnings():  # "Mismatch between frames and weights": expected
                warnings.simplefilter("ignore")
                emb = model(torch.from_numpy(audio)[:, None, :], weights=torch.from_numpy(weights))
            out[batch[:, 0], batch[:, 1]] = emb.cpu().numpy()
    return out
