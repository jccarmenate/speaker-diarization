"""Step 2 of the segmentation (#4): the pretrained network ``pyannote/segmentation-3.0``.

The network is used as is (not retrained). pyannote and torch are imported inside the functions,
so the fast tests (CI, no models) can import this package without them.

Reference: pyannote 3.4.0, ``pyannote/audio/core/model.py`` (``Model.from_pretrained``,
``Model.receptive_field``) and ``pyannote/audio/core/inference.py`` (``Inference.infer``).

Two settings, each read from the environment or else from the project's ``.env`` (``env_value``):

- ``HF_TOKEN``: Hugging Face token. If missing, the one saved by ``huggingface-cli login`` is used.
- ``PYANNOTE_CACHE``: folder for downloaded models (a relative path is taken from the project
  root, e.g. ``PYANNOTE_CACHE=models``). If missing, pyannote's default ``~/.cache/torch/pyannote``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import ROOT

ENV_FILE = ROOT / ".env"


def env_value(key: str, env_file: Path = ENV_FILE) -> str | None:
    """Value of the setting ``key``, wherever each person keeps it.

    1. the environment variable ``key`` (e.g. set by GitHub in integration.yml, or in the terminal);
    2. the ``key=...`` line of the project's ``.env`` file;
    3. ``None`` if it is in neither.
    """
    # 1. environment variable
    value = os.environ.get(key)
    if value:
        return value

    # 2. .env file: look for the line key=..., ignoring comments and surrounding quotes
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == key:
                return value.strip().strip("\"'") or None

    # 3. not defined
    return None


def model_cache_dir(env_file: Path = ENV_FILE) -> Path | None:
    """Folder where models are looked for and, if missing, downloaded: ``PYANNOTE_CACHE``.

    A relative path is taken from the project root (``models`` -> ``<project>/models``).
    ``None`` if it is not defined: then pyannote uses its default, ``~/.cache/torch/pyannote``.
    """
    path = env_value("PYANNOTE_CACHE", env_file)
    if path is None:
        return None
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_model(name: str) -> Any:
    """Load the pretrained model ``name``, downloading it the first time.

    ``name`` is the Hugging Face id from the config (``segmentation.model``):
    ``pyannote/segmentation-3.0``. pyannote looks for it in the cache folder
    (``model_cache_dir``, or its default) and downloads it there only if it is not there yet.

    Needs ``pip install -e ".[diarization]"`` (torch and pyannote) and access to the model on
    Hugging Face: the token in ``HF_TOKEN`` or saved by ``huggingface-cli login``.
    """
    import torch
    from pyannote.audio import Model
    from pyannote.audio.core.task import Problem, Resolution, Specifications

    options: dict[str, Any] = {"use_auth_token": env_value("HF_TOKEN")}

    cache_dir = model_cache_dir()
    if cache_dir is not None:
        options["cache_dir"] = cache_dir

    # Since torch 2.6, torch.load only unpickles plain tensors and types unless told otherwise
    # (weights_only=True). The pyannote 3.x checkpoint also stores these four classes, so they
    # are allowed for this load only; any other object in the file still fails to load.
    checkpoint_classes = [torch.torch_version.TorchVersion, Specifications, Problem, Resolution]
    with torch.serialization.safe_globals(checkpoint_classes):
        model = Model.from_pretrained(name, **options)

    # pyannote does not raise when it cannot download the model: it prints a message and
    # returns None (core/model.py). Fail here with a clear message instead of later.
    if model is None:
        raise RuntimeError(
            f"Could not download '{name}'. Accept its conditions at https://hf.co/{name} "
            "and put your token in .env (HF_TOKEN=hf_...) or run `huggingface-cli login`."
        )

    # inference mode, as pyannote's Inference does (core/inference.py, model.eval())
    model.eval()
    return model


def run_model(model: Any, windows: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Pass the windows (C, samples) through the network, ``batch_size`` windows at a time.

    Returns ``log_probs`` (C, F, P), float32: ``log_probs[c, f, p]`` is the natural logarithm of
    the probability that, in frame f of window c, the situation is powerset class p
    (0 nobody, 1-3 one speaker, 4-6 two speakers; see powerset.py). F = 589 frames, P = 7.
    ``np.exp(log_probs)`` gives the probabilities: the 7 of each frame add up to 1.

    Needs torch (``pip install -e ".[diarization]"``).
    """
    import torch

    # the network runs where the model is (CPU, or GPU if someone moved it there)
    device = getattr(model, "device", torch.device("cpu"))

    batches_output = []

    with torch.inference_mode():
        for first in range(0, len(windows), batch_size):
            # copy just this batch into a normal array (windows is a read-only view of the audio)
            batch = np.array(windows[first : first + batch_size], dtype=np.float32)
            # numpy -> torch, adding the channel axis the network expects:
            # (batch, samples) -> (batch, 1, samples), 1 channel because the audio is mono
            chunks = torch.from_numpy(batch)[:, None, :].to(device)
            # the network: (batch, 1, samples) -> (batch, F, P) log-probabilities
            batches_output.append(model(chunks).cpu().numpy())

    # join the batches back in order: (C, F, P)
    return np.concatenate(batches_output)


def frame_timing(model: Any) -> tuple[float, float, float]:
    """``(start, step, duration)`` of the output frames, in seconds, as the model gives them.

    - ``start``: where frame 0 starts, from the start of the window (0.0 with this model);
    - ``step``: how far each frame moves from the previous one (0.016875 s = 270 samples);
    - ``duration``: how much audio each frame listens to (0.0619375 s = 991 samples).

    pyannote computes them from the sizes of the network's layers and exposes them as
    ``model.receptive_field`` (core/model.py), a ``SlidingWindow`` in seconds.
    """
    frames = model.receptive_field
    return float(frames.start), float(frames.step), float(frames.duration)
