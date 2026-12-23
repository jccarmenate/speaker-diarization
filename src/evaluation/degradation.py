"""Controlled degradation: MUSAN noise added at fixed SNRs (#15, design doc §7.2).

The SNR is measured over the reference speech regions, so silences do not dilute it. Each
degraded recording is written in the contract layout (``<uri>/audio.wav`` + reference files), so
the pipeline and ``scripts/compare_systems.py`` read it like any other set.
"""

from __future__ import annotations

import json
import zlib
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.core.contracts import Turns

from .corpora import DATA_ROOT, Recording

SNRS_DB = (20, 10, 5, 0)


def musan_noises(root: str | Path = DATA_ROOT / "musan") -> list[Path]:
    """The MUSAN ``noise`` subset (speech and music are not used as degradation)."""
    return sorted((Path(root) / "noise").rglob("*.wav"))


def speech_mask(turns: Turns, n: int, sample_rate: int) -> np.ndarray:
    """Boolean mask of the samples covered by at least one reference turn."""
    mask = np.zeros(n, dtype=bool)
    for start, end in turns.speech_regions():
        mask[int(start * sample_rate) : int(end * sample_rate)] = True
    return mask


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    active: np.ndarray | None = None,
) -> np.ndarray:
    """``speech`` + a random excerpt of ``noise`` (looped if short) scaled to ``snr_db``.

    Powers are measured over ``active`` samples (speech regions) when given. If the mix clips,
    both signals are scaled down together, which keeps the SNR.
    """
    reps = -(-len(speech) // len(noise)) + 1
    noise = np.tile(noise, reps)
    offset = int(rng.integers(0, len(noise) - len(speech) + 1))
    noise = noise[offset : offset + len(speech)]
    sel = active if active is not None and active.any() else slice(None)
    p_speech, p_noise = np.mean(speech[sel] ** 2), np.mean(noise[sel] ** 2)
    if p_noise == 0:
        raise ValueError("the noise excerpt is silent")
    mixed = speech + noise * np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    peak = np.abs(mixed).max()
    return (mixed / peak if peak > 1 else mixed).astype(np.float32)


def degrade(
    rec: Recording, noises: list[Path], snr_db: float, out_dir: str | Path, seed: int = 0
) -> Path:
    """Write ``rec`` mixed with one MUSAN noise at ``snr_db`` to ``out_dir/<uri>/``.

    The noise file and offset depend only on (seed, uri, snr), so the sets are reproducible.
    """
    speech, sr = sf.read(rec.audio, dtype="float32", always_2d=False)
    if speech.ndim != 1:
        raise ValueError(f"{rec.audio}: expected mono audio (run the P3 preprocessing first)")
    rng = np.random.default_rng([seed, zlib.crc32(f"{rec.uri}:{snr_db}".encode())])
    noise_path = noises[int(rng.integers(len(noises)))]
    noise, noise_sr = sf.read(noise_path, dtype="float32", always_2d=False)
    if noise.ndim > 1:
        noise = noise.mean(1)
    if noise_sr != sr:
        g = gcd(sr, noise_sr)
        noise = resample_poly(noise, sr // g, noise_sr // g).astype(np.float32)
    active = speech_mask(rec.turns, len(speech), sr) if rec.turns else None

    folder = Path(out_dir) / rec.uri
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / "audio.wav", mix_at_snr(speech, noise, snr_db, rng, active), sr, "PCM_16")
    if rec.turns:
        rec.turns.save(folder)
    if rec.words:
        rec.words.save(folder)
    info = {"snr_db": snr_db, "noise": noise_path.name, "seed": seed, "source": str(rec.audio)}
    (folder / "degradation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return folder
