"""Audio preprocessing: any audio or video file -> :class:`Audio` (mono, 16 kHz).

Steps (design doc §6.1 and Table 2, "Preprocesamiento"):

1. decode the file with soundfile (WAV, FLAC, OGG, MP3, ...) or, if it cannot, with ffmpeg
   (video containers, M4A/AAC, ...);
2. mix all channels down to one by averaging them;
3. resample to 16 kHz with a polyphase filter (``scipy.signal.resample_poly``);
4. optionally reduce noise (``noise_reduction.enabled``): an experimental factor, whose net effect
   is measured with MUSAN degradation (§7.2), never assumed;
5. clip to [-1, 1], as the Audio contract requires (resampling and denoising can overshoot).

Regular audio files only need numpy, scipy and soundfile (the light core, also in CI). ffmpeg
(``imageio-ffmpeg`` from the ``asr`` extra, or one on PATH) is only needed for formats soundfile
cannot read, and ``noisereduce`` only when noise reduction is enabled.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.core.contracts import SAMPLE_RATE, Audio


def preprocess_file(path: str | Path, config: dict) -> Audio:
    """Decode ``path``, convert it to mono 16 kHz and return a validated :class:`Audio`.

    ``config`` is the ``preprocessing`` section of configs/pipeline.yaml.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"preprocess: {path} does not exist")

    data, sample_rate = load_audio(path)
    waveform = resample(to_mono(data), sample_rate, SAMPLE_RATE)

    if (config.get("noise_reduction") or {}).get("enabled", False):
        waveform = reduce_noise(waveform, SAMPLE_RATE)
    waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    audio = Audio(waveform=waveform, sample_rate=SAMPLE_RATE, uri=recording_uri(path))
    audio.validate()

    return audio


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode ``path`` as float32 samples of shape (samples, channels) plus its sample rate."""
    try:
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except RuntimeError:  # soundfile.LibsndfileError: format not supported by libsndfile
        return _decode_with_ffmpeg(path)

    return data, int(sample_rate)


def to_mono(data: np.ndarray) -> np.ndarray:
    """Average the channels of a (samples, channels) array into a (samples,) array."""
    return data.mean(axis=1, dtype=np.float32)


def resample(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling from ``orig_sr`` to ``target_sr`` Hz (no-op if they are equal)."""
    if orig_sr == target_sr:
        return waveform.astype(np.float32)
    g = gcd(orig_sr, target_sr)
    return resample_poly(waveform, target_sr // g, orig_sr // g).astype(np.float32)


def reduce_noise(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Spectral-gating noise reduction (``noisereduce``). Fails loudly if it is not installed."""
    try:
        import noisereduce as nr
    except ImportError as error:
        # Never fall back silently: an experiment "with noise reduction" must really use it.
        raise ImportError(
            "preprocessing.noise_reduction.enabled is true but `noisereduce` is not installed: "
            'pip install -e ".[asr]"'
        ) from error
    return nr.reduce_noise(y=waveform, sr=sample_rate).astype(np.float32)


def recording_uri(path: Path) -> str:
    """Recording id: the file name without extension, spaces replaced (RTTM forbids them).

    A contract file (``<uri>/audio.wav``) keeps the name of its folder, as ``Audio.load`` does.
    """
    name = path.parent.name if path.name == Audio.filename else path.stem
    return re.sub(r"\s+", "_", name.strip()) or "recording"


def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode with ffmpeg to a temporary float WAV (original rate and channels) and read it."""
    try:
        ffmpeg = ffmpeg_executable()
    except RuntimeError as error:
        raise RuntimeError(f"preprocess: cannot decode {path}: {error}") from error
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "decoded.wav"
        cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(path)]
        cmd += ["-vn", "-acodec", "pcm_f32le", str(out)]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode != 0 or not out.exists():
            message = result.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"preprocess: cannot decode {path}: {message}")
        data, sample_rate = sf.read(out, dtype="float32", always_2d=True)
    return data, int(sample_rate)


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError(
                "soundfile cannot read it and ffmpeg was not found; install the asr extra "
                '(pip install -e ".[asr]") or put ffmpeg on PATH'
            ) from None
        return exe
