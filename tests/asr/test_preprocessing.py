"""Fast tests of the audio preprocessing (issue #9): synthetic files, numpy/scipy/soundfile only."""

import importlib.util
import shutil
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from src.asr import preprocess
from src.asr.preprocessing import ffmpeg_executable
from src.core.contracts import SAMPLE_RATE, Audio
from src.core.testing import SAMPLE_DIR

NO_NOISE_REDUCTION = {"noise_reduction": {"enabled": False}}


def tone(freq: float, seconds: float, sr: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_stereo_44k_becomes_mono_16k(tmp_path):
    sr, seconds = 44_100, 2.0
    stereo = np.stack([tone(440, seconds, sr), tone(440, seconds, sr)], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, sr)

    audio = preprocess(path, NO_NOISE_REDUCTION)

    assert isinstance(audio, Audio)
    assert audio.sample_rate == SAMPLE_RATE
    assert audio.waveform.ndim == 1 and audio.waveform.dtype == np.float32
    assert abs(audio.duration - seconds) < 1e-3
    audio.validate()


def test_channels_are_averaged(tmp_path):
    n = SAMPLE_RATE  # 1 s, already at 16 kHz: no resampling involved
    stereo = np.stack([np.full(n, 0.5), np.full(n, 0.1)], axis=1).astype(np.float32)
    path = tmp_path / "constant.wav"
    sf.write(path, stereo, SAMPLE_RATE, subtype="FLOAT")

    audio = preprocess(path, NO_NOISE_REDUCTION)

    np.testing.assert_allclose(audio.waveform, 0.3, atol=1e-6)


def test_resampling_keeps_the_frequency(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, tone(1000, 1.0, 44_100), 44_100, subtype="FLOAT")

    audio = preprocess(path, NO_NOISE_REDUCTION)

    spectrum = np.abs(np.fft.rfft(audio.waveform))
    peak_hz = np.argmax(spectrum) * SAMPLE_RATE / len(audio.waveform)
    assert abs(peak_hz - 1000) < 2


def test_output_is_clipped_to_unit_range(tmp_path):
    path = tmp_path / "loud.wav"
    sf.write(path, tone(200, 1.0, SAMPLE_RATE, amplitude=1.5), SAMPLE_RATE, subtype="FLOAT")

    audio = preprocess(path, NO_NOISE_REDUCTION)

    assert np.abs(audio.waveform).max() <= 1.0


def test_contract_audio_is_left_unchanged(sample):
    """The committed sample is already mono 16 kHz: preprocessing must not alter it."""
    audio = preprocess(SAMPLE_DIR / Audio.filename, NO_NOISE_REDUCTION)

    assert audio.uri == "ami_sample"
    np.testing.assert_array_equal(audio.waveform, sample.audio.waveform)


def test_uri_has_no_spaces(tmp_path):
    path = tmp_path / "mi grabacion 1.wav"
    sf.write(path, tone(440, 0.5, SAMPLE_RATE), SAMPLE_RATE)

    assert preprocess(path, NO_NOISE_REDUCTION).uri == "mi_grabacion_1"


@pytest.mark.skipif("MP3" not in sf.available_formats(), reason="libsndfile without MP3")
def test_mp3_is_decoded(tmp_path):
    path = tmp_path / "speech.mp3"
    sf.write(path, tone(440, 1.0, 44_100), 44_100, format="MP3")

    audio = preprocess(path, NO_NOISE_REDUCTION)

    assert audio.sample_rate == SAMPLE_RATE
    assert abs(audio.duration - 1.0) < 0.1  # MP3 adds encoder padding


def test_formats_soundfile_cannot_read_go_through_ffmpeg(tmp_path):
    """M4A/AAC (phones, videos) is decoded by the ffmpeg fallback."""
    try:
        ffmpeg = ffmpeg_executable()
    except RuntimeError:
        pytest.skip("no ffmpeg available")
    wav, m4a = tmp_path / "tone.wav", tmp_path / "tone.m4a"
    sf.write(wav, tone(440, 1.0, 44_100), 44_100)
    subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(wav), str(m4a)], check=True)

    audio = preprocess(m4a, NO_NOISE_REDUCTION)

    assert audio.sample_rate == SAMPLE_RATE
    assert abs(audio.duration - 1.0) < 0.1  # AAC adds encoder padding


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess(tmp_path / "missing.wav", NO_NOISE_REDUCTION)


def test_undecodable_file_raises(tmp_path):
    path = tmp_path / "not_audio.wav"
    path.write_text("this is not audio")
    with pytest.raises(RuntimeError, match="not_audio"):
        preprocess(path, NO_NOISE_REDUCTION)


def test_undecodable_file_without_ffmpeg_names_the_file(tmp_path, monkeypatch):
    """Same as CI, where ffmpeg is not installed: the error says which file and how to fix it."""
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # makes the import fail
    monkeypatch.setattr(shutil, "which", lambda name: None)
    path = tmp_path / "not_audio.wav"
    path.write_text("this is not audio")
    with pytest.raises(RuntimeError, match="not_audio.*ffmpeg was not found"):
        preprocess(path, NO_NOISE_REDUCTION)


def test_empty_config_means_no_noise_reduction(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, tone(440, 0.5, SAMPLE_RATE), SAMPLE_RATE, subtype="FLOAT")

    np.testing.assert_array_equal(
        preprocess(path, {}).waveform, preprocess(path, NO_NOISE_REDUCTION).waveform
    )


@pytest.mark.skipif(
    importlib.util.find_spec("noisereduce") is not None, reason="noisereduce is installed"
)
def test_noise_reduction_without_library_fails_loudly(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, tone(440, 0.5, SAMPLE_RATE), SAMPLE_RATE)
    with pytest.raises(ImportError, match="noisereduce"):
        preprocess(path, {"noise_reduction": {"enabled": True}})


def test_noise_reduction_keeps_the_contract(tmp_path):
    pytest.importorskip("noisereduce")
    rng = np.random.default_rng(0)
    noisy = tone(440, 1.0, SAMPLE_RATE) + 0.05 * rng.standard_normal(SAMPLE_RATE)
    path = tmp_path / "noisy.wav"
    sf.write(path, noisy.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")

    audio = preprocess(path, {"noise_reduction": {"enabled": True}})

    audio.validate()
    assert len(audio.waveform) == SAMPLE_RATE
