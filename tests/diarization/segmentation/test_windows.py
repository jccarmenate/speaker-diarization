"""Unit tests for step 1 of the segmentation (#4): sliding windows. No model needed."""

import numpy as np
import pytest

from src.diarization.segmentation.windows import split_into_windows

SR = 16_000


def ramp(seconds: float) -> np.ndarray:
    """Waveform whose sample i is i, so each window can be checked against its exact samples."""
    return np.arange(int(seconds * SR), dtype=np.float32)


def test_sample_audio_gives_51_windows(sample, cfg):
    """60 s, 10 s windows every 1 s -> 51 windows, starts 0..50, as in the mock."""
    seg = cfg("segmentation")
    windows, starts = split_into_windows(
        sample.audio.waveform, SR, seg["window_duration_s"], seg["window_step_s"]
    )
    assert windows.shape == (51, 160_000)
    np.testing.assert_allclose(starts, sample.segmentation.window_starts)
    for c in (0, 1, 50):
        np.testing.assert_array_equal(windows[c], sample.audio.waveform[c * SR : c * SR + 160_000])


def test_exact_fit_adds_no_padded_window():
    """12 s: windows at 0, 1 and 2 s end exactly at 12 s, so nothing is padded."""
    windows, starts = split_into_windows(ramp(12), SR, 10.0, 1.0)
    assert windows.shape == (3, 160_000)
    np.testing.assert_allclose(starts, [0, 1, 2])
    np.testing.assert_array_equal(windows[2], ramp(12)[2 * SR :])


def test_leftover_audio_gets_a_zero_padded_last_window():
    """12.5 s: 3 complete windows (0, 1, 2 s) and a 4th at 3 s with 9.5 s of audio + 0.5 s of zeros."""
    wave = ramp(12.5)
    windows, starts = split_into_windows(wave, SR, 10.0, 1.0)
    assert windows.shape == (4, 160_000)
    np.testing.assert_allclose(starts, [0, 1, 2, 3])
    last = windows[3]
    np.testing.assert_array_equal(last[: int(9.5 * SR)], wave[3 * SR :])
    assert not last[int(9.5 * SR) :].any()


def test_audio_shorter_than_one_window():
    """4 s: a single window at 0 s with the 4 s of audio and 6 s of zeros."""
    wave = ramp(4)
    windows, starts = split_into_windows(wave, SR, 10.0, 1.0)
    assert windows.shape == (1, 160_000)
    np.testing.assert_allclose(starts, [0])
    np.testing.assert_array_equal(windows[0, : 4 * SR], wave)
    assert not windows[0, 4 * SR :].any()


@pytest.mark.parametrize("step", [0.5, 2.0])
def test_other_steps(step):
    """The step is configurable (search 0.5-2 s): window c starts at c * step seconds."""
    wave = ramp(30)
    windows, starts = split_into_windows(wave, SR, 10.0, step)
    assert len(windows) == round(20 / step) + 1
    np.testing.assert_allclose(starts, np.arange(len(windows)) * step)
    c = len(windows) - 1
    np.testing.assert_array_equal(
        windows[c], wave[round(c * step * SR) : round(c * step * SR) + 160_000]
    )


def test_input_waveform_is_not_modified():
    wave = ramp(12.5)
    before = wave.copy()
    split_into_windows(wave, SR, 10.0, 1.0)
    np.testing.assert_array_equal(wave, before)
