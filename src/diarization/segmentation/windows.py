"""Step 1 of the segmentation (#4): split the waveform into sliding windows.

Reference: pyannote 3.4.0, ``pyannote/audio/core/inference.py``, ``Inference.slide``.
"""

from __future__ import annotations

import math

import numpy as np


def split_into_windows(
    waveform: np.ndarray, sample_rate: int, duration: float, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``waveform`` into windows of ``duration`` seconds every ``step`` seconds.

    Returns ``(windows, starts)``, where C is the number of windows:

    - ``windows`` (C, duration * sample_rate): row c holds the samples of window c;
    - ``starts`` (C,): ``starts[c]`` is the time, in seconds, where window c starts.

    As in pyannote, if the end of the audio does not fill a whole window (or the audio is shorter
    than one window), a last window is added with the remaining samples, padded with zeros.

    Example: 60 s at 16 kHz, 10 s windows every 1 s -> 51 windows of 160 000 samples, starts 0..50.

    ``windows`` is a read-only view of the waveform (of a zero-padded copy of it when some audio is
    left over), not one copy per window:
    with 10 s windows every 1 s, a copy per window would take 10 times the audio in memory.
    """
    # 1. Seconds -> samples (the waveform is indexed by sample, not by second)

    # length of one window, in samples (10 s at 16 kHz -> 160 000)
    samples_per_window = math.floor(duration * sample_rate)

    # how far each window moves from the previous one, in samples (1 s at 16 kHz -> 16 000)
    samples_per_step = round(step * sample_rate)

    # length of the whole audio, in samples: one number in `waveform` = one sample
    # (60 s at 16 kHz -> 960 000)
    total_samples = len(waveform)

    # 2. How many windows

    if total_samples >= samples_per_window:
        # latest sample where a full window can still start (60 s audio, 10 s windows -> 50 s)
        latest_start = total_samples - samples_per_window
        # one division gives both answers: how many whole steps fit up to latest_start,
        # and how many samples are left after the last of those steps (60 s -> 50 and 0)
        num_steps, leftover_samples = divmod(latest_start, samples_per_step)
        # windows that fit entirely inside the audio: the one at 0 plus one per step (60 s -> 51)
        num_full_windows = num_steps + 1
        # some audio after the last full window -> it gets one extra, zero-padded window
        audio_left_over = leftover_samples > 0
    else:
        # audio shorter than one window (< 10 s): no full window, one zero-padded window
        num_full_windows = 0
        audio_left_over = True

    # total number of windows returned (C)
    num_windows = num_full_windows + int(audio_left_over)

    # 3. Zero padding, only when some audio is left over

    if audio_left_over:
        # windows are numbered from 0, so the last one is number num_windows - 1, and window
        # number c starts at c * samples_per_step
        last_window_start = (num_windows - 1) * samples_per_step
        # the padded waveform must reach the end of the last window
        padded_length = last_window_start + samples_per_window
        # copy of the waveform with zeros appended at the end (the input is not modified)
        padded_waveform = np.zeros(padded_length, dtype=waveform.dtype)
        padded_waveform[:total_samples] = waveform
    else:
        # every window fits inside the audio: nothing to pad, so no copy is needed
        padded_waveform = waveform

    # 4. Split

    # every window of samples_per_window samples (one per sample), keeping one every step:
    # (C, samples_per_window), a read-only view of padded_waveform (no copies)
    all_windows = np.lib.stride_tricks.sliding_window_view(padded_waveform, samples_per_window)
    windows = all_windows[::samples_per_step][:num_windows]

    # start time of each window, in seconds: 0, step, 2 * step, ...
    starts = np.arange(num_windows) * step
    return windows, starts
