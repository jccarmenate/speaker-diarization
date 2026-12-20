"""Step 0 of the reconstruction (#5): place every window on one global frame grid.

Each window has its own F frames (589 in the mock), numbered 0..F-1 inside the window. The windows
overlap (10 s every 1 s), so one moment of the recording is covered by up to 10 windows. This step
numbers the frames of the whole recording (global frames 0..T-1) and says where each window falls
on them, so the next steps can add the windows up frame by frame.

Reference: pyannote 3.4.0, ``pyannote/audio/core/inference.py``, ``Inference.aggregate``.
"""

from __future__ import annotations

import numpy as np


def window_offsets(window_starts: np.ndarray, frame_step: float) -> np.ndarray:
    """(C,) int: global frame where each window starts.

    - ``window_starts`` (C,): start of every window, in seconds (``Segmentation.window_starts``);
    - ``frame_step``: seconds between two consecutive frames (``Segmentation.frame_step``).

    ``offsets[c] = round((window_starts[c] - window_starts[0]) / frame_step)``, rounding half to
    even as pyannote does (``np.rint``).
    """
    # start of each window counted from the first one, in seconds (mock: 0, 1, 2, ..., 50)
    seconds_from_first = window_starts - window_starts[0]

    # the same in frames: usually not a whole number (mock: 0, 59.26, 118.52, 177.78, ...)
    frames_from_first = seconds_from_first / frame_step

    # nearest whole frame; np.rint rounds half to even, like pyannote (59.26 -> 59, 118.52 -> 119)
    return np.rint(frames_from_first).astype(int)


def num_global_frames(
    window_duration: float, window_step: float, num_windows: int, frame_step: float
) -> int:
    """T: number of global frames of the recording.

    - ``window_duration``: seconds of each window;
    - ``window_step``: seconds between the starts of two consecutive windows;
    - ``num_windows``: C, number of windows;
    - ``frame_step``: seconds between two consecutive frames.

    ``T = round((window_duration + (C - 1) * window_step) / frame_step) + 1``, pyannote's formula.
    """
    # total duration of the recording covered by the windows, in seconds
    total_seconds = window_duration + (num_windows - 1) * window_step

    # global frame that starts where the last window ends
    last_frame = int(np.rint(total_seconds / frame_step))

    # frames are numbered from 0, so 0..last_frame are last_frame + 1 frames
    return last_frame + 1


def overlap_add(values: np.ndarray, offsets: np.ndarray, num_frames: int) -> np.ndarray:
    """Add up the frames of every window on the global grid: (C, F, X) -> (T, X).

    - ``values`` (C, F, X): X numbers per frame of every window (speaker counts, cluster activity);
    - ``offsets`` (C,): global frame where each window starts (:func:`window_offsets`);
    - ``num_frames``: T (:func:`num_global_frames`).

    Window c lands on global frames ``offsets[c] .. offsets[c] + F - 1``. Where windows overlap,
    their values are summed, not averaged: ``Inference.aggregate`` with ``skip_average=True``.
    """
    # C windows, F frames per window, X numbers per frame
    num_windows, frames_per_window, num_values = values.shape

    # one row per global frame, all 0 at the start (float64: long sums do not lose precision)
    total = np.zeros((num_frames, num_values), dtype=np.float64)

    # each window is added at its place: its frame 0 goes to global frame offsets[c]
    for c in range(num_windows):
        first = offsets[c]
        total[first : first + frames_per_window] += values[c]
    return total


def coverage(offsets: np.ndarray, frames_per_window: int, num_frames: int) -> np.ndarray:
    """(T,) int: number of windows that cover each global frame (|W_f| in the design doc).

    - ``offsets`` (C,): global frame where each window starts (:func:`window_offsets`);
    - ``frames_per_window``: F, frames of each window;
    - ``num_frames``: T (:func:`num_global_frames`).
    """
    # every frame of every window counts 1: (C, F, 1)
    ones = np.ones((len(offsets), frames_per_window, 1))

    # adding them up on the global grid counts the windows over each frame
    return overlap_add(ones, offsets, num_frames)[:, 0].astype(int)
