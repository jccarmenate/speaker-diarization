"""Step 1 of the reconstruction (#5): K_f, how many speakers talk in each global frame.

Inside one window, the number of local speakers active in a frame is ``b.sum(local speakers)``
(0, 1 or 2). A global frame is covered by several windows, which may disagree; K_f is their mean,
rounded to the nearest integer.

Reference: pyannote 3.4.0, ``pyannote/audio/pipelines/speaker_diarization.py``,
``SpeakerDiarization.speaker_count`` (with ``warm_up=(0, 0)``), which calls ``Inference.trim`` and
``Inference.aggregate`` in ``pyannote/audio/core/inference.py``.
"""

from __future__ import annotations

import numpy as np

from .frame_grid import overlap_add


def speaker_count(
    b: np.ndarray, offsets: np.ndarray, num_frames: int, border_discard: float = 0.0
) -> np.ndarray:
    """(T,) int: K_f, number of active speakers in every global frame.

    - ``b`` (C, F, K) uint8: 1 where local speaker k talks in frame f of window c (``Segmentation``);
    - ``offsets`` (C,): global frame where each window starts (``frame_grid.window_offsets``);
    - ``num_frames``: T, global frames of the recording (``frame_grid.num_global_frames``);
    - ``border_discard``: fraction of each window ignored at each border, pyannote's ``warm_up``
      (0.0 in pyannote 3.1 and in configs/pipeline.yaml).

    K_f is ``np.rint`` of the mean over the windows that cover the frame, which rounds half to even
    like pyannote (1.5 -> 2, 0.5 -> 0). A frame that no window covers gets 0.

    With ``border_discard > 0`` the ignored border frames count neither in the sum nor in the
    number of windows, and every frame keeps its place on the grid. pyannote instead cuts them off
    and moves its grid by ``border_discard * window_duration`` seconds, which is not always a whole
    number of frames: on the mock both give the same K_f for 0.1, and differ in 0.9 % of the frames
    for 0.2.
    """
    # C windows, F frames per window
    num_windows, frames_per_window, _ = b.shape

    # how many local speakers talk in each frame of each window: 0, 1 or 2, (C, F, 1)
    local_count = b.sum(axis=-1, keepdims=True)

    # which frames of each window are used: 1 = used, 0 = ignored border, (C, F, 1)
    used = np.ones((num_windows, frames_per_window, 1))
    border = round(frames_per_window * border_discard)  # frames ignored at each side (0 by default)
    if border > 0:
        used[:, :border] = 0
        used[:, frames_per_window - border :] = 0

    # sum of what the windows say about each global frame, ignored borders excluded, (T,)
    count_sum = overlap_add(local_count * used, offsets, num_frames)[:, 0]

    # how many windows say something about each global frame (with no border, = coverage), (T,)
    num_windows_used = overlap_add(used, offsets, num_frames)[:, 0]

    # mean per window; a frame that no window covers stays 0 (no division by 0)
    mean = np.divide(
        count_sum, num_windows_used, out=np.zeros(num_frames), where=num_windows_used > 0
    )

    # nearest whole number of speakers; np.rint rounds half to even, like pyannote
    return np.rint(mean).astype(int)
