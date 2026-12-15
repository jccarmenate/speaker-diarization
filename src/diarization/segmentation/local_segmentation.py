"""Phase 1 segmentation (#4): calls the steps in order and builds the ``Segmentation``.

1. ``windows.split_into_windows``   split the audio into sliding windows
2. ``model.load_model``             the pretrained neural network, and ``model.frame_timing``: where its
                                    output frames are in time (depends only on the network)
3. ``model.run_model``              network -> 7 powerset classes per frame
4. ``powerset.to_s_and_b``          classes -> probabilities ``s`` and 0/1 ``b``
5. ``Segmentation(...)``            with the window starts and the frame timing
"""

from __future__ import annotations

from src.core.contracts import Audio, Segmentation

from .model import frame_timing, load_model, run_model
from .powerset import powerset_mapping, to_s_and_b
from .windows import split_into_windows


def segment(audio: Audio, config: dict) -> Segmentation:
    """Sliding-window powerset segmentation -> ``s`` and ``b`` (issue #4).

    ``config`` is the ``segmentation`` section of configs/pipeline.yaml
    (``model``, ``window_duration_s``, ``window_step_s``).
    """
    duration = config["window_duration_s"]
    step = config["window_step_s"]

    windows, starts = split_into_windows(audio.waveform, audio.sample_rate, duration, step)
    model = load_model(config["model"])
    frame_start, frame_step, frame_duration = frame_timing(model)
    log_probs = run_model(model, windows)
    s, b = to_s_and_b(log_probs, powerset_mapping())

    return Segmentation(
        s=s,
        b=b,
        window_starts=starts,
        window_duration=duration,
        window_step=step,
        frame_start=frame_start,
        frame_duration=frame_duration,
        frame_step=frame_step,
    )
