"""R2, oracle voice detection (#6): silence wherever the reference has no speech.

It only removes the false alarms of the network. It does not add the speech that the network
missed: that would need to know who talks, which is already the information of R3.
"""

from __future__ import annotations

from dataclasses import replace

from src.core.contracts import Segmentation, Turns

from .reference_activity import reference_activity


def oracle_speech(segmentation: Segmentation, reference: Turns) -> Segmentation:
    """R2: the network's segmentation, silenced where nobody really talks.

    - ``segmentation``: output of the network (phase 1);
    - ``reference``: true turns of the recording.

    Returns a :class:`Segmentation` with the timing of ``segmentation``. Its ``b`` and ``s`` are 0
    in the frames where nobody talks in the reference, and the same as the network's elsewhere.
    """
    # who really talks in every frame of every window, (C, F, P)
    activity = reference_activity(segmentation, reference)
    # True where at least one person really talks, (C, F, 1): the last axis has size 1 so that it
    # applies to every local speaker of the frame
    speech = activity.any(axis=2, keepdims=True)
    # multiplying by False (0) silences a frame, and by True (1) leaves it as it was
    return replace(segmentation, s=segmentation.s * speech, b=segmentation.b * speech)
