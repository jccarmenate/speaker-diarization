"""Unit tests for R2, the oracle voice detection (#6). No model.

Small example: one window of 6 frames of 1 s. Ana really talks from 0 s to 2 s and Beto from 4 s to
5 s, so somebody talks in frames 0, 1 and 4, and nobody in frames 2, 3 and 5.
"""

import numpy as np

from src.core.contracts import Segmentation, Turns
from src.core.testing import diarization_error
from src.diarization.oracle import oracle_speech
from src.diarization.oracle.reference_activity import reference_activity
from src.diarization.reconstruction.global_reconstruction import reconstruct

REFERENCE = Turns("x", [(0.0, 2.0, "Ana"), (4.0, 5.0, "Beto")])

# what the network says, one row per local speaker, (K, F) = (3, 6)
NETWORK_B = np.array(
    [
        [1, 1, 1, 0, 0, 0],  # talks on into frame 2, where nobody talks
        [0, 0, 0, 1, 0, 0],  # talks only in frame 3, where nobody talks
        [0, 0, 0, 0, 0, 0],  # silent; nobody says Beto talks in frame 4
    ]
)
NETWORK_S = np.array(
    [
        [0.9, 0.8, 0.7, 0.2, 0.1, 0.1],
        [0.1, 0.1, 0.2, 0.6, 0.3, 0.2],
        [0.0, 0.1, 0.1, 0.1, 0.4, 0.3],
    ],
    dtype=np.float32,
)


def network_output() -> Segmentation:
    """The network's segmentation of the example window."""
    return Segmentation(
        s=NETWORK_S.T[None].copy(),
        b=NETWORK_B.T[None].astype(np.uint8),
        window_starts=np.array([0.0]),
        window_duration=6.0,
        window_step=1.0,
        frame_duration=1.0,
        frame_step=1.0,
    )


def test_silences_every_frame_where_nobody_really_talks():
    """``b`` and ``s`` become 0 in frames 2, 3 and 5, and stay as they were in 0, 1 and 4.

    Nothing is added: Beto talks in frame 4, but the network missed him, so it stays silent.
    """
    oracle = oracle_speech(network_output(), REFERENCE)

    assert oracle.b[0].T.tolist() == [
        [1, 1, 0, 0, 0, 0],  # frame 2 removed
        [0, 0, 0, 0, 0, 0],  # all removed
        [0, 0, 0, 0, 0, 0],  # frame 4 (Beto) is not added
    ]
    silence = [2, 3, 5]
    speech = [0, 1, 4]
    assert (oracle.s[0, silence] == 0).all()
    np.testing.assert_array_equal(oracle.s[0, speech], NETWORK_S.T[speech])


def test_sample_only_removes_false_alarms(sample):
    """On the sample: valid, unchanged where somebody talks, silent elsewhere, less false alarm."""
    network = sample.segmentation
    oracle = oracle_speech(network, sample.reference_turns)
    oracle.validate()
    assert oracle.b.dtype == network.b.dtype and oracle.s.dtype == network.s.dtype
    np.testing.assert_array_equal(oracle.window_starts, network.window_starts)

    speech = reference_activity(network, sample.reference_turns).any(axis=2)  # (C, F)
    np.testing.assert_array_equal(oracle.b[speech], network.b[speech])
    np.testing.assert_array_equal(oracle.s[speech], network.s[speech])
    assert (oracle.b[~speech] == 0).all() and (oracle.s[~speech] == 0).all()

    def false_alarm(segmentation):
        turns = reconstruct(segmentation, sample.embeddings, {})
        return diarization_error(sample.reference_turns, turns)["false_alarm"]

    assert false_alarm(oracle) < false_alarm(network)
