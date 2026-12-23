"""Unit tests for R3, the oracle segmentation (#6). No model.

Small example: one window of 6 frames where four people talk, one more than the network can give.
"""

import numpy as np

from src.core.contracts import Segmentation, Turns
from src.diarization.oracle import oracle_segmentation
from src.diarization.oracle.reference_activity import reference_activity
from src.diarization.oracle.segmentation import limit_overlap, most_talkative

# activity of every person in the window of the example, (F, P) = (6, 4)
ACTIVITY = np.array(
    [
        [0, 1, 0, 0, 0, 0],  # Dani, 1 frame
        [0, 0, 1, 1, 1, 0],  # Carla, 3 frames
        [1, 1, 1, 1, 1, 1],  # Ana, 6 frames
        [1, 1, 1, 1, 0, 0],  # Beto, 4 frames
    ]
).T


def empty_windows(num_windows: int, num_frames: int) -> Segmentation:
    """Windows of frames of 1 s, one every second; only their timing matters, so ``s`` and ``b``
    are empty."""
    return Segmentation(
        s=np.zeros((num_windows, num_frames, 3), dtype=np.float32),
        b=np.zeros((num_windows, num_frames, 3), dtype=np.uint8),
        window_starts=np.arange(float(num_windows)),
        window_duration=float(num_frames),
        window_step=1.0,
        frame_duration=1.0,
        frame_step=1.0,
    )


def test_the_people_who_talk_most_stay_in_the_window():
    """At most K people stay, from most to least talkative; silent people never do."""
    assert most_talkative(ACTIVITY, 3).tolist() == [2, 3, 1]  # Ana, Beto, Carla: Dani is left out

    only_carla = ACTIVITY * [0, 1, 0, 0]
    assert most_talkative(only_carla, 3).tolist() == [1]


def test_at_most_two_people_talk_at_once():
    """In a frame with three people, the one who talks least in the window is silenced."""
    activity = ACTIVITY[:, [2, 3, 1]]  # Ana, Beto, Carla
    assert limit_overlap(activity).T.tolist() == [
        [1, 1, 1, 1, 1, 1],  # Ana
        [1, 1, 1, 1, 0, 0],  # Beto
        [0, 0, 0, 0, 1, 0],  # Carla: silenced in frames 2 and 3, where Ana and Beto talk
    ]


def test_the_one_who_talks_least_is_silenced_not_the_last_in_name_order():
    """R3 silences by how much each person talks, not by the order of the columns (alphabetical).

    Ana is the first column but talks least: in frames 2 and 3, where the three talk, she is the
    one silenced.
    """
    reference = Turns("x", [(0.0, 6.0, "Beto"), (0.0, 4.0, "Carla"), (2.0, 5.0, "Ana")])
    b = oracle_segmentation(empty_windows(1, 6), reference, {"seed": 0}).b[0]

    voices = sorted(b.T.tolist(), reverse=True)  # the order of the local indices is random
    assert voices == [
        [1, 1, 1, 1, 1, 1],  # Beto
        [1, 1, 1, 1, 0, 0],  # Carla
        [0, 0, 0, 0, 1, 0],  # Ana: silenced in frames 2 and 3
    ]


def test_every_window_gets_its_own_random_order():
    """The same person changes local index between windows, and the seed makes it repeatable."""
    template = empty_windows(20, 4)
    ana_always = Turns("x", [(0.0, 30.0, "Ana")])

    b = oracle_segmentation(template, ana_always, {"seed": 0}).b
    assert (b.sum(axis=2) == 1).all()  # one local speaker talks in every frame: Ana
    assert set(b[:, 0].argmax(axis=1)) == {0, 1, 2}  # in some windows she is 0, in others 1 or 2

    np.testing.assert_array_equal(b, oracle_segmentation(template, ana_always, {"seed": 0}).b)
    assert (b != oracle_segmentation(template, ana_always, {"seed": 1}).b).any()


def test_sample_is_a_valid_copy_of_the_reference(sample):
    """On the sample, R3 passes the contract, keeps the grid and only loses what the limits cut."""
    oracle = oracle_segmentation(sample.segmentation, sample.reference_turns, {"seed": 0})
    oracle.validate()
    assert oracle.b.shape == sample.segmentation.b.shape
    np.testing.assert_array_equal(oracle.window_starts, sample.segmentation.window_starts)
    np.testing.assert_array_equal(oracle.s, oracle.b)

    # where the window has 3 people or fewer, the only limit is 2 talking at once
    activity = reference_activity(sample.segmentation, sample.reference_turns)
    few_people = activity.any(axis=1).sum(axis=1) <= 3
    talking = oracle.b.sum(axis=2)
    expected = np.minimum(activity.sum(axis=2), 2)
    np.testing.assert_array_equal(talking[few_people], expected[few_people])
    assert (talking <= expected).all()
