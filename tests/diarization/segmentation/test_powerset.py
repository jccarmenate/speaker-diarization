"""Tests of powerset.py: the table that translates the 7 situations into the 3 local speakers."""

import numpy as np
import pytest

from src.diarization.segmentation.powerset import powerset_mapping, to_s_and_b

# the table of pyannote 3.4.0 (utils/powerset.py, Powerset.build_mapping), in its order
PYANNOTE_TABLE = [
    [0, 0, 0],  # nobody
    [1, 0, 0],  # only A
    [0, 1, 0],  # only B
    [0, 0, 1],  # only C
    [1, 1, 0],  # A and B
    [1, 0, 1],  # A and C
    [0, 1, 1],  # B and C
]


def test_default_table_is_pyannotes_in_the_same_order():
    mapping = powerset_mapping()
    assert mapping.shape == (7, 3)
    assert mapping.dtype == np.uint8
    assert mapping.tolist() == PYANNOTE_TABLE


@pytest.mark.parametrize(
    ("num_speakers", "max_simultaneous", "rows"),
    [
        (3, 2, 7),  # 1 nobody + 3 alone + 3 pairs
        (3, 3, 8),  # + the three together
        (4, 2, 11),  # 1 + 4 alone + 6 pairs
        (2, 1, 3),  # nobody, only A, only B
    ],
)
def test_other_sizes(num_speakers, max_simultaneous, rows):
    mapping = powerset_mapping(num_speakers, max_simultaneous)
    assert mapping.shape == (rows, num_speakers)
    assert len({tuple(row) for row in mapping.tolist()}) == rows  # no repeated rows
    assert mapping.sum(axis=1).max() == max_simultaneous  # never more than allowed at once
    assert list(mapping.sum(axis=1)) == sorted(mapping.sum(axis=1))  # smallest groups first


# --- to_s_and_b


def as_log_probs(*frames: list[float]) -> np.ndarray:
    """(1, F, 7) network-like output from the probabilities of the 7 classes of each frame."""
    return np.log(np.array([frames], dtype=np.float32))


def test_example_frame():
    #            nobody  A     B     C      A+B   A+C    B+C
    log_probs = as_log_probs([0.05, 0.60, 0.05, 0.001, 0.25, 0.048, 0.001])
    s, b = to_s_and_b(log_probs, powerset_mapping())

    assert s.shape == b.shape == (1, 1, 3)
    assert s.dtype == np.float32 and b.dtype == np.uint8  # the types the contract asks for
    assert s[0, 0] == pytest.approx([0.898, 0.301, 0.050], abs=1e-6)  # A, B, C
    assert b[0, 0].tolist() == [1, 0, 0]  # winner "only A"


def test_b_is_the_winner_not_a_threshold_on_s():
    #   frame 0: "only A" wins (0.40), but B appears in 0.25 + 0.35 -> s(B) = 0.60 and b(B) = 0
    #   frame 1: "only C" wins (0.40), with s(C) = 0.40 + 0.03 + 0.02 = 0.45 and b(C) = 1
    log_probs = as_log_probs(
        [1e-6, 0.40, 0.25, 1e-6, 0.35, 1e-6, 1e-6],
        [0.30, 0.25, 1e-6, 0.40, 1e-6, 0.03, 0.02],
    )
    s, b = to_s_and_b(log_probs, powerset_mapping())

    assert s[0, 0, 1] > 0.5 and b[0, 0].tolist() == [1, 0, 0]
    assert s[0, 1, 2] < 0.5 and b[0, 1].tolist() == [0, 0, 1]


def test_same_s_and_b_as_pyannote_itself():
    # only where pyannote is installed (not in the CI)
    torch = pytest.importorskip("torch")
    powerset = pytest.importorskip("pyannote.audio.utils.powerset").Powerset(3, 2)
    rng = np.random.default_rng(1)
    logits = torch.from_numpy(rng.normal(0, 5, size=(2, 589, 7)).astype(np.float32))
    log_probs = torch.log_softmax(logits, dim=-1)

    s, b = to_s_and_b(log_probs.numpy(), powerset_mapping())
    assert np.allclose(s, powerset.to_multilabel(log_probs, soft=True).numpy(), atol=1e-6)
    assert np.array_equal(b, powerset.to_multilabel(log_probs, soft=False).numpy())
