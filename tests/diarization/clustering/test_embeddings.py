"""Fast tests of embeddings.py that need neither torch nor the model: masks, F_min and cropping."""

import numpy as np
import pytest

from src.diarization.clustering.embeddings import crop_window, embedding_masks, min_num_frames


def segmentation(*speakers: str) -> np.ndarray:
    """One window, one string per local speaker: '1' = speaks in that frame. -> (1, F, K) uint8."""
    return np.array([[list(map(int, s)) for s in speakers]], dtype=np.uint8).transpose(0, 2, 1)


def test_min_num_frames_matches_pyannote():
    # 589 frames per 10 s window at 16 kHz, WeSpeaker needs 400 samples -> ceil(1.4725) = 2
    assert min_num_frames(589, 160_000, 400) == 2
    assert min_num_frames(100, 1000, 10) == 1


def test_clean_mask_drops_overlap():
    b = segmentation("11111100", "00001111", "00000000")
    masks, n_wk, compute = embedding_masks(b, min_frames=1)
    assert masks[0, 0].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    assert masks[0, 1].tolist() == [0, 0, 0, 0, 0, 0, 1, 1]
    assert n_wk[0].tolist() == [4, 2, 0]
    assert compute[0].tolist() == [True, True, False]


def test_fallback_to_full_mask_when_clean_is_too_short():
    # speaker 1 has 2 clean frames: not > F_min = 2 -> full mask (4 frames), as pyannote
    b = segmentation("11111100", "00001111")
    masks, n_wk, compute = embedding_masks(b, min_frames=2)
    assert masks[0, 1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert n_wk[0].tolist() == [4, 4]
    assert compute[0].all()


def test_without_fallback_too_short_is_not_computed():
    b = segmentation("11111100", "00001111")
    _, n_wk, compute = embedding_masks(b, min_frames=2, full_mask_fallback=False)
    assert compute[0].tolist() == [True, False]
    assert n_wk[0].tolist() == [4, 0]


def test_without_overlap_exclusion_uses_full_mask():
    b = segmentation("11111100", "00001111")
    masks, n_wk, _ = embedding_masks(b, min_frames=2, exclude_overlap=False)
    assert np.array_equal(masks[0], b[0].T)
    assert n_wk[0].tolist() == [6, 4]


def test_silent_speaker_is_never_computed():
    b = segmentation("00000000", "01100000")
    for exclude in (True, False):
        _, n_wk, compute = embedding_masks(b, min_frames=0, exclude_overlap=exclude)
        assert compute[0].tolist() == [False, True]
        assert n_wk[0].tolist() == [0, 2]


def test_shapes_and_dtypes():
    b = np.random.default_rng(0).integers(0, 2, size=(5, 589, 3)).astype(np.uint8)
    masks, n_wk, compute = embedding_masks(b, min_frames=2)
    assert masks.shape == (5, 3, 589) and masks.dtype == np.float32
    assert n_wk.shape == (5, 3) and n_wk.dtype == np.int32
    assert compute.shape == (5, 3) and compute.dtype == bool
    # n_wk counts the frames of the mask used
    assert np.array_equal(n_wk, np.where(compute, masks.sum(-1), 0))


@pytest.mark.parametrize(
    "start, expected",
    [(0.0, [0, 1, 2, 3]), (0.5, [5, 6, 7, 8]), (0.8, [8, 9, 0, 0]), (1.2, [0, 0, 0, 0])],
)
def test_crop_window_pads_past_the_end(start, expected):
    waveform = np.arange(10, dtype=np.float32)  # 1 s at 10 Hz
    out = crop_window(waveform, sample_rate=10, start=start, duration=0.4)
    assert out.dtype == np.float32
    assert out.tolist() == expected
