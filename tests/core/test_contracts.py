"""Contract tests: every mock is valid, save/load round-trips, and malformed artifacts are rejected."""

from dataclasses import replace

import numpy as np
import pytest

from src.core.contracts import (
    CONTRACTS,
    MOCK_BUILDERS,
    Attributes,
    ClusterScores,
    ContractError,
    ExclusiveTurns,
    IdentityMap,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    Words,
)
from src.core.testing import SAMPLE_DIR, load_sample


@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda c: c.__name__)
def test_every_contract_has_a_mock_builder(contract):
    assert contract in MOCK_BUILDERS, f"register a builder with @mock_builder({contract.__name__})"


@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda c: c.__name__)
def test_mock_is_committed_and_valid(contract):
    path = SAMPLE_DIR / contract.filename
    assert path.exists(), f"missing {path}: run `python scripts/make_mocks.py`"
    contract.load(path)


@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda c: c.__name__)
def test_save_load_round_trip(contract, tmp_path):
    original = contract.load(SAMPLE_DIR)
    loaded = contract.load(original.save(tmp_path))
    for name, value in vars(original).items():
        other = getattr(loaded, name)
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(other, value, rtol=1e-6, atol=1e-6, equal_nan=True)
        elif name == "turns":  # RTTM stores milliseconds
            assert [t.speaker for t in other] == [t.speaker for t in value]
            np.testing.assert_allclose(
                [(t.start, t.end) for t in other], [(t.start, t.end) for t in value], atol=2e-3
            )
        elif name != "uri":
            assert other == value, name


def test_sample_is_consistent():
    s = load_sample()
    seg, emb = s.segmentation, s.embeddings
    assert emb.e.shape[:2] == seg.s.shape[0::2], (
        "embeddings must have one row per (window, local speaker)"
    )
    n_active = seg.b.sum(axis=1)
    assert (emb.active == (n_active > 0)).all(), "embedded = active in the segmentation"
    assert (emb.n_wk <= n_active).all(), "`n_wk` counts frames of a mask inside the active frames"
    scores = s.cluster_scores
    assert scores.num_clusters == emb.num_clusters, "one ClusterScores column per cluster"
    assert set(s.turns.speakers) <= set(scores.labels), "turn labels name ClusterScores columns"
    assert abs(scores.frame_step - seg.frame_step) < 1e-9
    assert scores.coverage.max() <= round(seg.window_duration / seg.window_step)
    assert {t.speaker for t in s.turns.turns} <= {
        f"SPEAKER_{i:02d}" for i in range(emb.num_clusters)
    }
    assert (
        abs(s.audio.duration - (seg.window_starts[-1] + seg.window_duration)) < seg.window_step + 1
    )


# ----------------------------------------------------------------------------- rejections


def test_segmentation_rejects_non_binary_b():
    seg = Segmentation.load(SAMPLE_DIR)
    with pytest.raises(ContractError, match="binary"):
        replace(seg, b=seg.b * 2).validate()


def test_segmentation_rejects_window_starts_inconsistent_with_step():
    seg = Segmentation.load(SAMPLE_DIR)
    with pytest.raises(ContractError, match="window_step"):
        replace(seg, window_step=seg.window_step / 2).validate()


def test_turns_reject_turn_shorter_than_rttm_resolution():
    # 0.4 ms rounds to a 0 ms turn: it would be saved but fail to load
    with pytest.raises(ContractError, match="shorter than 1 ms"):
        Turns("x", [(1.0, 1.0004, "A")]).validate()
    Turns("x", [(1.0, 1.001, "A")]).validate()  # 1 ms is fine


def test_embeddings_reject_cluster_out_of_range():
    emb = SpeakerEmbeddings.load(SAMPLE_DIR)
    pi_w = emb.pi_w.copy()
    pi_w[0, 0] = emb.num_clusters
    with pytest.raises(ContractError, match="must be in"):
        replace(emb, pi_w=pi_w).validate()


def test_embeddings_reject_silent_speaker_with_embedding():
    emb = SpeakerEmbeddings.load(SAMPLE_DIR)
    e = emb.e.copy()
    c, k = np.argwhere(emb.n_wk == 0)[0]
    e[c, k] = 0.1
    with pytest.raises(ContractError, match="silent"):
        replace(emb, e=e).validate()


def test_cluster_scores_reject_more_than_one_per_window():
    """A window adds at most 1 to a cluster, so no score can be above the number of windows."""
    cluster_scores = ClusterScores.load(SAMPLE_DIR)
    scores = cluster_scores.scores.copy()
    scores[0, 0] = 1.9  # only one window covers frame 0
    with pytest.raises(ContractError, match="<= `coverage`"):
        replace(cluster_scores, scores=scores).validate()


def test_exclusive_turns_reject_overlap():
    with pytest.raises(ContractError, match="overlapping"):
        ExclusiveTurns("x", [(0.0, 2.0, "A"), (1.0, 3.0, "B")]).validate()
    Turns("x", [(0.0, 2.0, "A"), (1.0, 3.0, "B")]).validate()  # normal turns may overlap


def test_exclusive_turns_adjacent_round_trip(tmp_path):
    """Adjacent turns on the frame grid must reload without spurious 1 ms overlaps."""
    # Known case: rounding start and duration separately gave end=1.068 > next start=1.067.
    turns = ExclusiveTurns("x", [(0.03375, 1.0675, "A"), (1.0675, 3.0675, "B")])
    ExclusiveTurns.load(turns.save(tmp_path / "known.rttm"))

    rng = np.random.default_rng(0)
    frame_step = 0.016875  # pyannote 3.4.0 segmentation-3.0
    for i in range(50):
        cuts = np.sort(rng.choice(100_000, 201, replace=False)) * frame_step
        turns = ExclusiveTurns(
            "x", [(a, b, f"S{j % 3}") for j, (a, b) in enumerate(zip(cuts, cuts[1:]))]
        )
        loaded = ExclusiveTurns.load(turns.save(tmp_path / f"{i}.rttm"))
        assert len(loaded.turns) == 200
        # no overlap beyond float noise (the old writer produced 1 ms overlaps)
        assert all(n.start >= p.end - 1e-9 for p, n in zip(loaded.turns, loaded.turns[1:]))
        np.testing.assert_allclose(
            [(t.start, t.end) for t in loaded.turns],
            [(t.start, t.end) for t in turns.turns],
            atol=5e-4 + 1e-9,
        )


def test_words_must_be_sorted():
    words = Words.load(SAMPLE_DIR)
    with pytest.raises(ContractError, match="sorted"):
        replace(words, words=words.words[::-1]).validate()


def test_words_interpolated_must_be_bool():
    words = Words.load(SAMPLE_DIR)
    assert not any(w.interpolated for w in words.words), "mock words come from the reference"
    bad = [replace(words.words[0], interpolated="yes")] + words.words[1:]
    with pytest.raises(ContractError, match="interpolated"):
        replace(words, words=bad).validate()
    ok = [replace(words.words[0], interpolated=True)] + words.words[1:]
    replace(words, words=ok).validate()  # a real bool is fine


def test_attribute_distributions_sum_to_one():
    attrs = Attributes.load(SAMPLE_DIR)
    speaker = next(iter(attrs.speakers.values()))
    speaker.distributions["sex"] = {"female": 0.7, "male": 0.7}
    with pytest.raises(ContractError, match="sum"):
        attrs.validate()


def test_identity_map_is_injective():
    ids = IdentityMap.load(SAMPLE_DIR)
    labels = list(ids.mapping)
    ids.mapping[labels[1]] = replace(ids.mapping[labels[0]])
    with pytest.raises(ContractError, match="twice"):
        ids.validate()
