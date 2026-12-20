"""Fast tests of the speech regions given to Whisper (issue #9)."""

import numpy as np
import pytest

from src.asr.regions import regions_from_config, speech_regions, split_region
from src.core.contracts import Turns


def turns(*spans):
    return Turns("x", [(a, b, f"S{i % 2}") for i, (a, b) in enumerate(spans)])


def test_overlapping_turns_of_different_speakers_are_one_region():
    assert speech_regions(turns((0, 2), (1, 3)), min_gap=0.0, max_duration=30) == [(0, 3)]


def test_short_gap_is_merged():
    assert speech_regions(turns((0, 1), (1.2, 2)), min_gap=0.3, max_duration=30) == [(0, 2)]


def test_long_gap_is_kept():
    regions = speech_regions(turns((0, 1), (2, 3)), min_gap=0.3, max_duration=30)
    assert regions == [(0, 1), (2, 3)]


def test_merging_stops_at_max_duration():
    # 10 turns of 5 s separated by 0.1 s gaps: 50.9 s of near-continuous speech
    spans = [(i * 5.1, i * 5.1 + 5) for i in range(10)]
    regions = speech_regions(turns(*spans), min_gap=0.3, max_duration=30)
    assert all(end - start <= 30 for start, end in regions)
    assert len(regions) == 2  # 5 turns fit in 30 s (25.4 s), 6 would not (30.5 s)


def test_long_region_is_split_into_equal_parts():
    regions = speech_regions(turns((10, 80)), min_gap=0.3, max_duration=30)
    assert len(regions) == 3
    np.testing.assert_allclose([e - s for s, e in regions], 70 / 3)
    assert regions[0][0] == 10 and regions[-1][1] == 80
    assert all(a[1] == b[0] for a, b in zip(regions, regions[1:]))  # contiguous, no gaps


def test_split_region_exact_multiple():
    assert split_region(0, 60, 30) == [(0, 30), (30, 60)]
    assert split_region(0, 30, 30) == [(0, 30)]


def test_no_turns_no_regions():
    assert speech_regions(Turns("x", []), min_gap=0.3, max_duration=30) == []


def test_invalid_parameters():
    with pytest.raises(ValueError):
        speech_regions(turns((0, 1)), min_gap=-1, max_duration=30)
    with pytest.raises(ValueError):
        speech_regions(turns((0, 1)), min_gap=0.3, max_duration=0)
    with pytest.raises(ValueError, match="min_duration"):
        speech_regions(turns((0, 1)), min_gap=0.3, max_duration=30, min_duration=31)
    with pytest.raises(ValueError, match="max_join_gap"):
        speech_regions(turns((0, 1)), 0.3, 30, min_duration=1.0, max_join_gap=-1)


def test_short_region_joins_the_nearest_neighbour():
    # 0.5 s region at 10.0: 2 s from the previous region, 1 s from the next one
    spans = [(0, 8), (10, 10.5), (11.5, 15)]
    regions = speech_regions(turns(*spans), 0.3, 30, min_duration=1.0, max_join_gap=5.0)
    assert regions == [(0, 8), (10, 15)]


def test_short_region_is_kept_if_no_neighbour_fits():
    spans = [(0, 29.8), (30.5, 31)]
    regions = speech_regions(turns(*spans), 0.3, 30, min_duration=1.0, max_join_gap=5.0)
    assert regions == [(0, 29.8), (30.5, 31)]


def test_short_regions_join_until_long_enough():
    spans = [(0, 0.3), (1, 1.3), (2, 2.3), (9, 12)]
    regions = speech_regions(turns(*spans), 0.3, 30, min_duration=1.0, max_join_gap=5.0)
    assert regions == [(0, 2.3), (9, 12)]


def test_long_silences_are_never_joined():
    """Review of the PR: (0-5) and (25-25.5) must not become 0-25.5 (20 s of silence)."""
    spans = [(0, 5), (25, 25.5)]
    regions = speech_regions(turns(*spans), 0.3, 30, min_duration=1.0, max_join_gap=2.0)
    assert regions == spans


def test_only_neighbours_within_the_gap_cap_are_candidates():
    # 1 s from the previous region (joinable), 13.5 s from the next one (not)
    spans = [(0, 5), (6, 6.5), (20, 22)]
    regions = speech_regions(turns(*spans), 0.3, 30, min_duration=1.0, max_join_gap=2.0)
    assert regions == [(0, 6.5), (20, 22)]


def test_zero_min_duration_changes_nothing():
    spans = [(0, 0.2), (5, 5.1), (9, 12)]
    assert speech_regions(turns(*spans), 0.3, 30, min_duration=0.0) == spans


@pytest.mark.parametrize("which", ["reference_turns", "turns"])
def test_sample_regions_cover_all_speech(sample, cfg, which):
    """On the AMI sample (oracle speech R2, or pyannote's VAD): every turn is inside a region,
    regions are sorted, disjoint and within Whisper's context."""
    source = getattr(sample, which)
    regions = regions_from_config(source, cfg("asr"))
    max_duration = cfg("asr")["max_region_duration_s"]

    assert regions
    assert all(end - start <= max_duration + 1e-9 for start, end in regions)
    assert all(a[1] <= b[0] for a, b in zip(regions, regions[1:]))
    for turn in source.turns:
        covered = sum(max(0.0, min(turn.end, e) - max(turn.start, s)) for s, e in regions)
        assert covered == pytest.approx(turn.duration, abs=1e-9), turn
    # no silence (V_f = 0) inside a region longer than what the YAML allows to be joined
    longest_allowed = max(cfg("asr")["min_region_gap_s"], cfg("asr")["max_join_gap_s"])
    speech = source.speech_regions(0.0)
    for s, e in regions:
        inside = [(a, b) for a, b in speech if a < e and b > s]
        gaps = [b[0] - a[1] for a, b in zip(inside, inside[1:])]
        assert all(gap <= longest_allowed + 1e-9 for gap in gaps), (s, e, gaps)
