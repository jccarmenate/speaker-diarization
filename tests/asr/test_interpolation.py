"""Fast tests of the interpolation of unaligned words."""

import pytest

from src.asr.interpolation import interpolate_unaligned

REGION = (10.0, 20.0)


def approx_spans(spans):
    return [pytest.approx(span) for span in spans]


def test_aligned_words_are_left_as_they_are():
    spans = [(10.5, 11.0), (11.2, 12.0)]
    assert interpolate_unaligned(spans, ["hola", "Ana"], REGION) == spans


def test_word_between_two_aligned_words_fills_the_gap():
    spans = [(11.0, 12.0), None, (13.0, 14.0)]
    result = interpolate_unaligned(spans, ["tengo", "20", "años"], REGION)
    assert result == [(11.0, 12.0), (12.0, 13.0), (13.0, 14.0)]


def test_gap_is_shared_in_proportion_to_length():
    spans = [(11.0, 12.0), None, None, (15.0, 16.0)]
    result = interpolate_unaligned(spans, ["de", "20", "1.000", "euros"], REGION)
    # "20" has 2 characters and "1.000" has 4 (the dot does not count): 1 s and 2 s of the 3 s gap
    assert result[1:3] == approx_spans([(12.0, 13.0), (13.0, 15.0)])


def test_region_bounds_close_the_edges():
    spans = [None, (12.0, 13.0), None]
    result = interpolate_unaligned(spans, ["1", "uno", "2"], REGION)
    assert result == [(10.0, 12.0), (12.0, 13.0), (13.0, 20.0)]


def test_nothing_aligned_spreads_over_the_region():
    result = interpolate_unaligned([None, None], ["%", "2024"], REGION)
    assert result == approx_spans([(10.0, 12.0), (12.0, 20.0)])  # weights 1 and 4


def test_touching_neighbours_give_zero_duration():
    spans = [(11.0, 12.0), None, (12.0, 13.0)]
    assert interpolate_unaligned(spans, ["a", "5", "b"], REGION)[1] == (12.0, 12.0)


def test_result_is_sorted_and_inside_the_region():
    spans = [None, (10.4, 10.9), None, None, (13.0, 13.5), None, (18.0, 19.0), None]
    words = ["1", "dos", "3", "4,5", "seis", "7%", "ocho", "9."]
    result = interpolate_unaligned(spans, words, REGION)
    starts = [start for start, _ in result]
    assert starts == sorted(starts)
    assert all(REGION[0] <= start <= end <= REGION[1] for start, end in result)
    assert all(end <= next_start for (_, end), (next_start, _) in zip(result, result[1:]))


def test_empty_region():
    assert interpolate_unaligned([], [], REGION) == []


def test_invalid_arguments():
    with pytest.raises(ValueError, match="unknown interpolation method"):
        interpolate_unaligned([None], ["1"], REGION, method="nearest")
    with pytest.raises(ValueError, match="2 spans for 1 words"):
        interpolate_unaligned([None, None], ["1"], REGION)
