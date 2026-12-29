"""``build_result`` against the API contract (docs/api/openapi.yaml)."""

import numpy as np

from src.api import build_result
from src.api.result import STAGES, find_overlaps, waveform
from src.core.contracts import Turn


def test_result_follows_the_contract(run_folder, check):
    result = build_result(run_folder, "r1")
    check(result, "Result")
    assert all(s["attributes"] is None and s["identity"] is None for s in result["speakers"])
    assert result["stages"][-1] == {"id": "profile", "status": "skipped", "seconds": None}


def test_result_includes_the_p5_artifacts_when_they_exist(run_folder, sample, check):
    sample.attributes.save(run_folder)
    sample.identity.save(run_folder)
    result = build_result(run_folder, "r1")
    check(result, "Result")
    assert result["attributes_calibrated"] is True
    assert result["speakers"][0]["identity"]["subject"] == "FEE016"


def test_stages_of_the_contract_match_the_code(spec):
    assert spec["components"]["schemas"]["StageId"]["enum"] == list(STAGES)


def test_overlaps_split_when_the_speakers_change():
    turns = [Turn(0, 5, "A"), Turn(3, 8, "B"), Turn(4, 6, "C"), Turn(9, 10, "A")]
    assert find_overlaps(turns) == [
        {"speakers": ["A", "B"], "start": 3, "end": 4},
        {"speakers": ["A", "B", "C"], "start": 4, "end": 5},
        {"speakers": ["B", "C"], "start": 5, "end": 6},
    ]


def test_waveform_is_relative_to_the_loudest_slice():
    assert waveform(np.array([0.1, -0.2, 0.0, 0.4]), points=2) == [0.5, 1.0]
    assert waveform(np.zeros(4), points=2) == [0.0, 0.0]
