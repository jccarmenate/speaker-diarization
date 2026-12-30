"""Evaluation harness (#18): statistical protocol, random search and the end-to-end report."""

import subprocess
import sys

import numpy as np
import pytest

from src.core.config import ROOT
from src.core.contracts import Turn, Turns
from src.evaluation import harness as H
from src.evaluation import stats as S

# ----------------------------------------------------------------------------- stats


def test_holm_known_values():
    assert S.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.6, 0.9]).tolist() == pytest.approx([1.0, 1.0])


def test_holm_against_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).uniform(0, 0.2, 12)
    expected = multitest.multipletests(p, method="holm")[1]
    assert S.holm(p) == pytest.approx(expected)


def test_wilcoxon_identical_systems():
    assert S.wilcoxon([0.1, 0.2], [0.1, 0.2]) == 1.0


def test_bootstrap_and_rer():
    errors, totals = np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 10.0, 10.0, 10.0])
    lo, hi = S.bootstrap_ci(errors, totals, b=500, seed=1)
    assert lo <= 0.25 <= hi
    assert (lo, hi) == S.bootstrap_ci(errors, totals, b=500, seed=1)  # reproducible
    assert S.rer(0.2, 0.15) == pytest.approx(0.25)
    lo, hi = S.rer_ci(errors, errors / 2, totals, b=200)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)


def _two_strata():
    """20 recordings: the candidate wins clearly in stratum A and loses slightly in all of B."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.4, 20)
    cand = base.copy()
    cand[:14] -= rng.uniform(0.08, 0.12, 14)
    cand[14:] += rng.uniform(0.01, 0.02, 6)
    return base, cand, [{"g": "A"}] * 14 + [{"g": "B"}] * 6


def test_decision_rule_rejects_a_degraded_stratum():
    base, cand, strata = _two_strata()
    d = S.decide(base, cand, strata)
    assert d["p_better"] < 0.05
    assert not d["adopt"] and d["degraded"] == ["g=B"]


def test_decision_rule_adopts_a_uniform_improvement():
    base, _, strata = _two_strata()
    d = S.decide(base, base - 0.05 - np.arange(20) / 1000, strata)
    assert d["adopt"] and d["degraded"] == []


def test_friedman_with_posthoc():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.3, 15)
    r = S.friedman({"a": a, "b": a - 0.05, "c": a + rng.uniform(-0.01, 0.01, 15)})
    assert r["p"] < 0.05
    assert r["posthoc"]["a vs b"] < 0.05
    assert r["mean_rank"]["b"] == pytest.approx(1.0)


def test_mixed_effects_recovers_the_system_effect():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    rec = rng.uniform(0.1, 0.5, 30)  # recording difficulty: the random intercept
    records = [
        {"system": s, "recording": f"r{i}", "der": rec[i] + shift + rng.normal(0, 0.005)}
        for s, shift in (("base", 0.0), ("worse", 0.1))
        for i in range(30)
    ]
    effect = S.mixed_effects(records, "base")["worse"]
    assert effect["coef"] == pytest.approx(0.1, abs=0.01) and effect["p"] < 1e-6


def test_sequential_decomposition_adds_up():
    rows = S.sequential_decomposition([("system", 0.30), ("oracle VAD", 0.18), ("oracle K", 0.10)])
    assert [r["stage"] for r in rows] == ["oracle VAD", "oracle K", "residual"]
    assert sum(r["contribution"] for r in rows) == pytest.approx(0.30)
    assert rows[0]["share"] == pytest.approx(0.4)


# ----------------------------------------------------------------------------- random search


def test_sample_configs_follows_the_yaml(config):
    space = config["evaluation"]["search_space"]
    trials = H.sample_configs(config, budget=20, seed=3)
    assert len(trials) == 20
    assert trials == H.sample_configs(config, budget=20, seed=3)
    assert {t["clustering"]["linkage"] for t in trials} == {"centroid", "average", "ward"}
    for t in trials:
        ((low, high),) = space["clustering.threshold"][t["clustering"]["linkage"]].values()
        assert low <= t["clustering"]["threshold"] <= high  # the range of the linkage drawn
        assert isinstance(t["clustering"]["min_cluster_size"], int)
        assert t["clustering"]["linkage"] in space["clustering.linkage"]["choice"]
        assert t["asr"] == config["asr"]  # untouched sections
    assert len({t["clustering"]["threshold"] for t in trials}) == 20


def test_set_path_rejects_typos(config):
    with pytest.raises(KeyError):
        H.set_path(config, "clustering.treshold", 0.5)


def test_search_ranks_trials(config, sample):
    refs = {sample.reference_turns.uri: sample.reference_turns}

    def run(trial, uri):  # a fake pipeline: perfect above a threshold, pyannote below
        return refs[uri] if trial["clustering"]["threshold"] > 0.75 else sample.turns

    results = H.search(H.sample_configs(config, budget=8, seed=0), run, refs)
    assert results[0]["der"] == 0 and results[0]["config"]["clustering"]["threshold"] > 0.75
    assert [r["der"] for r in results] == sorted(r["der"] for r in results)


# ----------------------------------------------------------------------------- comparison


def crop(turns: Turns, start: float, end: float, uri: str) -> Turns:
    out = [
        Turn(max(t.start, start) - start, min(t.end, end) - start, t.speaker)
        for t in turns.turns
        if min(t.end, end) - max(t.start, start) > 0.01
    ]
    return Turns(uri, out)


def windows(turns: Turns, n: int = 6, size: float = 10.0) -> dict[str, Turns]:
    return {f"w{i}": crop(turns, i * size, (i + 1) * size, f"w{i}") for i in range(n)}


def test_overlap_fraction_and_strata():
    t = Turns("rec", [Turn(0, 10, "a"), Turn(5, 15, "b")])
    assert H.overlap_fraction(t) == pytest.approx(5 / 15)
    assert H.strata(t) == {"K": "2", "overlap": "high"}


def test_evaluate_missing_output_and_uri_mismatch(sample):
    refs = {"ES2004a": sample.reference_turns}
    assert H.evaluate(refs, {})["ES2004a"]["der"] == 1  # no output: all missed
    with pytest.raises(ValueError, match="ES2004a.Mix-Headset"):
        H.evaluate(refs, {"ES2004a.Mix-Headset": sample.turns})


def test_compare_end_to_end_on_pyannote_outputs(sample):
    """The 60 s mock cut into six 10 s recordings: pyannote 3.1 vs its exclusive turns vs oracle."""
    refs = windows(sample.reference_turns)
    systems = {
        "pyannote31": windows(sample.turns),
        "exclusive": windows(sample.exclusive_turns),
        "oracle": refs,
    }
    result = H.compare(refs, systems, "pyannote31", b=200)
    summary = result["summary"]
    assert summary["oracle"]["der"] == 0 and summary["oracle"]["rer"] == pytest.approx(1)
    assert summary["pyannote31"]["der_ci"][0] <= summary["pyannote31"]["der"]
    assert result["friedman"] is not None
    report = H.render(result)
    for name in systems:
        assert f"`{name}`" in report
    assert "Friedman" in report and "Mixed effects" in report


def test_compare_systems_script(tmp_path, sample):
    for name, turns in {"ref": sample.reference_turns, "pyannote31": sample.turns}.items():
        for uri, t in windows(turns).items():
            t.save(tmp_path / name / uri)
    out = tmp_path / "report.md"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "compare_systems.py"),
        "--reference", str(tmp_path / "ref"),
        "--system", f"pyannote31={tmp_path / 'pyannote31'}",
        "--system", f"oracle={tmp_path / 'ref'}",
        "--baseline", "pyannote31",
        "--out", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)
    assert "| `oracle` | 0.00 |" in out.read_text(encoding="utf-8")


def test_decomposition_table():
    table = H.render_decomposition([("system", 0.3), ("oracle VAD", 0.2)])
    assert "| oracle VAD | 10.00 | 33.3 |" in table and "| residual | 20.00 | 66.7 |" in table
