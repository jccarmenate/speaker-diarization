"""Statistical protocol (design doc §7.1 eq. 15, §7.2 eq. 16).

Every test is paired by recording: arrays hold one score per recording, in the same order for
every system. numpy/scipy only, except :func:`mixed_effects` (statsmodels, evaluation extra).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------- tests


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def wilcoxon(x: Sequence[float], y: Sequence[float], alternative: str = "two-sided") -> float:
    """Paired Wilcoxon signed-rank p-value of ``x - y``; 1.0 when every difference is zero."""
    d = np.asarray(x, float) - np.asarray(y, float)
    if not np.any(d):
        return 1.0
    return float(stats.wilcoxon(d, alternative=alternative).pvalue)


def wilcoxon_holm(scores: Mapping[str, Sequence[float]], baseline: str) -> dict[str, float]:
    """Each system against ``baseline`` (two-sided), Holm-corrected over the comparisons."""
    others = [s for s in scores if s != baseline]
    raw = [wilcoxon(scores[s], scores[baseline]) for s in others]
    return dict(zip(others, holm(raw).tolist())) if others else {}


def friedman(scores: Mapping[str, Sequence[float]]) -> dict:
    """Friedman test over all systems, then pairwise Wilcoxon + Holm as post-hoc.

    Pairwise Wilcoxon instead of mean-rank post-hocs (Nemenyi), whose outcome depends on the
    other systems in the pool (Benavoli et al., 2016). Needs at least 3 systems.
    """
    names = list(scores)
    if len(names) < 3:
        raise ValueError("Friedman needs at least 3 systems")
    statistic, p = stats.friedmanchisquare(*(np.asarray(scores[s], float) for s in names))
    pairs = list(combinations(names, 2))
    adjusted = holm([wilcoxon(scores[a], scores[b]) for a, b in pairs])
    table = np.column_stack([np.asarray(scores[s], float) for s in names])
    return {
        "statistic": float(statistic),
        "p": float(p),
        "mean_rank": dict(zip(names, stats.rankdata(table, axis=1).mean(0).tolist())),
        "posthoc": {f"{a} vs {b}": float(q) for (a, b), q in zip(pairs, adjusted)},
    }


def mixed_effects(records: Sequence[Mapping], baseline: str, metric: str = "der") -> dict:
    """``metric ~ system + (1 | recording)``: fixed effect of each system against ``baseline``.

    ``records`` are long-format rows with ``system``, ``recording`` and ``metric`` keys; extra
    columns are ignored. Returns ``{system: {"coef", "p"}}``.
    """
    import pandas as pd  # optional: evaluation extra
    import statsmodels.formula.api as smf

    df = pd.DataFrame(records)
    term = f"C(system, Treatment({baseline!r}))"
    fit = smf.mixedlm(f"{metric} ~ {term}", df, groups=df["recording"]).fit()
    prefix = f"{term}[T."
    return {
        name[len(prefix) : -1]: {"coef": float(fit.params[name]), "p": float(fit.pvalues[name])}
        for name in fit.params.index
        if name.startswith(prefix)
    }


# ----------------------------------------------------------------------------- effect sizes


def _resamples(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def _rates(errors, totals, idx: np.ndarray) -> np.ndarray:
    e = np.asarray(errors, float)
    t = np.ones_like(e) if totals is None else np.asarray(totals, float)
    return e[idx].sum(1) / t[idx].sum(1)


def bootstrap_ci(
    errors: Sequence[float],
    totals: Sequence[float] | None = None,
    b: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI of ``sum(errors) / sum(totals)`` resampling recordings.

    With ``totals`` = reference speech per recording this is the corpus DER; without it, the
    mean of a per-recording metric.
    """
    values = _rates(errors, totals, _resamples(len(errors), b, seed))
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def rer(baseline: float, system: float) -> float:
    """Relative error reduction of ``system`` over ``baseline`` (> 0 is better)."""
    return (baseline - system) / baseline


def rer_ci(
    baseline_errors: Sequence[float],
    system_errors: Sequence[float],
    totals: Sequence[float] | None = None,
    b: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired bootstrap CI of the RER (same resampled recordings for both systems)."""
    idx = _resamples(len(baseline_errors), b, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = rer(_rates(baseline_errors, totals, idx), _rates(system_errors, totals, idx))
    lo, hi = np.nanquantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- decisions


def decide(
    baseline: Sequence[float],
    candidate: Sequence[float],
    strata: Sequence[Mapping[str, str]],
    alpha: float = 0.05,
) -> dict:
    """Stratified decision rule: adopt ``candidate`` over ``baseline`` only if

    1. it is better overall (one-sided Wilcoxon, candidate < baseline, p < ``alpha``), and
    2. it is not significantly worse in any stratum (one-sided Wilcoxon per stratum,
       Holm-corrected over all strata).

    ``strata[i]`` labels recording ``i`` along each family, e.g. ``{"K": "3", "overlap": "high"}``.
    """
    base, cand = np.asarray(baseline, float), np.asarray(candidate, float)
    groups: dict[tuple[str, str], list[int]] = {}
    for i, labels in enumerate(strata):
        for family, label in labels.items():
            groups.setdefault((family, str(label)), []).append(i)
    keys = sorted(groups)
    worse = holm([wilcoxon(cand[groups[k]], base[groups[k]], "greater") for k in keys])
    per_stratum = [
        {
            "family": k[0],
            "stratum": k[1],
            "n": len(groups[k]),
            "baseline": float(base[groups[k]].mean()),
            "candidate": float(cand[groups[k]].mean()),
            "p_worse": float(p),
        }
        for k, p in zip(keys, worse)
    ]
    p_better = wilcoxon(cand, base, "less")
    degraded = [f"{s['family']}={s['stratum']}" for s in per_stratum if s["p_worse"] < alpha]
    return {
        "adopt": bool(p_better < alpha and not degraded),
        "p_better": p_better,
        "degraded": degraded,
        "strata": per_stratum,
    }


def sequential_decomposition(steps: Sequence[tuple[str, float]]) -> list[dict]:
    """Error decomposition by successive oracle replacement (eq. 16).

    ``steps`` starts with the full system and replaces one more stage by its oracle at each step:
    ``[("system", DER_0), ("oracle VAD", DER_1), ("oracle clustering", DER_2), ...]``. Stage s
    is charged ``DER_{s-1} - DER_s``; what is left with every oracle is the residual, so the
    contributions add up to ``DER_0``.
    """
    total = steps[0][1]
    rows = [
        {"stage": name, "contribution": prev - der}
        for (_, prev), (name, der) in zip(steps, steps[1:])
    ]
    rows.append({"stage": "residual", "contribution": steps[-1][1]})
    for row in rows:
        row["share"] = row["contribution"] / total if total else 0.0
    return rows
