"""Evaluation harness (#18): random search from the YAML and statistical comparison of systems.

System outputs and references are folders with one ``<uri>/turns.rttm`` per recording (the
``Turns`` contract layout). See ``scripts/random_search.py`` and ``scripts/compare_systems.py``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from functools import reduce
from operator import getitem
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import section
from src.core.contracts import Turns

from . import stats
from .metrics import _speaker_activity, aggregate, diarization_error

# ----------------------------------------------------------------------------- random search


def _draw(spec: Mapping[str, Any], rng: np.random.Generator) -> Any:
    ((kind, arg),) = spec.items()
    if kind == "uniform":
        return float(rng.uniform(*arg))
    if kind == "int":
        return int(rng.integers(arg[0], arg[1] + 1))
    if kind == "log":
        return float(np.exp(rng.uniform(*np.log(arg))))
    if kind == "choice":
        return arg[int(rng.integers(len(arg)))]
    raise ValueError(f"unknown search distribution {kind!r} (uniform | int | log | choice)")


def set_path(config: dict, dotted: str, value: Any) -> None:
    """``config[a][b] = value`` for ``"a.b"``; the key must already exist (catches typos)."""
    *parents, key = dotted.split(".")
    node = config
    for p in parents:
        node = node[p]
    if key not in node:
        raise KeyError(f"{dotted} is not in the configuration")
    node[key] = value


def sample_configs(
    config: dict, budget: int | None = None, seed: int | None = None
) -> list[dict[str, Any]]:
    """``budget`` full configurations with the ``evaluation.search_space`` parameters drawn.

    Every system compared gets the same budget (number of configurations), from the YAML.
    A ``{by: other.key, <value>: <distribution>, ...}`` entry depends on the value of another key.
    """
    ev = section(config, "evaluation")
    budget = ev["budget"] if budget is None else budget
    rng = np.random.default_rng(ev.get("seed", 0) if seed is None else seed)
    # `by` entries go last: the key they depend on must already be drawn
    space = sorted(ev["search_space"].items(), key=lambda item: "by" in item[1])
    trials = []
    for _ in range(budget):
        trial = copy.deepcopy(config)
        for path, spec in space:
            if "by" in spec:
                spec = spec[reduce(getitem, spec["by"].split("."), trial)]
            set_path(trial, path, _draw(spec, rng))
        trials.append(trial)
    return trials


def search(
    trials: list[dict],
    run: Callable[[dict, str], Turns],
    references: Mapping[str, Turns],
) -> list[dict[str, Any]]:
    """Run every trial on the (dev) recordings; results sorted by corpus DER, best first.

    ``run(config, uri)`` is the pipeline under test and returns the hypothesis turns.
    """
    results = []
    for i, trial in enumerate(trials):
        hyp = {uri: run(trial, uri) for uri in references}
        results.append(
            {"trial": i, "config": trial, **aggregate(evaluate(references, hyp).values())}
        )
    return sorted(results, key=lambda r: r["der"])


# ----------------------------------------------------------------------------- evaluation


def load_turns(folder: str | Path) -> dict[str, Turns]:
    """Every ``<uri>/turns.rttm`` under ``folder``, by uri."""
    out: dict[str, Turns] = {}
    for path in sorted(Path(folder).glob("*/turns.rttm")):
        turns = Turns.load(path)
        if turns.uri in out:
            raise ValueError(f"recording {turns.uri} appears twice in {folder}")
        out[turns.uri] = turns
    return out


def evaluate(references: Mapping[str, Turns], hypotheses: Mapping[str, Turns]) -> dict[str, dict]:
    """Per-recording DER/JER. A recording without output is scored as empty (all missed).

    An output without reference is an error: it is usually a uri mismatch (``ES2004a.Mix-Headset``
    vs ``ES2004a``), which would otherwise be scored as all missed.
    """
    if unknown := sorted(set(hypotheses) - set(references)):
        raise ValueError(f"outputs without reference: {unknown}; references: {sorted(references)}")
    return {
        uri: diarization_error(ref, hypotheses.get(uri, Turns(uri, [])))
        for uri, ref in references.items()
    }


def overlap_fraction(turns: Turns) -> float:
    """ω: share of speech time with two or more active speakers."""
    bounds = np.unique([b for t in turns.turns for b in (t.start, t.end)])
    if len(bounds) < 2:
        return 0.0
    active, dur = _speaker_activity(turns, bounds).sum(0), np.diff(bounds)
    speech = dur[active >= 1].sum()
    return float(dur[active >= 2].sum() / speech) if speech else 0.0


def strata(turns: Turns, overlap_bins: tuple[float, float] = (0.1, 0.2)) -> dict[str, str]:
    """Strata of a recording from its reference: number of speakers K and overlap ω.

    Corpus metadata strata (duration, SNR) come from the loaders (#15) and can be merged in.
    """
    k = len(turns.speakers)
    w = overlap_fraction(turns)
    low, high = overlap_bins
    return {
        "K": str(k) if 2 <= k <= 4 else ("<=1" if k < 2 else ">=5"),
        "overlap": "low" if w < low else ("mid" if w < high else "high"),
    }


def compare(
    references: Mapping[str, Turns],
    systems: Mapping[str, Mapping[str, Turns]],
    baseline: str,
    extra_strata: Mapping[str, Mapping[str, str]] | None = None,
    b: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Everything the report needs, for each system against ``baseline``."""
    uris = sorted(references)
    per_rec = {name: evaluate(references, hyp) for name, hyp in systems.items()}
    errors = {
        n: np.array([r[u]["false_alarm"] + r[u]["miss"] + r[u]["confusion"] for u in uris])
        for n, r in per_rec.items()
    }
    totals = np.array([per_rec[baseline][u]["total"] for u in uris])
    der = {n: np.array([r[u]["der"] for u in uris]) for n, r in per_rec.items()}
    labels = [{**strata(references[u]), **(extra_strata or {}).get(u, {})} for u in uris]
    p_holm = stats.wilcoxon_holm(der, baseline)
    base_der = aggregate(per_rec[baseline].values())["der"]

    summary = {}
    for name in systems:
        agg = aggregate(per_rec[name].values())
        row = {**agg, "der_ci": stats.bootstrap_ci(errors[name], totals, b, alpha, seed)}
        if name != baseline:
            row["rer"] = stats.rer(base_der, agg["der"]) if base_der else float("nan")
            row["rer_ci"] = stats.rer_ci(errors[baseline], errors[name], totals, b, alpha, seed)
            row["p_holm"] = p_holm[name]
            row["decision"] = stats.decide(der[baseline], der[name], labels, alpha)
        summary[name] = row

    out: dict[str, Any] = {
        "recordings": uris,
        "baseline": baseline,
        "bootstrap": b,
        "alpha": alpha,
        "per_recording": per_rec,
        "strata": dict(zip(uris, labels)),
        "summary": summary,
        "friedman": stats.friedman(der) if len(systems) >= 3 and len(uris) >= 2 else None,
    }
    records = [
        {"system": n, "recording": u, "der": d} for n, v in der.items() for u, d in zip(uris, v)
    ]
    try:
        out["mixed_effects"] = stats.mixed_effects(records, baseline)
    except ImportError:
        out["mixed_effects"] = "not run: install the evaluation extra (statsmodels)"
    except (np.linalg.LinAlgError, ValueError) as err:  # singular fit on tiny or identical data
        out["mixed_effects"] = f"not run: {err}"
    return out


# ----------------------------------------------------------------------------- report


def _pct(x: float) -> str:
    return f"{100 * x:.2f}"


def _ci(ci: tuple[float, float]) -> str:
    return f"[{_pct(ci[0])}, {_pct(ci[1])}]"


def render(result: Mapping[str, Any]) -> str:
    """Markdown comparison report from :func:`compare`."""
    base, conf = result["baseline"], 100 * (1 - result["alpha"])
    lines = [
        "## Diarization comparison",
        "",
        f"{len(result['recordings'])} recordings · baseline `{base}` · DER/JER without collar, "
        f"overlap scored · {conf:.0f}% CIs from {result['bootstrap']} bootstrap resamples by "
        "recording · p: two-sided Wilcoxon against the baseline, Holm-corrected · Adopt: "
        "stratified decision rule (better overall, one-sided, and not worse in any stratum).",
        "",
        "| System | DER % | CI | JER % | FA % | Miss % | Conf % | RER % | CI | p | Adopt |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in result["summary"].items():
        cells = [f"`{name}`", _pct(s["der"]), _ci(s["der_ci"]), _pct(s["jer"])]
        cells += [_pct(s[k]) for k in ("false_alarm_rate", "miss_rate", "confusion_rate")]
        if name == base:
            cells += ["–", "–", "–", "baseline"]
        else:
            d = s["decision"]
            adopt = "yes" if d["adopt"] else "no"
            if d["degraded"]:
                adopt += f" (worse in {', '.join(d['degraded'])})"
            cells += [_pct(s["rer"]), _ci(s["rer_ci"]), f"{s['p_holm']:.3g}", adopt]
        lines.append("| " + " | ".join(cells) + " |")

    fr = result["friedman"]
    if fr:
        ranks = ", ".join(f"`{k}` {v:.2f}" for k, v in fr["mean_rank"].items())
        lines += [
            "",
            f"**Friedman**: χ² = {fr['statistic']:.3f}, p = {fr['p']:.3g}; mean ranks {ranks}.",
            "",
            "| Post-hoc pair | p (Wilcoxon-Holm) |",
            "|---|---|",
        ]
        lines += [f"| {pair} | {p:.3g} |" for pair, p in fr["posthoc"].items()]

    me = result["mixed_effects"]
    text = (
        me
        if isinstance(me, str)
        else "; ".join(
            f"`{k}` {100 * v['coef']:+.2f} pts (p = {v['p']:.3g})" for k, v in me.items()
        )
    )
    lines += ["", f"**Mixed effects** (DER ~ system + (1 | recording)): {text}."]

    lines += [
        "",
        "<details><summary>Per-stratum DER (decision rule)</summary>",
        "",
        "| Candidate | Stratum | n | Baseline % | Candidate % | p (worse, Holm) |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in result["summary"].items():
        for st in s.get("decision", {}).get("strata", []):
            lines.append(
                f"| `{name}` | {st['family']}={st['stratum']} | {st['n']} | {_pct(st['baseline'])}"
                f" | {_pct(st['candidate'])} | {st['p_worse']:.3g} |"
            )
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def render_decomposition(steps: list[tuple[str, float]]) -> str:
    """Markdown table of :func:`stats.sequential_decomposition` (eq. 16)."""
    lines = ["| Stage | ΔDER (pts) | Share % |", "|---|---|---|"]
    for row in stats.sequential_decomposition(steps):
        lines.append(
            f"| {row['stage']} | {100 * row['contribution']:.2f} | {100 * row['share']:.1f} |"
        )
    return "\n".join(lines)
