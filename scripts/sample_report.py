"""Run the pipeline on the committed sample and report every block against pyannote 3.1 / AMI.

    python scripts/sample_report.py                       # fast stages (no models), prints Markdown
    python scripts/sample_report.py --slow                # also model stages (segment, embed, ...)
    python scripts/sample_report.py --json head.json      # machine-readable result
    python scripts/sample_report.py --render head.json --baseline base.json --markdown report.md

Each block entry point that is still a ``NotImplementedError`` stub is replaced by its mock, so the
report always runs end to end. CI posts it on every PR (.github/workflows/sample-report.yml),
comparing the PR with its base branch.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MARKER = "<!-- sample-report -->"


def run(root: Path, slow: bool) -> dict:
    sys.path.insert(0, str(root))
    import numpy as np

    from src.asr import transcribe
    from src.core.config import load_config, section
    from src.core.contracts import SpeakerEmbeddings
    from src.core.testing import (
        attribution_accuracy,
        diarization_error,
        load_sample,
        partition_agreement,
        word_error_rate,
    )
    from src.diarization import clustering, reconstruction, segmentation
    from src.fusion import assign_speakers

    config = load_config(root / "configs" / "pipeline.yaml")
    sample = load_sample(root / "data" / "mocks" / "ami_sample")
    stages: list[dict] = []

    def stage(name, owner, issue, fn, *args, check=None, fallback=None, needs_models=False, **kw):
        row = {"stage": name, "owner": owner, "issue": issue, "status": "stub", "metric": None}
        if needs_models and not slow:
            row["status"] = "slow"
            stages.append(row)
            return fallback
        start = time.perf_counter()
        try:
            # copies: a block that edits its inputs in place must not leak into later stages
            result = fn(*copy.deepcopy(args), **kw)
            seconds = round(time.perf_counter() - start, 3)
            if fallback is not None and not isinstance(result, type(fallback)):
                raise TypeError(
                    f"returned {type(result).__name__}, expected {type(fallback).__name__}"
                )
            result.validate()  # the in-memory output must satisfy its contract too
            if check is not None:
                row["check"], row["metric"] = check(result)
        except NotImplementedError:
            stages.append(row)
            return fallback
        except Exception as error:  # a bug in the block: report it, keep the pipeline running
            row |= {"status": "error", "error": f"{type(error).__name__}: {error}"}
            traceback.print_exc()
            stages.append(row)
            return fallback
        row |= {"status": "ok", "seconds": seconds}
        stages.append(row)
        return result

    # --- P1 segmentation (models) ---------------------------------------------------------------
    seg = stage(
        "segment",
        "Bazan49",
        4,
        segmentation.segment,
        sample.audio,
        section(config, "segmentation"),
        fallback=sample.segmentation,
        needs_models=True,
        check=lambda r: ("`b` agreement vs pyannote", float((r.b == sample.segmentation.b).mean())),
    )

    # --- P2 embeddings (models) + clustering ----------------------------------------------------
    def min_cosine(r):
        both = r.active & sample.embeddings.active
        a, b = r.e[both], sample.embeddings.e[both]
        cos = np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        return "min cosine of `e` vs pyannote", float(cos.min()) if len(cos) else float("nan")

    emb = stage(
        "embed",
        "MaureenSales",
        7,
        clustering.embed,
        sample.audio,
        seg,
        section(config, "embeddings"),
        fallback=SpeakerEmbeddings(e=sample.embeddings.e, n_wk=sample.embeddings.n_wk),
        needs_models=True,
        check=min_cosine,
    )
    clustered = stage(
        "cluster",
        "MaureenSales",
        8,
        clustering.cluster,
        emb,
        seg,
        section(config, "clustering"),
        fallback=sample.embeddings,
        check=lambda r: (
            "`pi_w` agreement vs pyannote",
            partition_agreement(r.pi_w, sample.embeddings.pi_w),
        ),
    )
    # --- P1 reconstruction ----------------------------------------------------------------------
    turns = stage(
        "reconstruct",
        "Bazan49",
        5,
        reconstruction.reconstruct,
        seg,
        clustered,
        section(config, "reconstruction"),
        fallback=sample.turns,
        check=lambda r: ("DER vs pyannote turns", diarization_error(sample.turns, r)["der"]),
    )
    exclusive = stage(
        "reconstruct (exclusive)",
        "Bazan49",
        5,
        reconstruction.reconstruct,
        seg,
        clustered,
        section(config, "reconstruction"),
        exclusive=True,
        fallback=sample.exclusive_turns,
        check=lambda r: (
            "DER vs pyannote exclusive",
            diarization_error(sample.exclusive_turns, r)["der"],
        ),
    )
    stage(
        "score_clusters",
        "Bazan49",
        5,
        reconstruction.score_clusters,
        seg,
        clustered,
        section(config, "reconstruction"),
        fallback=sample.cluster_scores,
        check=lambda r: (
            "S(f, c) within 1e-3 of the reference",
            float(np.mean(np.abs(r.scores - sample.cluster_scores.scores) <= 1e-3))
            if r.scores.shape == sample.cluster_scores.scores.shape
            else 0.0,
        ),
    )
    # --- P3 ASR (models; the committed sample is English) ---------------------------------------
    stage(
        "transcribe",
        "AmandaMedina17",
        10,
        transcribe,
        sample.audio,
        sample.reference_turns,
        section(config, "asr") | {"language": "en"},
        fallback=sample.words,
        needs_models=True,
        check=lambda r: (
            "WER vs reference words",
            word_error_rate(sample.reference_words.text(), r.text()),
        ),
    )
    # --- P4 fusion (oracle words = R5) ----------------------------------------------------------
    stage(
        "assign_speakers (oracle turns)",
        "LianetSoto",
        11,
        assign_speakers,
        sample.words,
        sample.reference_turns,
        None,
        section(config, "fusion"),
        check=lambda r: (
            "word attribution accuracy",
            attribution_accuracy(sample.reference_words, r),
        ),
    )
    stage(
        "assign_speakers (system turns)",
        "LianetSoto",
        11,
        assign_speakers,
        sample.words,
        turns,
        exclusive,
        section(config, "fusion"),
        check=lambda r: (
            "word attribution accuracy",
            attribution_accuracy(sample.reference_words, r),
        ),
    )

    systems = {
        "pyannote 3.1 (mock)": diarization_error(sample.reference_turns, sample.turns),
        "this branch": diarization_error(sample.reference_turns, turns),
    }
    for name, turns_ in (("pyannote 3.1 (mock)", sample.turns), ("this branch", turns)):
        systems[name]["speakers"] = len(turns_.speakers)
    real = [s["stage"] for s in stages if s["status"] == "ok"]
    return {
        "reference_speakers": len(sample.reference_turns.speakers),
        "stages": stages,
        "systems": systems,
        "real_stages": real,
    }


# ----------------------------------------------------------------------------- Markdown


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def render(head: dict, base: dict | None) -> str:
    icons = {
        "ok": "✅",
        "stub": "⏳ stub → mock",
        "slow": "💤 slow (integration.yml)",
        "error": "❌ error",
    }
    base_metric = {s["stage"]: s.get("metric") for s in (base or {}).get("stages", [])}
    lines = [
        MARKER,
        "### 🔬 Sample report — AMI ES2004a, 60 s",
        "",
        "Each block runs on the committed sample; stages still stubbed use the pyannote 3.1 mock.",
        "",
        "| Stage | Owner | Status | Check | Result | Base |",
        "|---|---|---|---|---|---|",
    ]
    for s in head["stages"]:
        status = icons[s["status"]] + (
            f"<br>`{s['error'][:120]}`" if s["status"] == "error" else ""
        )
        lines.append(
            f"| `{s['stage']}` #{s['issue']} | {s['owner']} | {status} | {s.get('check', '')} "
            f"| {pct(s['metric'])} | {pct(base_metric.get(s['stage']))} |"
        )
    lines += [
        "",
        f"**End-to-end DER vs AMI reference** ({head['reference_speakers']} reference speakers; "
        "no collar, overlap included)",
        "",
        "| System | DER | False alarm | Miss | Confusion | Speakers | Δ DER vs base |",
        "|---|---|---|---|---|---|---|",
    ]
    base_der = (base or {}).get("systems", {}).get("this branch", {}).get("der")
    for name, m in head["systems"].items():
        delta = ""
        if name == "this branch" and base_der is not None:
            delta = f"{100 * (m['der'] - base_der):+.2f} pp"
        lines.append(
            f"| {name} | **{pct(m['der'])}** | {pct(m['false_alarm'])} | {pct(m['miss'])} "
            f"| {pct(m['confusion'])} | {m['speakers']} | {delta} |"
        )
    real = ", ".join(f"`{s}`" for s in head["real_stages"]) or "none yet (all mocks)"
    lines += ["", f"Real code used: {real}."]
    if base is None:
        lines += ["", "_No baseline: the base branch could not run this report._"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository checkout to evaluate")
    parser.add_argument("--slow", action="store_true", help="also run stages that need models")
    parser.add_argument("--json", type=Path, help="write the raw result here")
    parser.add_argument(
        "--render", type=Path, help="render an existing JSON result instead of running"
    )
    parser.add_argument("--baseline", type=Path, help="JSON result of the base branch, for deltas")
    parser.add_argument("--markdown", type=Path, help="write the Markdown report here")
    args = parser.parse_args()

    head = (
        json.loads(args.render.read_text()) if args.render else run(args.root.resolve(), args.slow)
    )
    if args.json:
        args.json.write_text(json.dumps(head, indent=2))
    base = None
    if args.baseline and args.baseline.exists() and args.baseline.stat().st_size:
        base = json.loads(args.baseline.read_text())
    report = render(head, base)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
