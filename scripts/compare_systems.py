"""Compare diarization systems against a baseline and write the Markdown report.

    python scripts/compare_systems.py --reference data/interim/ami/test/reference \
        --system pyannote31=outputs/baselines/pyannote31/ami_test \
        --system pyannote40=outputs/baselines/pyannote40/ami_test \
        --baseline pyannote31 --out outputs/reports/ami_test.md --json outputs/reports/ami_test.json

Every folder holds one ``<uri>/turns.rttm`` per recording. Bootstrap size and alpha come from
the ``evaluation`` section of the YAML.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import DEFAULT_CONFIG, load_config, section  # noqa: E402
from src.evaluation.harness import compare, load_turns, render  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--baseline", required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out", type=Path, help="Markdown report (default: stdout)")
    p.add_argument("--json", type=Path, help="also write the full result as JSON")
    args = p.parse_args()

    systems = {}
    for item in args.system:
        name, _, folder = item.partition("=")
        systems[name] = load_turns(folder)
    if args.baseline not in systems:
        p.error(f"--baseline {args.baseline} is not one of the --system names")
    references = load_turns(args.reference)
    if not references:
        p.error(f"no <uri>/turns.rttm under {args.reference}")

    ev = section(load_config(args.config), "evaluation")
    result = compare(
        references,
        systems,
        args.baseline,
        b=ev.get("bootstrap", 1000),
        alpha=ev.get("alpha", 0.05),
        seed=ev.get("seed", 0),
    )
    report = render(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
