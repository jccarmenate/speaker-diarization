"""Write the random-search trials (one full pipeline YAML each) from ``evaluation.search_space``.

    python scripts/random_search.py --out outputs/search/sys_a        # budget and seed from YAML
    python scripts/random_search.py --budget 10 --seed 1 --out outputs/search/smoke

Run each ``trial_XXX.yaml`` with the pipeline on the dev set, then pick the best one with
``src.evaluation.harness.search`` (or compare the outputs with ``scripts/compare_systems.py``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import DEFAULT_CONFIG, load_config  # noqa: E402
from src.evaluation.harness import sample_configs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--budget", type=int, help="number of configurations (default: YAML)")
    p.add_argument("--seed", type=int, help="random seed (default: YAML)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    trials = sample_configs(load_config(args.config), args.budget, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, trial in enumerate(trials):
        (args.out / f"trial_{i:03d}.yaml").write_text(
            yaml.safe_dump(trial, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    print(f"{len(trials)} trials written to {args.out}")


if __name__ == "__main__":
    main()
