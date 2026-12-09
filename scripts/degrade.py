"""Build the MUSAN-degraded copies of a corpus split (20/10/5/0 dB by default).

    python scripts/degrade.py --corpus ami --split test
    python scripts/degrade.py --corpus es_recordings --split test --snr 10 0 --out data/interim/degraded

Writes ``<out>/<corpus>_<split>_snr<X>/<uri>/`` in the contract layout (audio.wav, turns.rttm,
words.json, degradation.json). Needs MUSAN under data/raw/musan (data/README.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.corpora import DATA_ROOT, load  # noqa: E402
from src.evaluation.degradation import SNRS_DB, degrade, musan_noises  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--corpus", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--snr", type=float, nargs="+", default=list(SNRS_DB))
    p.add_argument("--root", type=Path, default=DATA_ROOT)
    p.add_argument("--musan", type=Path, default=DATA_ROOT / "musan")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "interim" / "degraded")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    noises = musan_noises(args.musan)
    if not noises:
        p.error(f"no MUSAN noise files under {args.musan / 'noise'}")
    recordings = load(args.corpus, args.split, args.root)
    for snr in args.snr:
        out = args.out / f"{args.corpus}_{args.split}_snr{snr:g}"
        for rec in recordings:
            degrade(rec, noises, snr, out, args.seed)
        print(f"{len(recordings)} recordings at {snr:g} dB -> {out}")


if __name__ == "__main__":
    main()
