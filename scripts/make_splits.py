"""Write the dev/test split files of a corpus without an official partition.

    python scripts/make_splits.py es_recordings            # then commit data/splits/es_recordings/
    python scripts/make_splits.py albayzin --dev-fraction 0.3

Keys are the recording folders (``<uri>/turns.rttm``) or, failing that, the uris in the RTTM files
under data/raw/<corpus>. The assignment is a hash of the key, so adding recordings later never
moves the existing ones. AMI and CALLHOME use the committed official lists; Common Voice its own
release splits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.corpora import DATA_ROOT, read_rttm, write_splits  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("corpus")
    p.add_argument("--dev-fraction", type=float, default=0.5)
    p.add_argument("--root", type=Path, default=DATA_ROOT)
    args = p.parse_args()

    base = args.root / args.corpus
    keys = [path.parent.name for path in base.glob("*/turns.rttm")]
    keys = keys or list(read_rttm(sorted(base.rglob("*.rttm"))))
    if not keys:
        p.error(f"no recordings under {base}")
    splits = write_splits(args.corpus, keys, args.dev_fraction)
    print({name: len(items) for name, items in splits.items()})


if __name__ == "__main__":
    main()
