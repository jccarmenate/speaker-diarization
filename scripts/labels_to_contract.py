"""Convert an Audacity label export of an annotated recording to the contract files.

    python scripts/labels_to_contract.py data/raw/es_recordings/rec01/labels.txt

Each label is one turn: ``start<TAB>end<TAB>S1: transcription of the turn`` (guideline in
docs/data/annotation_guideline.md). Writes ``turns.rttm`` and ``words.json`` next to the labels
(uri = folder name). Word times are spread over the turn in proportion to their length: a first
estimate that forced alignment (P3) or a manual pass can refine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.contracts import Turn, Turns, Word, Words  # noqa: E402


def convert(labels: Path, language: str = "es") -> tuple[Turns, Words]:
    uri, turns, words = labels.parent.name, [], []
    for n, line in enumerate(labels.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("\\"):  # "\" lines: spectral selection
            continue
        try:
            start, end, label = line.split("\t", 2)
            start, end = float(start), float(end)
        except ValueError:
            raise ValueError(f"{labels}:{n}: expected 'start<TAB>end<TAB>S1: text'") from None
        speaker, _, text = label.partition(":")
        speaker = speaker.strip()
        turns.append(Turn(start, end, speaker))
        tokens = text.split()
        total = sum(map(len, tokens))
        t = start
        for token in tokens:
            step = (end - start) * len(token) / total
            words.append(Word(token, round(t, 3), round(t + step, 3), speaker=speaker))
            t += step
    return Turns(uri, turns), Words(uri, language, sorted(words, key=lambda w: (w.start, w.end)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("labels", type=Path)
    p.add_argument("--language", default="es")
    args = p.parse_args()
    turns, words = convert(args.labels, args.language)
    turns.save(args.labels.parent)
    words.save(args.labels.parent)
    print(
        f"{args.labels.parent}: {len(turns.turns)} turns, {len(words.words)} words, "
        f"speakers {turns.speakers}"
    )


if __name__ == "__main__":
    main()
