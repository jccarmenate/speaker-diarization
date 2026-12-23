"""WDER / cpWER of the word-speaker fusion on the AMI sample (issue #11 acceptance criterion).

Rows: the oracle transcript (R5, the committed reference words without speakers) and, if given,
a real ASR transcript (``words.json`` from src.asr.transcribe, e.g. written by
scripts/asr_walkthrough.py), each fused with the reference turns and with pyannote's turns.

    python scripts/fusion_report.py                                  # R5 only
    python scripts/fusion_report.py --asr-words path/to/words.json   # + real ASR

Prints a Markdown table for the PR description. Needs P6's metrics (src/evaluation/metrics.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--asr-words", type=Path, help="words.json of a real ASR run on the sample")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from src.core.config import load_config, section
    from src.core.contracts import Words
    from src.core.testing import load_sample
    from src.evaluation import metrics
    from src.fusion import assign_speakers

    sample, cfg = load_sample(), section(load_config(), "fusion")
    transcripts = {"R5 (oracle words)": sample.words}
    if args.asr_words:
        transcripts["real ASR"] = Words.load(args.asr_words)
    diarizations = {
        "reference": (sample.reference_turns, None),
        "pyannote 3.1": (sample.turns, sample.exclusive_turns),
    }

    rows = ["| Words | Turns | WER | WDER | cpWER |", "|---|---|---|---|---|"]
    for words_name, words in transcripts.items():
        text_wer = metrics.wer(sample.reference_words, words)
        for turns_name, (turns, exclusive) in diarizations.items():
            assigned = assign_speakers(words, turns, exclusive, cfg)
            rows.append(
                f"| {words_name} | {turns_name} | {text_wer:.1%} "
                f"| {metrics.wder(sample.reference_words, assigned):.1%} "
                f"| {metrics.cpwer(sample.reference_words, assigned):.1%} |"
            )
    print("\n".join(rows))


if __name__ == "__main__":
    main()
