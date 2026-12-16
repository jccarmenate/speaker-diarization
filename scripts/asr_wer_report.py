"""WER report of the ASR branch, greedy vs beam search (see src/asr/report.py).

    python scripts/asr_wer_report.py                                  # committed AMI sample
    python scripts/asr_wer_report.py data/interim/ami/dev/*           # any contract folders
    python scripts/asr_wer_report.py --turns diarization              # regions from turns.rttm
    python scripts/asr_wer_report.py --whisper-model openai/whisper-small --beam-sizes 1 5

Writes <out>/report.md, <out>/report.json and every hypothesis as
<out>/<recording>/beam_<k>/words.json (outputs/ is not versioned).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.asr import report  # noqa: E402
from src.core.config import DEFAULT_CONFIG, load_config, section  # noqa: E402
from src.core.testing import SAMPLE_DIR  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folders",
        nargs="*",
        type=Path,
        default=[SAMPLE_DIR],
        help="recording folders in the contract format (default: the AMI sample)",
    )
    parser.add_argument("--beam-sizes", nargs="+", type=int, default=[1, 5])
    parser.add_argument(
        "--turns",
        choices=report.TURN_SOURCES,
        default="reference",
        help="speech regions from the reference turns or the diarization",
    )
    parser.add_argument("--whisper-model", help="override asr.whisper_model of the YAML")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "asr")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> str:
    args = parse_args(argv)
    config = section(load_config(args.config), "asr")
    if args.whisper_model:
        config["whisper_model"] = args.whisper_model

    def save(run: report.Run) -> None:
        run.words.save(args.out / run.uri / f"beam_{run.beam_size}")
        print(
            f"{run.uri} {report.decoding_name(run.beam_size)}: WER {run.errors.wer:.1%} "
            f"({run.seconds:.0f} s)",
            flush=True,
        )

    runs = report.wer_report(args.folders, config, args.beam_sizes, args.turns, on_run=save)
    header = {
        "Whisper": config["whisper_model"],
        "CTC": ", ".join(f"{lang}: {name}" for lang, name in config["ctc_model"].items()),
        "Speech regions": f"{args.turns} turns",
        "Recordings": ", ".join(str(folder) for folder in args.folders),
    }
    markdown = report.format_report(runs, header)
    rows = [
        {
            "recording": run.uri,
            "beam_size": run.beam_size,
            "reference_words": run.errors.reference_words,
            "substitutions": run.errors.substitutions,
            "deletions": run.errors.deletions,
            "insertions": run.errors.insertions,
            "wer": run.errors.wer,
            "seconds": run.seconds,
            "duration": run.duration,
        }
        for run in runs
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(markdown, encoding="utf-8")
    (args.out / "report.json").write_text(
        json.dumps({"header": header, "runs": rows}, indent=2), encoding="utf-8"
    )
    print(markdown)
    return markdown


if __name__ == "__main__":
    main()
