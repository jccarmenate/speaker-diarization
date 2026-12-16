"""WER report of the ASR branch: greedy decoding vs beam search on a set of recordings.

Each recording is a folder in the contract format (the committed sample, or what the corpus
loaders write)::

    <folder>/audio.wav               Audio
    <folder>/turns.rttm              Turns of the diarization (where it says someone speaks)
    <folder>/reference/turns.rttm    reference Turns (oracle speech regions, reduction R2)
    <folder>/reference/words.json    reference Words: the transcript and its language

For every beam size, each recording is transcribed with the language of its reference (the
language is known, so it is fixed) and compared with the reference after normalisation
(:mod:`src.asr.text`). The corpus WER adds up the errors of all recordings and divides by all
their reference words; it is not the mean of the per-recording WERs. Speed is given as the
real-time factor (RTF): processing seconds per second of audio, so RTF < 1 is faster than real
time.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.core.contracts import Audio, Turns, Words

from .text import WordErrors, word_error_rate
from .transcription import transcribe_audio

TURN_SOURCES = ("reference", "diarization")


@dataclass(frozen=True)
class Run:
    """One recording transcribed with one beam size."""

    uri: str
    beam_size: int
    errors: WordErrors
    seconds: float  # processing time
    duration: float  # audio duration
    words: Words  # the hypothesis

    @property
    def rtf(self) -> float:
        return self.seconds / self.duration if self.duration else 0.0


def evaluate(folder: str | Path, config: dict, beam_size: int, turns: str = "reference") -> Run:
    """Transcribe the recording in ``folder`` with ``beam_size`` and score it against its
    reference. ``turns`` chooses the speech regions: ``"reference"`` (oracle) or
    ``"diarization"`` (the folder's turns.rttm)."""
    if turns not in TURN_SOURCES:
        raise ValueError(f"turns must be one of {TURN_SOURCES}, got {turns!r}")
    folder = Path(folder)
    audio = Audio.load(folder)
    speech = Turns.load(folder / "reference" if turns == "reference" else folder)
    reference = Words.load(folder / "reference")
    run_config = config | {"beam_size": beam_size, "language": reference.language}
    start = time.perf_counter()
    words = transcribe_audio(audio, speech, run_config)
    seconds = time.perf_counter() - start
    errors = word_error_rate(reference.text(), words.text(), reference.language)
    return Run(audio.uri or folder.name, beam_size, errors, seconds, audio.duration, words)


def wer_report(
    folders: Iterable[str | Path],
    config: dict,
    beam_sizes: Sequence[int] = (1, 5),
    turns: str = "reference",
    on_run: Callable[[Run], None] | None = None,
) -> list[Run]:
    """:func:`evaluate` every folder with every beam size; ``on_run`` is called after each one."""
    if not beam_sizes:
        raise ValueError("beam_sizes is empty")
    runs = []
    for beam_size in beam_sizes:
        for folder in folders:
            run = evaluate(folder, config, beam_size, turns)
            if on_run is not None:
                on_run(run)
            runs.append(run)
    return runs


def corpus_errors(runs: Iterable[Run]) -> WordErrors:
    """Errors of a set of runs added up (the corpus WER is ``.wer`` of the sum)."""
    return sum((run.errors for run in runs), WordErrors())


def decoding_name(beam_size: int) -> str:
    return "greedy" if beam_size == 1 else f"beam {beam_size}"


def format_report(runs: Sequence[Run], header: dict[str, str] | None = None) -> str:
    """Markdown report: corpus totals per decoding, then every recording."""
    lines = ["# ASR WER report", ""]
    for key, value in (header or {}).items():
        lines.append(f"- **{key}:** {value}")
    lines += [
        "",
        "## Corpus (errors added over all recordings)",
        "",
        "| Decoding | Recordings | N | S | D | I | WER | RTF |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for beam_size in dict.fromkeys(run.beam_size for run in runs):
        group = [run for run in runs if run.beam_size == beam_size]
        total = corpus_errors(group)
        seconds = sum(run.seconds for run in group)
        duration = sum(run.duration for run in group)
        rtf = seconds / duration if duration else 0.0
        lines.append(
            f"| {decoding_name(beam_size)} | {len(group)} | {_counts(total)} "
            f"| **{total.wer:.1%}** | {rtf:.2f} |"
        )
    lines += [
        "",
        "## Recordings",
        "",
        "| Recording | Decoding | N | S | D | I | WER | Time (s) | RTF |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in sorted(runs, key=lambda r: (r.uri, r.beam_size)):
        lines.append(
            f"| {run.uri} | {decoding_name(run.beam_size)} | {_counts(run.errors)} "
            f"| {run.errors.wer:.1%} | {run.seconds:.1f} | {run.rtf:.2f} |"
        )
    lines += [
        "",
        "N = reference words after normalisation (fillers removed); S/D/I = substitutions, "
        "deletions, insertions; RTF = processing time / audio duration.",
        "",
    ]
    return "\n".join(lines)


def _counts(errors: WordErrors) -> str:
    return (
        f"{errors.reference_words} | {errors.substitutions} | {errors.deletions} "
        f"| {errors.insertions}"
    )
