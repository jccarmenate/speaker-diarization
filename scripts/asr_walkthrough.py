"""Run the ASR branch stage by stage on one recording and print what every stage returns.

    python scripts/asr_walkthrough.py                                   # committed AMI sample
    python scripts/asr_walkthrough.py --turns diarization               # sample, pyannote regions
    python scripts/asr_walkthrough.py my_audio.mp3 --language en        # any audio/video file
    python scripts/asr_walkthrough.py my_audio.mp3 --whisper-model openai/whisper-small

For a file there is no diarization yet, so the whole recording is taken as speech (one turn).
The words are written to <out>/words.json. The stages are the same as in transcribe().
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.asr import preprocess  # noqa: E402
from src.asr.alignment import align_words  # noqa: E402
from src.asr.regions import regions_from_config  # noqa: E402
from src.asr.text import word_error_rate  # noqa: E402
from src.asr.transcription import words_of_region  # noqa: E402
from src.asr.wav2vec import CtcModel, ctc_model_name  # noqa: E402
from src.asr.whisper import region_samples, whisper_regions  # noqa: E402
from src.core.config import load_config, section  # noqa: E402
from src.core.contracts import Audio, Turns, Words  # noqa: E402
from src.core.testing import SAMPLE_DIR  # noqa: E402


def title(text: str) -> None:
    print(f"\n{'=' * 100}\n{text}\n{'=' * 100}")


def ctc_reading(emissions) -> str:
    """What the CTC model hears on its own: best class per frame, repeats merged, blanks out."""
    names = {i: c for c, i in emissions.vocabulary.items()}
    best = emissions.log_probs.argmax(axis=1)
    chars = [
        names[int(k)]
        for i, k in enumerate(best)
        if k != emissions.blank and (i == 0 or k != best[i - 1])
    ]
    return "".join(chars).replace(emissions.delimiter or "|", " ").strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "audio", nargs="?", type=Path, help="audio/video file (default: AMI sample)"
    )
    parser.add_argument(
        "--turns",
        choices=("reference", "diarization"),
        default="reference",
        help="sample only: speech from the reference or pyannote turns",
    )
    parser.add_argument("--language", help="override asr.language (null = detect)")
    parser.add_argument("--whisper-model", help="override asr.whisper_model")
    parser.add_argument("--beam-size", type=int, help="override asr.beam_size")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "asr" / "walkthrough")
    args = parser.parse_args()

    config = load_config()
    asr = section(config, "asr")
    for key, value in (
        ("language", args.language),
        ("whisper_model", args.whisper_model),
        ("beam_size", args.beam_size),
    ):
        if value is not None:
            asr[key] = value
    reference = None

    title("1. Audio (preprocessing: mono, 16 kHz, float32 in [-1, 1])")
    if args.audio is None:
        audio = Audio.load(SAMPLE_DIR)
        turns = Turns.load(SAMPLE_DIR / "reference" if args.turns == "reference" else SAMPLE_DIR)
        reference = Words.load(SAMPLE_DIR / "reference")
        asr["language"] = reference.language
        print(f"AMI sample: {SAMPLE_DIR}")
    else:
        audio = preprocess(args.audio, section(config, "preprocessing"))
        turns = Turns(audio.uri, [(0.0, audio.duration, "SPEAKER_00")])
    print(
        f"uri={audio.uri!r}  duration={audio.duration:.2f} s  sample_rate={audio.sample_rate}  "
        f"samples={audio.waveform.size}  peak={np.abs(audio.waveform).max():.3f}"
    )

    title("2. Turns (who speaks when; the ASR only uses where someone speaks)")
    print(f"{len(turns.turns)} turns, speakers {turns.speakers}")
    for t in turns.turns[:8]:
        print(f"  {t.start:7.2f}-{t.end:7.2f}  {t.speaker}")
    if len(turns.turns) > 8:
        print(f"  ... ({len(turns.turns) - 8} more)")

    title(
        "3. Speech regions for Whisper (union of turns, gaps < "
        f"{asr['min_region_gap_s']} s merged, <= {asr['max_region_duration_s']} s, "
        f"< {asr['min_region_duration_s']} s joined to a neighbour)"
    )
    regions = regions_from_config(turns, asr)
    for start, end in regions:
        print(f"  {start:7.2f}-{end:7.2f}  ({end - start:5.2f} s)")

    title(
        f"4. Whisper ({asr['whisper_model']}, language={asr['language']}, "
        f"beam_size={asr['beam_size']})"
    )
    t0 = time.perf_counter()
    language, texts = whisper_regions(audio, regions, asr)
    print(f"language used: {language}   ({time.perf_counter() - t0:.1f} s)")
    for region in texts:
        print(f"\n  [{region.start:.2f}-{region.end:.2f}] {region.text}")
        print(f"  words: {region.words()}")

    ctc = CtcModel(ctc_model_name(asr, language), audio.sample_rate)
    all_words = []
    for region in texts:
        words = region.words()
        if not words:
            continue
        title(f"5. CTC + Viterbi on region {region.start:.2f}-{region.end:.2f} ({ctc.model_name})")
        emissions = ctc.emissions(region_samples(audio, (region.start, region.end)))
        if emissions is None:
            print("region shorter than one CTC frame: every word will be interpolated")
        else:
            print(
                f"{emissions.log_probs.shape[0]} frames x {emissions.log_probs.shape[1]} classes,"
                f" {emissions.frame_duration * 1000:.1f} ms per frame"
            )
            print(f"what the CTC hears alone: {ctc_reading(emissions)}")
            aligned = align_words(
                emissions.log_probs,
                words,
                emissions.vocabulary,
                emissions.blank,
                emissions.delimiter,
            )
            print(
                f"aligned {sum(a.aligned for a in aligned)}/{len(aligned)} words "
                "(frames are relative to the region start)"
            )
        result = words_of_region(region, emissions, asr["interpolation_fallback"])
        print(f"\n  {'word':<18}{'start':>8}{'end':>8}{'conf':>7}  interpolated")
        for w in result:
            conf = "-" if w.conf is None else f"{w.conf:.2f}"
            print(f"  {w.word:<18}{w.start:8.3f}{w.end:8.3f}{conf:>7}  {w.interpolated}")
        all_words += result

    title("6. Words contract (words.json)")
    words = Words(uri=audio.uri, language=language or "und", words=all_words)
    path = words.save(args.out)  # validates the contract before writing
    confs = [w.conf for w in words.words if w.conf is not None]
    print(
        f"{len(words.words)} words, {sum(w.interpolated for w in words.words)} interpolated, "
        f"mean conf {np.mean(confs) if confs else float('nan'):.2f}"
    )
    print(f"valid contract written to {path}")
    if reference is not None:
        errors = word_error_rate(reference.text(), words.text(), reference.language)
        print(
            f"WER vs reference: {errors.wer:.1%}  (S={errors.substitutions} "
            f"D={errors.deletions} I={errors.insertions} N={errors.reference_words})"
        )


if __name__ == "__main__":
    main()
