"""Run a pyannote reference pipeline on a corpus split and compare its DER with Table 1 (#17).

    # pyannote 3.1 (main environment: pip install -e ".[diarization,evaluation]")
    python scripts/run_baseline.py --pipeline 3.1 --corpus ami --split test --mic ihm
    python scripts/run_baseline.py --pipeline 3.1 --sample          # the committed 60 s mock

    # pyannote 4.0 community-1 (VBx) needs its own environment (the extra pins 3.4.0):
    #   python -m venv .venv-pa4 && .venv-pa4/Scripts/pip install -e . "pyannote.audio>=4.0,<5"
    python scripts/run_baseline.py --pipeline community-1 --corpus callhome --split test

The models are gated: accept their terms on Hugging Face and set HF_TOKEN. Writes
``<out>/<uri>/turns.rttm`` (plus ``turns_exclusive.rttm`` with 4.0) and ``<out>/run.json`` with
DER/JER, RTF and the published DER. Intermediate tensors for the mocks: scripts/make_mocks.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.contracts import ExclusiveTurns, Turn, Turns  # noqa: E402
from src.core.testing import SAMPLE_DIR  # noqa: E402
from src.evaluation.corpora import Recording, load  # noqa: E402
from src.evaluation.harness import evaluate  # noqa: E402
from src.evaluation.metrics import aggregate  # noqa: E402

PIPELINES = {
    "3.1": "pyannote/speaker-diarization-3.1",
    "community-1": "pyannote/speaker-diarization-community-1",
}
# Table 1: published DER % (pyannote-audio README benchmark, 2025-09; no collar, overlap scored).
# CALLHOME is part 2, our test split.
PUBLISHED = {
    ("3.1", "ami", "ihm"): 18.8,
    ("3.1", "ami", "sdm"): 22.7,
    ("3.1", "callhome", None): 28.5,
    ("community-1", "ami", "ihm"): 17.0,
    ("community-1", "ami", "sdm"): 19.9,
    ("community-1", "callhome", None): 26.7,
}


def to_turns(annotation: Any, uri: str, cls: type[Turns] = Turns) -> Turns:
    """pyannote ``Annotation`` -> contract turns (sub-millisecond segments dropped: RTTM resolution)."""
    return cls(
        uri,
        [
            Turn(seg.start, seg.end, str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)
            if round(seg.end * 1000) > round(seg.start * 1000)
        ],
    )


def run(
    pipeline: Any, recordings: list[Recording], out: Path, as_tensor: Any = None
) -> dict[str, Any]:
    """Diarize every recording, write the turns and score them against the reference."""
    if as_tensor is None:
        from torch import from_numpy as as_tensor

    hypotheses, per_recording = {}, {}
    for rec in recordings:
        waveform, sr = sf.read(rec.audio, dtype="float32", always_2d=True)
        start = time.perf_counter()
        audio = {"waveform": as_tensor(waveform.T.copy()), "sample_rate": sr, "uri": rec.uri}
        output = pipeline(audio)  # (channel, time) tensor: no torchaudio/ffmpeg decoding
        elapsed = time.perf_counter() - start
        # pyannote 4.x returns an object with both diarizations; 3.x the Annotation itself.
        turns = to_turns(getattr(output, "speaker_diarization", output), rec.uri)
        turns.save(out / rec.uri)
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        if exclusive is not None:
            to_turns(exclusive, rec.uri, ExclusiveTurns).save(out / rec.uri)
        hypotheses[rec.uri] = turns
        per_recording[rec.uri] = {"seconds": elapsed, "audio_seconds": len(waveform) / sr}

    scores = evaluate({r.uri: r.turns for r in recordings}, hypotheses)
    for uri, s in scores.items():
        per_recording[uri].update(
            der=s["der"], jer=s["jer"], speakers=len(hypotheses[uri].speakers)
        )
    total = aggregate(scores.values())
    seconds = sum(r["seconds"] for r in per_recording.values())
    audio = sum(r["audio_seconds"] for r in per_recording.values())
    return {
        "der": total["der"],
        "jer": total["jer"],
        "rtf": seconds / audio,
        "per_recording": per_recording,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pipeline", choices=sorted(PIPELINES), required=True)
    p.add_argument("--corpus")
    p.add_argument("--split", default="test")
    p.add_argument("--mic", choices=["ihm", "sdm"], default="ihm", help="AMI only")
    p.add_argument("--sample", action="store_true", help="run on the committed mock instead")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not (args.sample or args.corpus):
        p.error("give --corpus or --sample")

    import torch
    from pyannote.audio import Pipeline

    if args.sample:
        reference = Turns.load(SAMPLE_DIR / "reference")
        recordings = [Recording(reference.uri, "ami", SAMPLE_DIR / "audio.wav", reference)]
        name, mic = "sample", "ihm"
    else:
        options = {"mic": args.mic} if args.corpus == "ami" else {}
        recordings = load(args.corpus, args.split, **options)
        mic = args.mic if args.corpus == "ami" else None
        name = f"{args.corpus}_{args.split}" + (f"_{mic}" if mic else "")
    out = args.out or ROOT / "outputs" / "baselines" / args.pipeline / name

    pipeline = Pipeline.from_pretrained(PIPELINES[args.pipeline])  # token from HF_TOKEN
    if pipeline is None:
        sys.exit("could not load the pipeline: set HF_TOKEN and accept the model terms on HF")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline.to(torch.device(device))

    result = run(pipeline, recordings, out)
    published = PUBLISHED.get((args.pipeline, args.corpus, mic))
    meta = {
        "pipeline": args.pipeline,
        "model": PIPELINES[args.pipeline],
        "pyannote.audio": version("pyannote.audio"),
        "corpus": args.corpus or "sample",
        "split": args.split,
        "mic": mic,
        "device": device,
        "published_der": published,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(meta | result, indent=2), encoding="utf-8")
    ref = f"{published:.1f}" if published is not None else "–"
    print("| Pipeline | Set | DER % | Published % | JER % | RTF |\n|---|---|---|---|---|---|")
    print(
        f"| {args.pipeline} | {name} | {100 * result['der']:.1f} | {ref} "
        f"| {100 * result['jer']:.1f} | {result['rtf']:.3f} |"
    )


if __name__ == "__main__":
    main()
