"""Regenerate every mock in data/mocks/ami_sample (one artifact per contract).

    python scripts/make_mocks.py                    # AMI ES2004a, 700-760 s
    python scripts/make_mocks.py --start 565 --duration 60

What it does:
1. downloads AMI ES2004a (audio, reference RTTM, word annotations) into data/raw/ami if missing;
2. cuts the clip and builds the oracle reference (turns, words with speaker, speaker metadata);
3. runs pyannote 3.1 step by step (same calls as ``SpeakerDiarization.apply``) to capture every
   intermediate tensor, and checks the result equals ``apply()``;
4. calls the registered ``make_mock`` of **every contract** (src/core/contracts) and saves them.

Run it after changing a contract or its mock builder, and commit data/mocks in the same PR.
Requires ``pip install -e ".[diarization]"`` and Hugging Face access to pyannote/segmentation-3.0
and pyannote/speaker-diarization-3.1 (token in HF_TOKEN, .env or `huggingface-cli login`).
AMI Meeting Corpus: CC BY 4.0 (https://groups.inf.ed.ac.uk/ami/corpus/license.shtml).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.contracts import (  # noqa: E402
    CONTRACTS,
    MOCK_BUILDERS,
    MockContext,
    ReferenceSpeaker,
    Turns,
    Word,
    Words,
)
from src.core.testing import diarization_error  # noqa: E402

MEETING = "ES2004a"
RAW = ROOT / "data" / "raw" / "ami"
OUT = ROOT / "data" / "mocks" / "ami_sample"
URI = OUT.name
PIPELINE = "pyannote/speaker-diarization-3.1"
AMI = "https://groups.inf.ed.ac.uk/ami"
DOWNLOADS = {
    f"{MEETING}.Mix-Headset.wav": f"{AMI}/AMICorpusMirror/amicorpus/{MEETING}/audio/{MEETING}.Mix-Headset.wav",
    f"{MEETING}.rttm": "https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/main/"
    f"only_words/rttms/test/{MEETING}.rttm",
    "ami_public_manual_1.6.2.zip": f"{AMI}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
}


# ----------------------------------------------------------------------------- AMI reference


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        if not (RAW / name).exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, RAW / name)


def reference(start: float, end: float):
    """Reference turns, words (with speaker, punctuation attached) and speakers of the clip."""
    turns = []
    for line in (RAW / f"{MEETING}.rttm").read_text().splitlines():
        p = line.split()
        a, b = float(p[3]), float(p[3]) + float(p[4])
        if b > start and a < end:
            turns.append((max(a, start) - start, min(b, end) - start, p[7]))

    with zipfile.ZipFile(RAW / "ami_public_manual_1.6.2.zip") as z:
        meetings = ET.fromstring(z.read("corpusResources/meetings.xml"))
        participants = ET.fromstring(z.read("corpusResources/participants.xml"))
        agents = {
            s.get("nxt_agent"): s.get("global_name")
            for m in meetings
            if m.get("observation") == MEETING
            for s in m
        }
        words = []
        for agent, speaker in agents.items():
            tokens = []
            for w in ET.fromstring(z.read(f"words/{MEETING}.{agent}.words.xml")):
                if (
                    not w.tag.endswith("w")
                    or w.get("starttime") is None
                    or not (w.text or "").strip()
                ):
                    continue
                a, b = float(w.get("starttime")), float(w.get("endtime"))
                if w.get("punc") == "true":
                    if tokens and tokens[-1]["end"] >= a - 0.01:
                        tokens[-1]["word"] += w.text.strip()
                    continue
                tokens.append({"word": w.text.strip(), "start": a, "end": b, "speaker": speaker})
            words += [
                {**t, "start": round(t["start"] - start, 3), "end": round(t["end"] - start, 3)}
                for t in tokens
                if t["start"] >= start and t["end"] <= end
            ]
    words.sort(key=lambda w: (w["start"], w["end"]))

    present = {t[2] for t in turns}
    speakers = []
    for p in participants:
        if p.get("{http://nite.sourceforge.net/}id") in present:
            age = p.get("age_at_collection")
            speakers.append(
                ReferenceSpeaker(
                    label=p.get("{http://nite.sourceforge.net/}id"),
                    sex={"F": "female", "M": "male"}.get(p.get("sex")),
                    age=float(age) if age else None,
                    native_language=p.get("native_language"),
                )
            )
    return turns, words, speakers


# ----------------------------------------------------------------------------- pyannote 3.1


def run_pyannote(waveform: np.ndarray, sample_rate: int) -> dict:
    """Same steps as SpeakerDiarization.apply (pyannote 3.1), keeping every intermediate output."""
    import torch
    from pyannote.audio import Inference, Pipeline
    from pyannote.audio.utils.powerset import Powerset

    token = os.environ.get("HF_TOKEN") or None
    pipeline = Pipeline.from_pretrained(PIPELINE, use_auth_token=token)
    file = {
        "waveform": torch.from_numpy(waveform[None]).float(),
        "sample_rate": sample_rate,
        "uri": URI,
    }

    segmentations = pipeline.get_segmentations(file)  # (C, F, K) binarized (powerset argmax)
    model = pipeline._segmentation.model
    window = segmentations.sliding_window
    frames = model.receptive_field

    # soft s: speaker marginals of the powerset posteriors
    raw = Inference(
        model,
        duration=window.duration,
        step=window.step,
        skip_aggregation=True,
        skip_conversion=True,
    )(file)
    spec = model.specifications
    mapping = Powerset(len(spec.classes), spec.powerset_max_classes).mapping.numpy()
    posteriors = np.exp(raw.data)
    assert np.allclose(posteriors.sum(-1), 1, atol=1e-3), "expected log-softmax powerset outputs"
    seg_soft = posteriors @ mapping

    count = pipeline.speaker_count(segmentations, frames, warm_up=(0.0, 0.0))
    embeddings = pipeline.get_embeddings(
        file, segmentations, exclude_overlap=pipeline.embedding_exclude_overlap
    )
    hard_clusters, _, centroids = pipeline.clustering(
        embeddings=embeddings,
        segmentations=segmentations,
        num_clusters=None,
        min_clusters=1,
        max_clusters=np.inf,
        file=file,
        frames=frames,
    )
    inactive = np.sum(segmentations.data, axis=1) == 0
    hard_clusters[inactive] = -2

    def to_turns(cnt) -> list[tuple[float, float, str]]:
        discrete = pipeline.reconstruct(segmentations, hard_clusters, cnt)
        annotation = pipeline.to_annotation(
            discrete, min_duration_on=0.0, min_duration_off=pipeline.segmentation.min_duration_off
        )
        out = [
            (s.start, s.end, f"SPEAKER_{int(k):02d}")
            for s, _, k in annotation.itertracks(yield_label=True)
        ]
        return out, discrete

    turns, discrete = to_turns(count)
    exclusive_count = type(count)(np.minimum(count.data, 1), count.sliding_window)
    exclusive_turns, _ = to_turns(exclusive_count)

    # sanity check: our step-by-step run equals pipeline.apply()
    applied = pipeline(file)
    check = Turns(URI, [(s.start, s.end, k) for s, _, k in applied.itertracks(yield_label=True)])
    der = diarization_error(check, Turns(URI, turns))["der"]
    assert der < 1e-3, f"step-by-step run differs from apply() (DER {der:.4f})"

    # n_wk = frames of the mask pyannote actually used for e[c, k] (get_embeddings): the clean
    # (non-overlapped) frames, or every active frame when there are too few clean ones.
    b = segmentations.data.astype(np.uint8)
    n_active = b.sum(axis=1)
    n_clean = (b * (b.sum(axis=2, keepdims=True) < 2)).sum(axis=1)
    if pipeline.embedding_exclude_overlap:
        emb_model = pipeline._embedding
        num_samples = window.duration * emb_model.sample_rate
        min_num_frames = math.ceil(b.shape[1] * emb_model.min_num_samples / num_samples)
        n_wk = np.where(n_clean > min_num_frames, n_clean, n_active)
    else:
        n_wk = n_active
    # pyannote also embeds silent local speakers (empty mask -> meaningless vector, never
    # clustered); the contract marks them NaN so `SpeakerEmbeddings.active` is reliable.
    embeddings = embeddings.copy()
    embeddings[n_active == 0] = np.nan

    return {
        "seg_soft": seg_soft.astype(np.float32),
        "seg_hard": b,
        "window_starts": window.start + np.arange(b.shape[0]) * window.step,
        "window_duration": window.duration,
        "window_step": window.step,
        "frame_start": frames.start,
        "frame_duration": frames.duration,
        "frame_step": frames.step,
        "embeddings": embeddings.astype(np.float32),
        "n_wk": n_wk.astype(np.int32),
        "hard_clusters": np.where(hard_clusters < 0, -1, hard_clusters).astype(np.int32),
        "centroids": centroids.astype(np.float32),
        "turns": turns,
        "exclusive_turns": exclusive_turns,
        "golden": {
            "count": count.data[:, 0].astype(np.int8),
            "count_frame_start": count.sliding_window.start,
            "count_frame_step": count.sliding_window.step,
            "discrete": discrete.data.astype(np.uint8),
        },
    }


def optimal_mapping(hyp: list, ref: list) -> dict[str, str]:
    from scipy.optimize import linear_sum_assignment

    h_ids, r_ids = sorted({t[2] for t in hyp}), sorted({t[2] for t in ref})
    table = np.zeros((len(h_ids), len(r_ids)))
    for a, b, h in hyp:
        for c, d, r in ref:
            table[h_ids.index(h), r_ids.index(r)] += max(0.0, min(b, d) - max(a, c))
    rows, cols = linear_sum_assignment(-table)
    return {h_ids[i]: r_ids[j] for i, j in zip(rows, cols) if table[i, j] > 0}


# ----------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", type=float, default=700.0)
    parser.add_argument("--duration", type=float, default=60.0)
    args = parser.parse_args()
    start, end = args.start, args.start + args.duration

    download()
    audio, sr = sf.read(RAW / f"{MEETING}.Mix-Headset.wav", dtype="float32")
    assert sr == 16_000 and audio.ndim == 1
    waveform = audio[int(start * sr) : int(end * sr)]
    ref_turns, ref_words, speakers = reference(start, end)

    print("running pyannote 3.1 ...")
    out = run_pyannote(waveform, sr)
    golden = out.pop("golden")
    ctx = MockContext(
        uri=URI,
        sample_rate=sr,
        waveform=waveform,
        reference_turns=ref_turns,
        reference_words=ref_words,
        reference_speakers=speakers,
        **out,
    )
    ctx.label_to_reference = optimal_mapping(ctx.turns, ref_turns)

    missing = [c.__name__ for c in CONTRACTS if c not in MOCK_BUILDERS]
    assert not missing, f"contracts without a mock builder: {missing}"
    for contract in CONTRACTS:
        path = MOCK_BUILDERS[contract](ctx).save(OUT)
        print(f"  {contract.__name__:<18} -> {path.relative_to(ROOT)}")

    Turns(URI, ref_turns).save(OUT / "reference")
    Words(URI, "en", [Word(**w) for w in ref_words]).save(OUT / "reference")
    (OUT / "reference" / "speakers.json").write_text(
        json.dumps([s.__dict__ for s in speakers], indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "golden").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "golden" / "pyannote.npz", **golden)

    import pyannote.audio

    der = diarization_error(Turns(URI, ref_turns), Turns(URI, ctx.turns))
    manifest = {
        "source": f"AMI {MEETING} Mix-Headset, {start:.0f}-{end:.0f} s (CC BY 4.0)",
        "reference_rttm": "BUTSpeechFIT/AMI-diarization-setup only_words",
        "pipeline": PIPELINE,
        "pyannote.audio": pyannote.audio.__version__,
        "num_reference_speakers": len({t[2] for t in ref_turns}),
        "num_pyannote_speakers": len({t[2] for t in ctx.turns}),
        "pyannote_der_vs_reference": round(der["der"], 4),
        "label_to_reference": ctx.label_to_reference,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
