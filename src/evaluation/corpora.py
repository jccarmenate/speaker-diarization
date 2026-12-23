"""Corpus loaders, fixed splits and per-recording strata (#15).

Raw data lives under ``data/raw/<corpus>/`` (never committed; layout and downloads in
``data/README.md``). Splits are committed under ``data/splits/<corpus>/<split>.txt`` (one uri per
line), so every block evaluates on the same recordings. Common Voice uses its own release splits,
which are already disjoint by speaker.

    from src.evaluation.corpora import load
    for rec in load("ami", "test"):
        rec.audio, rec.turns, rec.words, rec.meta
"""

from __future__ import annotations

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf

from src.core.config import ROOT
from src.core.contracts import Turn, Turns, Word, Words

from .harness import strata

DATA_ROOT = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
AMI_MICS = {"ihm": "Mix-Headset", "sdm": "Array1-01"}


@dataclass
class Recording:
    uri: str
    corpus: str
    audio: Path
    turns: Turns | None = None  # reference diarization
    words: Words | None = None  # reference words (with speakers when the corpus has them)
    meta: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- splits


def read_split(corpus: str, split: str) -> list[str]:
    path = SPLITS / corpus / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"no split file {path}; see data/README.md (scripts/make_splits.py)"
        )
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def assign_split(key: str, dev_fraction: float = 0.5, salt: str = "splits-v1") -> str:
    """Deterministic ``"dev"`` / ``"test"`` for a recording or speaker key (hash, no state).

    Split by recording uri for diarization, by speaker id for attributes: same key, same split.
    """
    h = int(hashlib.sha1(f"{salt}:{key}".encode()).hexdigest(), 16) / 16**40
    return "dev" if h < dev_fraction else "test"


def write_splits(corpus: str, keys: Iterable[str], dev_fraction: float = 0.5) -> dict[str, list]:
    """Write ``data/splits/<corpus>/{dev,test}.txt`` with :func:`assign_split`."""
    splits: dict[str, list[str]] = {"dev": [], "test": []}
    for key in sorted(set(keys)):
        splits[assign_split(key, dev_fraction)].append(key)
    (SPLITS / corpus).mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        text = f"# {corpus} {name}: assign_split(dev_fraction={dev_fraction})\n" + "\n".join(items)
        (SPLITS / corpus / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    return splits


# ----------------------------------------------------------------------------- readers


def read_rttm(paths: Iterable[Path]) -> dict[str, Turns]:
    """Turns by uri from RTTM files holding any number of recordings."""
    turns: dict[str, list[Turn]] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0] == "SPEAKER":
                start, dur = float(parts[3]), float(parts[4])
                turns.setdefault(parts[1], []).append(Turn(start, start + dur, parts[7]))
    return {uri: Turns(uri, t) for uri, t in turns.items()}


def _reference(index: dict[str, Turns], uri: str, where: Path) -> Turns:
    if uri not in index:
        raise FileNotFoundError(f"no reference RTTM for {uri} under {where}")
    return index[uri]


def _ami_speakers(meetings_xml: Path) -> dict[str, dict[str, str]]:
    """uri -> {NXT agent letter -> global speaker id}, from corpusResources/meetings.xml."""
    root = ET.parse(meetings_xml).getroot()
    return {
        m.get("observation"): {s.get("nxt_agent"): s.get("global_name") for s in m.iter("speaker")}
        for m in root.iter("meeting")
    }


def _ami_words(folder: Path, uri: str, agents: dict[str, str]) -> Words:
    """Timed words of every speaker of a meeting (AMI manual annotations).

    AMI stores punctuation as separate tokens; they are attached to the speaker's previous word.
    """
    out = []
    for path in sorted(folder.glob(f"{uri}.*.words.xml")):
        speaker = agents[path.name.split(".")[1]]
        previous = None
        for w in ET.parse(path).getroot().iter("w"):
            text = (w.text or "").strip()
            if w.get("punc"):
                if previous:
                    previous.word += text
            elif text and w.get("starttime") is not None:
                start, end = float(w.get("starttime")), float(w.get("endtime"))
                previous = Word(text, start, end, speaker=speaker)
                out.append(previous)
    return Words(uri, "en", sorted(out, key=lambda w: (w.start, w.end)))


def _ami(base: Path, split: str, mic: str = "ihm") -> list[Recording]:
    """AMI: BUT only_words RTTMs (``rttm/``), audio (``amicorpus/``), words (``annotations/``)."""
    index = read_rttm(sorted((base / "rttm").rglob("*.rttm")))
    annotations = base / "annotations"
    agents = _ami_speakers(annotations / "corpusResources" / "meetings.xml")
    return [
        Recording(
            uri,
            "ami",
            base / "amicorpus" / uri / "audio" / f"{uri}.{AMI_MICS[mic]}.wav",
            _reference(index, uri, base / "rttm"),
            _ami_words(annotations / "words", uri, agents[uri]),
            {"mic": mic, "language": "en"},
        )
        for uri in read_split("ami", split)
    ]


def _rttm_corpus(name: str, language: str) -> Callable[[Path, str], list[Recording]]:
    """Corpora shipped as ``audio/<uri>.wav`` + ``rttm/**/*.rttm`` (CALLHOME, Albayzin)."""

    def reader(base: Path, split: str) -> list[Recording]:
        index = read_rttm(sorted((base / "rttm").rglob("*.rttm")))
        return [
            Recording(
                uri,
                name,
                base / "audio" / f"{uri}.wav",
                _reference(index, uri, base / "rttm"),
                meta={"language": language},
            )
            for uri in read_split(name, split)
        ]

    return reader


def _es_recordings(base: Path, split: str) -> list[Recording]:
    """Our Spanish recordings, in the contract layout (annotation guideline, data/README.md)."""
    out = []
    for uri in read_split("es_recordings", split):
        folder = base / uri
        speakers = folder / "speakers.json"
        out.append(
            Recording(
                uri,
                "es_recordings",
                folder / "audio.wav",
                Turns.load(folder),
                Words.load(folder) if (folder / "words.json").exists() else None,
                {
                    "language": "es",
                    "speakers": json.loads(speakers.read_text("utf-8"))
                    if speakers.exists()
                    else [],
                },
            )
        )
    return out


def _common_voice(base: Path, split: str) -> list[Recording]:
    """Common Voice es: one speaker per clip; metadata for the attributes block (P5)."""
    with open(base / f"{split}.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [
        Recording(
            Path(r["path"]).stem,
            "common_voice_es",
            base / "clips" / r["path"],
            meta={
                "language": "es",
                "speaker": r["client_id"],
                "sentence": r.get("sentence", ""),
                "age": r.get("age", ""),
                "gender": r.get("gender", ""),
                "accent": r.get("accents", r.get("accent", "")),
            },
        )
        for r in rows
    ]


READERS: dict[str, Callable[..., list[Recording]]] = {
    "ami": _ami,
    "callhome": _rttm_corpus("callhome", "multi"),
    "albayzin": _rttm_corpus("albayzin", "es"),
    "es_recordings": _es_recordings,
    "common_voice_es": _common_voice,
}


def load(corpus: str, split: str, root: str | Path = DATA_ROOT, **options: Any) -> list[Recording]:
    """Recordings of a corpus split: audio path, reference turns and words, metadata.

    ``options`` go to the reader (AMI: ``mic="ihm" | "sdm"``).
    """
    if corpus not in READERS:
        raise ValueError(f"unknown corpus {corpus!r}; one of {sorted(READERS)}")
    return READERS[corpus](Path(root) / corpus, split, **options)


# ----------------------------------------------------------------------------- strata


def duration(rec: Recording) -> float:
    """Audio duration in seconds (from the file, else the end of the last reference turn)."""
    if rec.audio.exists():
        return float(sf.info(rec.audio).duration)
    return max((t.end for t in rec.turns.turns), default=0.0) if rec.turns else 0.0


def recording_strata(rec: Recording) -> dict[str, str]:
    """K, overlap ω, duration and SNR strata of a recording (for the decision rule, #18)."""
    out = strata(rec.turns) if rec.turns else {}
    d = rec.meta.get("duration", duration(rec))
    out["duration"] = "<5min" if d < 300 else ("5-20min" if d < 1200 else ">=20min")
    out["snr"] = str(rec.meta.get("snr_db", "clean"))
    return out
