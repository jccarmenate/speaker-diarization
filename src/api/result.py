"""Artifacts of one pipeline run -> ``Recording`` and ``Result`` of the API (docs/api/openapi.yaml).

The run folder is the one written by ``python -m src.pipeline`` (#20). Nothing is computed by a
model here: contracts are read and regrouped, and only two things are derived from them, the
overlaps (from the turns) and the waveform peaks (from the audio).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.core.contracts import Attributes, Audio, IdentityMap, Turn, Turns, Words
from src.fusion.transcript import group_utterances

#: API stage -> names of the pipeline stages it groups (``seconds`` in run.json), in order.
STAGES = {
    "preprocess": ("preprocess",),
    "segment": ("segment", "oracle R3", "oracle R2"),
    "identify": (
        "embed",
        "cluster",
        "oracle R4",
        "reconstruct",
        "reconstruct (exclusive)",
        "score_clusters",
    ),
    "transcribe": ("transcribe",),
    "assign": ("assign_speakers", "transcript", "style"),
    "profile": ("attributes", "identity"),
}
WAVEFORM_POINTS = 1200


def build_result(folder: str | Path, recording_id: str) -> dict[str, Any]:
    """The ``Result`` of the run stored in ``folder``, as JSON-ready data."""
    folder = Path(folder)
    audio, turns, words = Audio.load(folder), Turns.load(folder), Words.load(folder)
    style = _read(folder / "style.json")
    run = _read(folder / "run.json")
    attributes = _optional(Attributes, folder)
    identity = _optional(IdentityMap, folder)

    speakers = []
    for label in sorted(style):
        profile = attributes.speakers.get(label) if attributes else None
        match = identity.mapping.get(label) if identity else None
        speakers.append(
            {
                "label": label,
                "name": None,
                "identity": asdict(match) if match else None,
                "style": style[label],
                "attributes": asdict(profile) if profile else None,
            }
        )

    utterances = []
    for u in group_utterances(words):
        spoken = [{k: v for k, v in asdict(w).items() if k != "speaker"} for w in u.words]
        utterances.append({"speaker": u.speaker, "start": u.start, "end": u.end, "words": spoken})

    return {
        "recording_id": recording_id,
        "language": words.language,
        "duration_s": audio.duration,
        "speakers": speakers,
        "turns": [t._asdict() for t in turns.turns],
        "overlaps": find_overlaps(turns.turns),
        "utterances": utterances,
        "waveform": waveform(audio.waveform),
        "attributes_calibrated": attributes.calibrated if attributes else None,
        "stages": stages(run["seconds"], run["skipped"]),
        "rtf": run["rtf"],
        "files": sorted(f.name for f in folder.iterdir() if f.is_file()),
    }


def build_recording(folder: str | Path, recording_id: str) -> dict[str, Any]:
    """The ``Recording`` of the finished run stored in ``folder``."""
    folder = Path(folder)
    run = _read(folder / "run.json")
    finished = datetime.fromtimestamp((folder / "run.json").stat().st_mtime, timezone.utc)
    return {
        "id": recording_id,
        "title": run["uri"],
        "filename": Audio.filename,
        "created_at": finished.isoformat(),
        "status": "done",
        # run.json does not keep the options of the run: these are the defaults
        "options": {"language": None, "num_speakers": None, "noise_reduction": False},
        "stages": stages(run["seconds"], run["skipped"]),
        "error": None,
        "summary": {
            "duration_s": run["audio_seconds"],
            "speakers": run["speakers"],
            "language": _read(folder / Words.filename)["language"],
        },
    }


def find_overlaps(turns: list[Turn]) -> list[dict[str, Any]]:
    """Maximal stretches in which the same two or more speakers talk at once."""
    bounds = sorted({b for t in turns for b in (t.start, t.end)})
    out: list[dict[str, Any]] = []
    for start, end in zip(bounds, bounds[1:]):
        talking = sorted({t.speaker for t in turns if t.start <= start and t.end >= end})
        if len(talking) < 2:
            continue
        if out and out[-1]["end"] == start and out[-1]["speakers"] == talking:
            out[-1]["end"] = end
        else:
            out.append({"speakers": talking, "start": start, "end": end})
    return out


def waveform(samples: np.ndarray, points: int = WAVEFORM_POINTS) -> list[float]:
    """Peak of ``points`` equal slices, relative to the loudest one (all 0 for digital silence)."""
    slices = np.array_split(np.abs(samples), min(points, len(samples)))
    peaks = np.array([s.max() for s in slices])
    return np.round(peaks / (peaks.max() or 1.0), 3).tolist()


def stages(seconds: dict[str, float], skipped: dict[str, str]) -> list[dict[str, Any]]:
    """Time and status of every API stage of a finished run."""
    out = []
    for stage, names in STAGES.items():
        ran = [n for n in names if n in seconds and n not in skipped]
        total = round(sum(seconds[n] for n in ran), 3) if ran else None
        out.append({"id": stage, "status": "done" if ran else "skipped", "seconds": total})
    return out


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(contract, folder: Path):
    return contract.load(folder) if (folder / contract.filename).exists() else None
