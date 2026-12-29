import json

import pytest
import yaml

from src.core.config import ROOT
from src.fusion import assign_speakers, speech_style


@pytest.fixture(scope="session")
def spec() -> dict:
    return yaml.safe_load((ROOT / "docs" / "api" / "openapi.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def check(spec):
    """``check(value, schema)`` validates against ``#/components/schemas/<schema>``."""
    jsonschema = pytest.importorskip("jsonschema")

    def validate(value, schema: str) -> None:
        root = {"$ref": f"#/components/schemas/{schema}", "components": spec["components"]}
        jsonschema.Draft202012Validator(root).validate(value)

    return validate


@pytest.fixture
def run_folder(tmp_path, sample, cfg):
    """A run folder as src/pipeline.py writes it, built from the mocks (no models)."""
    folder = tmp_path / "meeting"
    folder.mkdir()
    words = assign_speakers(sample.words, sample.turns, sample.exclusive_turns, cfg("fusion"))
    style = speech_style(words, sample.turns, cfg("fusion"))
    for artifact in (sample.audio, sample.turns, words):
        artifact.save(folder)
    (folder / "style.json").write_text(json.dumps({k: vars(v) for k, v in style.items()}))
    seconds = {"preprocess": 0.1, "segment": 7.0, "embed": 12.0, "transcribe": 44.0}
    seconds |= {"assign_speakers": 0.1, "attributes": 0.0}
    run = {
        "uri": "ami_sample",
        "audio_seconds": 60.0,
        "seconds": seconds,
        "rtf": 1.05,
        "speakers": len(style),
        "words": len(words.words),
        "skipped": {"attributes": "stub"},
    }
    (folder / "run.json").write_text(json.dumps(run))
    return folder
