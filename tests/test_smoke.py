"""Repository-level smoke tests: package imports and the pipeline config parses."""

import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

MODULES = [
    "src.core.contracts",
    "src.diarization.segmentation",
    "src.diarization.clustering",
    "src.diarization.reconstruction",
    "src.asr",
    "src.fusion",
    "src.attributes",
    "src.evaluation",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def test_pipeline_config_is_valid_yaml():
    config = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8-sig"))
    assert isinstance(config, dict) and config
