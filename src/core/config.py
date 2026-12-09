"""Pipeline configuration (configs/pipeline.yaml) and mock/real input resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.yaml"
SOURCES = ("mock", "real")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and sanity-check the pipeline YAML."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    for name, source in config.get("sources", {}).items():
        if source not in SOURCES:
            raise ValueError(f"sources.{name} must be one of {SOURCES}, got {source!r}")
    return config


def section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """The configuration section of one block (empty dict if absent)."""
    return dict(config.get(name) or {})


def sample_dir(config: dict[str, Any]) -> Path:
    """Folder with the mock artifacts (one file per contract)."""
    return ROOT / config.get("sample_dir", "data/mocks/ami_sample")


def input_path(config: dict[str, Any], name: str, real_dir: str | Path, filename: str) -> Path:
    """Where to read input ``name`` from: the mock sample or the producer's real output folder."""
    source = config.get("sources", {}).get(name, "mock")
    base = sample_dir(config) if source == "mock" else Path(real_dir)
    return base / filename
