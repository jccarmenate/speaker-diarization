"""Pipeline configuration (configs/pipeline.yaml), mock/real inputs and local settings (.env)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.yaml"
ENV_FILE = ROOT / ".env"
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


def env_value(key: str, env_file: Path = ENV_FILE) -> str | None:
    """Value of the local setting ``key`` (e.g. ``HF_TOKEN``), wherever each person keeps it.

    1. the environment variable ``key`` (e.g. set by GitHub in integration.yml, or in the terminal);
    2. the ``key=...`` line of the project's ``.env`` file, read with python-dotenv;
    3. ``None`` if it is in neither, or empty.
    """
    value = os.environ.get(key) or dotenv_values(env_file).get(key)
    return value or None


def model_cache_dir(env_file: Path = ENV_FILE) -> Path | None:
    """Folder where pyannote models are looked for and, if missing, downloaded: ``PYANNOTE_CACHE``.

    A relative path is taken from the project root (``models`` -> ``<project>/models``).
    ``None`` if it is not defined: then pyannote uses its default, ``~/.cache/torch/pyannote``.
    """
    path = env_value("PYANNOTE_CACHE", env_file)
    if path is None:
        return None
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path
