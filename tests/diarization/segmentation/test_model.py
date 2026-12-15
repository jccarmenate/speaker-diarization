"""Fast tests of model.py that need neither pyannote nor the model: token and cache settings."""

from pathlib import Path

import pytest

from src.core.config import ROOT
from src.diarization.segmentation.model import env_value, model_cache_dir


@pytest.fixture
def clean_environment(monkeypatch):
    """Run the test without HF_TOKEN or PYANNOTE_CACHE in the environment, whatever the machine has."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("PYANNOTE_CACHE", raising=False)


def write_env(tmp_path, text: str):
    env_file = tmp_path / ".env"
    env_file.write_text(text)
    return env_file


# --- env_value: environment first, then the .env file


def test_environment_variable_comes_first(clean_environment, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_from_environment")
    env_file = write_env(tmp_path, "HF_TOKEN=hf_from_file\n")
    assert env_value("HF_TOKEN", env_file) == "hf_from_environment"


def test_reads_the_env_file(clean_environment, tmp_path):
    env_file = write_env(
        tmp_path,
        "# Copy to .env (never commit .env).\n"
        "# Hugging Face token with access accepted for pyannote/segmentation-3.0\n"
        "HF_TOKEN=hf_from_file\n"
        "PYANNOTE_CACHE=models\n",
    )
    assert env_value("HF_TOKEN", env_file) == "hf_from_file"
    assert env_value("PYANNOTE_CACHE", env_file) == "models"


@pytest.mark.parametrize(
    "line",
    ['HF_TOKEN="hf_abc"', "HF_TOKEN='hf_abc'", "HF_TOKEN = hf_abc ", "export HF_TOKEN=hf_abc"],
)
def test_env_file_quotes_spaces_and_export(clean_environment, tmp_path, line):
    assert env_value("HF_TOKEN", write_env(tmp_path, line + "\n")) == "hf_abc"


def test_empty_value_in_env_file_is_none(clean_environment, tmp_path):
    # the line copied from .env.example, not filled in yet
    assert env_value("HF_TOKEN", write_env(tmp_path, "HF_TOKEN=\n")) is None


def test_no_env_file_is_none(clean_environment, tmp_path):
    # HF_TOKEN None -> huggingface_hub uses the `huggingface-cli login` token, if any
    assert env_value("HF_TOKEN", tmp_path / "missing.env") is None


# --- model_cache_dir: where models are looked for and downloaded


def test_cache_not_defined_keeps_pyannote_default(clean_environment, tmp_path):
    assert model_cache_dir(write_env(tmp_path, "HF_TOKEN=hf_abc\n")) is None


def test_relative_cache_is_inside_the_project(clean_environment, tmp_path):
    assert model_cache_dir(write_env(tmp_path, "PYANNOTE_CACHE=models\n")) == ROOT / "models"


def test_home_cache_is_expanded(clean_environment, monkeypatch, tmp_path):
    monkeypatch.setenv("PYANNOTE_CACHE", "~/pyannote_models")
    assert model_cache_dir(tmp_path / "missing.env") == Path.home() / "pyannote_models"
