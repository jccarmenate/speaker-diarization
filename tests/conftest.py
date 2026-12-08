import copy

import pytest

from src.core.config import load_config, section
from src.core.testing import load_sample


@pytest.fixture(scope="session")
def _sample():
    return load_sample()


@pytest.fixture
def sample(_sample):
    """Committed sample: pyannote 3.1 mocks + oracle reference (data/mocks/ami_sample).

    A fresh copy per test, so a block that edits its inputs in place cannot affect other tests.
    """
    return copy.deepcopy(_sample)


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture
def cfg(config):
    """``cfg("clustering")`` -> that block's section of configs/pipeline.yaml."""
    return lambda name: section(config, name)
