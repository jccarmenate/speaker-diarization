"""P5 tests (need models -> slow): outputs must satisfy their contracts."""

import pytest

from src.attributes import estimate_attributes
from src.core.contracts import Attributes
from src.core.testing import try_stage


@pytest.mark.slow
def test_estimate_attributes_returns_valid_contract(sample, cfg):
    attrs = try_stage(
        estimate_attributes, sample.audio, sample.turns, sample.embeddings, cfg("attributes")
    )
    if attrs is None:
        pytest.skip("estimate_attributes not implemented yet (#13)")
    assert isinstance(attrs, Attributes)
    attrs.validate()
    assert set(attrs.speakers) <= set(sample.turns.speakers)
