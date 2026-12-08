"""P3 golden tests (need Whisper / wav2vec 2.0 weights -> slow)."""

import pytest

from src.asr import transcribe
from src.core.contracts import Words
from src.core.testing import try_stage, word_error_rate


@pytest.mark.slow
def test_transcribe_sample(sample, cfg):
    config = cfg("asr") | {"language": "en"}  # the committed sample is English (AMI)
    words = try_stage(transcribe, sample.audio, sample.reference_turns, config)
    if words is None:
        pytest.skip("transcribe not implemented yet (#10)")
    assert isinstance(words, Words)
    words.validate()
    wer = word_error_rate(sample.reference_words.text(), words.text())
    assert wer <= 0.6, f"WER on the AMI sample = {wer:.2%}"
