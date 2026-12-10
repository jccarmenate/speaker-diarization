"""Words contract — producer P3 (ASR + alignment) → consumer P4 (fusion, A1).

``words.json``::

    {"uri": "...", "language": "es",
     "words": [{"word": "Okay.", "start": 1.20, "end": 1.45, "conf": 0.93,
                "interpolated": false, "speaker": null}, ...]}

- punctuation stays attached to the word (``"Okay."``): A1 needs sentence ends;
- ``conf`` ∈ [0, 1] or null (reference words have no confidence);
- ``interpolated`` is true when ``start``/``end`` do not come from the CTC forced alignment but were
  estimated from the neighbouring words (e.g. numerals); its ``conf`` may then be null. Reference
  words are always false. Files without the field load with the default (false);
- ``speaker`` is null in ASR output and filled by the fusion (P4) or in the oracle reference;
- words are sorted by start time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from .base import Contract, check, read_json, write_json
from .mocks import MockContext, mock_builder


@dataclass
class Word:
    word: str
    start: float
    end: float
    conf: float | None = None
    interpolated: bool = False
    speaker: str | None = None


@dataclass
class Words(Contract):
    uri: str
    language: str
    words: list[Word] = field(default_factory=list)

    filename: ClassVar[str] = "words.json"

    def text(self) -> str:
        return " ".join(w.word for w in self.words)

    def validate(self) -> None:
        c = "Words"
        check(bool(self.uri), c, "`uri` is empty")
        check(bool(self.language), c, "`language` is empty")
        for i, w in enumerate(self.words):
            check(isinstance(w.interpolated, bool), c, f"word {i}: `interpolated` must be a bool")
            check(bool(w.word.strip()), c, f"word {i} is empty")
            check(0 <= w.start <= w.end, c, f"word {i} {w.word!r}: invalid times {w.start}-{w.end}")
            check(w.conf is None or 0 <= w.conf <= 1, c, f"word {i}: conf must be in [0, 1]")
        starts = [w.start for w in self.words]
        check(starts == sorted(starts), c, "words must be sorted by start time")

    def _write(self, path: Path) -> None:
        write_json(
            path,
            {"uri": self.uri, "language": self.language, "words": [asdict(w) for w in self.words]},
        )

    @classmethod
    def _read(cls, path: Path) -> Words:
        d = read_json(path)
        return cls(uri=d["uri"], language=d["language"], words=[Word(**w) for w in d["words"]])


@mock_builder(Words)
def make_mock(ctx: MockContext) -> Words:
    """ASR mock = oracle reference words (reduction R5) without speakers, as P3 would output them."""
    words = [
        Word(w["word"], w["start"], w["end"], conf=None, speaker=None) for w in ctx.reference_words
    ]
    return Words(uri=ctx.uri, language="en", words=words)
