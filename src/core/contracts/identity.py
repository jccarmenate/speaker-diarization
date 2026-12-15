"""Speaker identity map contract — producer P5 → consumers P4 (transcript), P6 (evaluation).

Maps anonymous diarization labels to real enrolled subjects when their enrollment audio is
available (issue #14), ``identity_map.json``::

    {"uri": "...", "threshold": 0.5,
     "mapping": {"SPEAKER_00": {"subject": "FEE013", "score": 0.81},
                 "SPEAKER_01": {"subject": null, "score": 0.32}}}

``subject`` is null when no enrolled voiceprint scores above ``threshold`` (unknown speaker).
The assignment is injective: one subject is never given to two labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from .base import Contract, check, read_json, write_json
from .mocks import MockContext, mock_builder


@dataclass
class Identity:
    subject: str | None
    score: float


@dataclass
class IdentityMap(Contract):
    uri: str
    threshold: float
    mapping: dict[str, Identity] = field(default_factory=dict)

    filename: ClassVar[str] = "identity_map.json"

    def subject_of(self, label: str) -> str | None:
        identity = self.mapping.get(label)
        return identity.subject if identity else None

    def validate(self) -> None:
        c = "IdentityMap"
        check(bool(self.uri), c, "`uri` is empty")
        subjects = [i.subject for i in self.mapping.values() if i.subject is not None]
        check(len(subjects) == len(set(subjects)), c, f"a subject is assigned twice: {subjects}")
        for label, i in self.mapping.items():
            if i.subject is not None:
                check(i.score >= self.threshold, c, f"{label}: score below threshold but assigned")

    def _write(self, path: Path) -> None:
        mapping = {k: asdict(v) for k, v in self.mapping.items()}
        write_json(path, {"uri": self.uri, "threshold": self.threshold, "mapping": mapping})

    @classmethod
    def _read(cls, path: Path) -> IdentityMap:
        d = read_json(path)
        mapping = {k: Identity(**v) for k, v in d["mapping"].items()}
        return cls(uri=d["uri"], threshold=d["threshold"], mapping=mapping)


@mock_builder(IdentityMap)
def make_mock(ctx: MockContext) -> IdentityMap:
    """Oracle-based mock: each pyannote label mapped to the reference speaker it overlaps most."""
    mapping = {}
    for label in sorted({t[2] for t in ctx.turns}):
        subject = ctx.label_to_reference.get(label)
        mapping[label] = Identity(subject=subject, score=0.9 if subject else 0.2)
    return IdentityMap(uri=ctx.uri, threshold=0.5, mapping=mapping)
