"""Attributes contract — producer P5 → consumer P6 (evaluation).

Per-speaker vocal attributes reported as calibrated probabilities (Key idea 4), ``attributes.json``::

    {"uri": "...", "calibrated": true,
     "speakers": {
       "SPEAKER_00": {
         "distributions": {"sex": {"female": 0.92, "male": 0.08},
                           "age_group": {"teens": 0.1, "twenties": 0.7, ...},
                           "accent": {...}},
         "estimates": {"age_years": 24.3}}}}

Every distribution sums to 1. Values are inferences about the voice, not declared identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from .base import Contract, check, read_json, write_json
from .mocks import MockContext, mock_builder

#: Age groups as in Common Voice metadata.
AGE_GROUPS = ("teens", "twenties", "thirties", "fourties", "fifties", "sixties", "seventies")


@dataclass
class SpeakerAttributes:
    distributions: dict[str, dict[str, float]] = field(default_factory=dict)
    estimates: dict[str, float] = field(default_factory=dict)


@dataclass
class Attributes(Contract):
    uri: str
    speakers: dict[str, SpeakerAttributes] = field(default_factory=dict)
    calibrated: bool = False

    filename: ClassVar[str] = "attributes.json"

    def validate(self) -> None:
        c = "Attributes"
        check(bool(self.uri), c, "`uri` is empty")
        for spk, attrs in self.speakers.items():
            for name, dist in attrs.distributions.items():
                check(bool(dist), c, f"{spk}.{name}: empty distribution")
                check(all(0 <= p <= 1 for p in dist.values()), c, f"{spk}.{name}: p not in [0, 1]")
                total = sum(dist.values())
                check(abs(total - 1) < 1e-3, c, f"{spk}.{name}: probabilities sum to {total:.4f}")

    def _write(self, path: Path) -> None:
        speakers = {k: asdict(v) for k, v in self.speakers.items()}
        write_json(path, {"uri": self.uri, "calibrated": self.calibrated, "speakers": speakers})

    @classmethod
    def _read(cls, path: Path) -> Attributes:
        d = read_json(path)
        speakers = {k: SpeakerAttributes(**v) for k, v in d["speakers"].items()}
        return cls(uri=d["uri"], speakers=speakers, calibrated=d.get("calibrated", False))


def _peaked(
    labels: tuple[str, ...] | list[str], true: str, p_true: float = 0.85
) -> dict[str, float]:
    rest = (1 - p_true) / (len(labels) - 1)
    return {lab: round(p_true if lab == true else rest, 6) for lab in labels}


def age_group(age: float) -> str:
    return AGE_GROUPS[min(max(int(age // 10) - 1, 0), len(AGE_GROUPS) - 1)]


@mock_builder(Attributes)
def make_mock(ctx: MockContext) -> Attributes:
    """Oracle-based mock: corpus metadata of the matched reference speaker, made probabilistic."""
    meta = {s.label: s for s in ctx.reference_speakers}
    accents = sorted({s.native_language or "unknown" for s in ctx.reference_speakers} | {"other"})
    speakers = {}
    for label in sorted({t[2] for t in ctx.turns}):
        ref = meta.get(ctx.label_to_reference.get(label, ""))
        if ref is None:
            continue
        dists = {"sex": _peaked(("female", "male"), ref.sex or "female", 0.9)}
        estimates = {}
        if ref.age is not None:
            dists["age_group"] = _peaked(AGE_GROUPS, age_group(ref.age), 0.6)
            estimates["age_years"] = float(ref.age)
        dists["accent"] = _peaked(accents, ref.native_language or "unknown", 0.7)
        speakers[label] = SpeakerAttributes(distributions=dists, estimates=estimates)
    return Attributes(uri=ctx.uri, speakers=speakers, calibrated=True)
