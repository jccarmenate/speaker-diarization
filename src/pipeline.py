"""End-to-end P0 pipeline (#20): one audio/video file -> every contract artifact.

    python -m src.pipeline meeting.wav                        # -> outputs/<uri>/
    python -m src.pipeline meeting.mp4 --out results/m1 --language en
    python -m src.pipeline meeting.wav --reference ref.rttm   # needed by the oracles (configs: oracle.*)
    python -m src.pipeline meeting.wav --enroll ana=ana.wav --enroll luis=luis.wav

Stages, in order (each one is the public entry point of its block; nothing is reimplemented here):

1. ``preprocess``       P3  file -> mono 16 kHz ``Audio``
2. ``segment``          P1  powerset segmentation -> ``Segmentation`` (R3 / R2 if ``oracle.*``)
3. ``embed``            P2  clean-speech WeSpeaker embeddings
4. ``cluster``          P2  global clusters ``pi_w``, ``mu_c`` (R4 if ``oracle.identity``)
5. ``reconstruct``      P1  ``Turns``, ``ExclusiveTurns`` and ``ClusterScores``
6. ``transcribe``       P3  Whisper + CTC alignment on the voice regions -> ``Words``
7. ``assign_speakers``  P4  a speaker for every word
8. ``attributes``       P5  per-speaker attributes; ``identity`` only with ``--enroll``
9. transcript + style   P4  ``transcript.txt``, ``style.json``

A stage whose block is still a ``NotImplementedError`` stub (today: P5) is skipped and listed in
``run.json``; every other error stops the run. ``run.json`` also has the time of every stage and
the real-time factor (RTF = processing time / audio duration).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.core.config import DEFAULT_CONFIG, ROOT, load_config, section
from src.core.contracts import (
    Attributes,
    Audio,
    ClusterScores,
    ExclusiveTurns,
    IdentityMap,
    Segmentation,
    SpeakerEmbeddings,
    Turns,
    Words,
)

DEFAULT_OUTPUT = ROOT / "outputs"


@dataclass
class PipelineResult:
    """Everything the pipeline produced for one recording."""

    audio: Audio
    segmentation: Segmentation
    embeddings: SpeakerEmbeddings
    turns: Turns
    exclusive_turns: ExclusiveTurns
    cluster_scores: ClusterScores
    words: Words
    attributes: Attributes | None = None
    identity: IdentityMap | None = None
    transcript: str = ""
    style: dict[str, Any] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)  # processing time per stage
    skipped: dict[str, str] = field(default_factory=dict)  # stage -> why it did not run

    @property
    def rtf(self) -> float:
        """Real-time factor of the whole run: processing seconds per second of audio."""
        return sum(self.seconds.values()) / self.audio.duration

    def save(self, folder: str | Path) -> Path:
        """Write every artifact into ``folder`` with its contract file name, plus ``run.json``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        written = []
        for artifact in (
            self.audio,
            self.segmentation,
            self.embeddings,
            self.turns,
            self.exclusive_turns,
            self.cluster_scores,
            self.words,
            self.attributes,
            self.identity,
        ):
            if artifact is not None:
                written.append(artifact.save(folder).name)
        (folder / "transcript.txt").write_text(self.transcript, encoding="utf-8")
        (folder / "style.json").write_text(
            json.dumps(self.style, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        run = {
            "uri": self.audio.uri,
            "audio_seconds": round(self.audio.duration, 3),
            "seconds": {name: round(s, 3) for name, s in self.seconds.items()},
            "rtf": round(self.rtf, 4),
            "speakers": len(self.turns.speakers),
            "words": len(self.words.words),
            "artifacts": written,  # what this run wrote: the folder may hold older files
            "skipped": self.skipped,
        }
        (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        return folder


class _Clock:
    """Times each stage into ``seconds`` and records the stages that are still stubs."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.skipped: dict[str, str] = {}

    def run(self, name: str, fn, *args, optional: bool = False, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as error:
            if not optional:
                raise
            self.skipped[name] = f"not implemented yet ({error})"
            return None
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


def run_pipeline(
    path: str | Path,
    config: dict | None = None,
    reference: Turns | None = None,
    enrollment: dict[str, Audio] | None = None,
) -> PipelineResult:
    """Run every stage on the file ``path`` with ``config`` (default: configs/pipeline.yaml).

    - ``reference``: reference turns, only needed when an ``oracle.*`` switch is on (#21);
    - ``enrollment``: ``{subject_id: Audio}`` for identity matching; without it there is no
      ``IdentityMap`` and the transcript uses the diarization labels.
    """
    from src.asr import preprocess, transcribe
    from src.attributes import estimate_attributes, match_identities
    from src.diarization import clustering, oracle, reconstruction, segmentation
    from src.fusion import assign_speakers, script_transcript, speech_style

    config = load_config() if config is None else config
    switches = section(config, "oracle")
    active = [name for name in ("voice", "segmentation", "identity") if switches.get(name)]
    if active and reference is None:  # fail before the models run, not after
        raise ValueError(f"oracle switches {active} are on: pass the reference turns (--reference)")
    clock = _Clock()

    # P3: any audio/video file -> mono 16 kHz
    audio = clock.run("preprocess", preprocess, path, section(config, "preprocessing"))

    # P1: local segmentation; R3 replaces it with the reference, R2 silences the non-speech frames
    seg = clock.run("segment", segmentation.segment, audio, section(config, "segmentation"))
    if switches.get("segmentation"):
        seg = clock.run("oracle R3", oracle.oracle_segmentation, seg, reference, switches)
    if switches.get("voice"):
        seg = clock.run("oracle R2", oracle.oracle_speech, seg, reference)

    # P2: embeddings + clustering; R4 replaces the clustering with the reference identities
    emb = clock.run("embed", clustering.embed, audio, seg, section(config, "embeddings"))
    emb = clock.run("cluster", clustering.cluster, emb, seg, section(config, "clustering"))
    if switches.get("identity"):
        emb = clock.run("oracle R4", oracle.oracle_identity, seg, emb, reference)

    # P1: turns, exclusive turns and cluster scores of the whole recording
    rec_config = section(config, "reconstruction")
    turns = clock.run("reconstruct", reconstruction.reconstruct, seg, emb, rec_config)
    exclusive = clock.run(
        "reconstruct (exclusive)", reconstruction.reconstruct, seg, emb, rec_config, exclusive=True
    )
    scores = clock.run("score_clusters", reconstruction.score_clusters, seg, emb, rec_config)
    turns.uri = exclusive.uri = audio.uri  # the reconstruction does not know the recording name

    # P3 -> P4: words on the voice regions, then a speaker for every word
    words = clock.run("transcribe", transcribe, audio, turns, section(config, "asr"))
    fusion_config = section(config, "fusion")
    words = clock.run("assign_speakers", assign_speakers, words, turns, exclusive, fusion_config)

    # P5: attributes, and identities only when there is someone to match against
    attributes = clock.run(
        "attributes",
        estimate_attributes,
        audio,
        turns,
        emb,
        section(config, "attributes"),
        optional=True,
    )
    identity = None
    if enrollment:
        identity = clock.run(
            "identity",
            match_identities,
            audio,
            turns,
            emb,
            enrollment,
            section(config, "identity"),
            optional=True,
        )

    # P4: readable outputs
    transcript = clock.run("transcript", script_transcript, words, identity)
    style = clock.run("style", speech_style, words, turns, fusion_config)

    return PipelineResult(
        audio=audio,
        segmentation=seg,
        embeddings=emb,
        turns=turns,
        exclusive_turns=exclusive,
        cluster_scores=scores,
        words=words,
        attributes=attributes,
        identity=identity,
        transcript=transcript,
        style={speaker: _plain(value) for speaker, value in style.items()},
        seconds=clock.seconds,
        skipped=clock.skipped,
    )


def _plain(value: Any) -> Any:
    """Style features as JSON-friendly data (dataclasses -> dicts)."""
    try:
        return asdict(value)
    except TypeError:
        return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, help="audio or video file")
    parser.add_argument("--out", type=Path, help="output folder (default: outputs/<uri>)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--language", help="override asr.language (e.g. en for AMI)")
    parser.add_argument("--reference", type=Path, help="reference RTTM, for the oracle.* switches")
    parser.add_argument(
        "--enroll",
        action="append",
        default=[],
        metavar="ID=FILE",
        help="enrollment audio of one subject, for identity matching (repeatable)",
    )
    args = parser.parse_args(argv)

    from src.asr import preprocess

    config = load_config(args.config)
    if args.language:
        config["asr"] = section(config, "asr") | {"language": args.language}
    reference = Turns.load(args.reference) if args.reference else None
    enrollment = {}
    for item in args.enroll:
        subject, _, file = item.partition("=")
        if not file:
            parser.error(f"--enroll expects ID=FILE, got {item!r}")
        enrollment[subject] = preprocess(file, section(config, "preprocessing"))

    result = run_pipeline(args.input, config, reference, enrollment or None)
    folder = result.save(args.out or DEFAULT_OUTPUT / result.audio.uri)

    print(f"{result.audio.uri}: {result.audio.duration:.1f} s of audio, RTF {result.rtf:.3f}")
    print(f"  {len(result.turns.speakers)} speakers, {len(result.words.words)} words")
    for stage, reason in result.skipped.items():
        print(f"  skipped {stage}: {reason}")
    print(f"  artifacts in {folder}")


if __name__ == "__main__":
    main()
