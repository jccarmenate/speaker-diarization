"""From audio and speaker turns to the Words contract: the whole ASR branch.

1. speech regions = union of the turns, merged and cut to at most 30 s (:mod:`src.asr.regions`);
2. Whisper writes the text of each region (:mod:`src.asr.whisper`); the language is fixed or
   detected once;
3. the CTC model of that language gives the emissions of each region (:mod:`src.asr.wav2vec`) and
   the forced alignment places every word on its frames (:mod:`src.asr.alignment`);
4. words the alignment could not place get times from their neighbours
   (:mod:`src.asr.interpolation`), with ``interpolated=True`` and no confidence.

Frame k of a region starting at ``t0`` covers ``[t0 + k * d, t0 + (k + 1) * d)`` seconds, d being
the frame duration (20 ms). Times are rounded to the millisecond, confidences to 3 decimals.
"""

from __future__ import annotations

from src.core.contracts import Audio, Turns, Word, Words

from .alignment import align_words
from .interpolation import METHODS, interpolate_unaligned
from .regions import regions_from_config
from .wav2vec import CtcModel, Emissions, ctc_model_name
from .whisper import RegionText, region_samples, whisper_regions

UNKNOWN_LANGUAGE = "und"  # ISO 639 "undetermined": nothing was transcribed and none was given


def transcribe_audio(audio: Audio, turns: Turns, config: dict) -> Words:
    """Words said in ``audio`` where ``turns`` say someone speaks (``asr`` section of the YAML)."""
    method = config["interpolation_fallback"]
    if method not in METHODS:
        raise ValueError(f"unknown interpolation_fallback {method!r}, expected one of {METHODS}")
    if config["language"] is not None:
        ctc_model_name(config, config["language"])  # fail before Whisper runs, not after

    regions = regions_from_config(turns, config)
    language, texts = whisper_regions(audio, regions, config)
    language = language or config["language"] or UNKNOWN_LANGUAGE
    words: list[Word] = []
    if any(region.words() for region in texts):
        ctc = CtcModel(ctc_model_name(config, language), audio.sample_rate)
        for region in texts:
            if region.words():
                emissions = ctc.emissions(region_samples(audio, (region.start, region.end)))
                words += words_of_region(region, emissions, method)
    return Words(uri=audio.uri, language=language, words=words)


def words_of_region(
    region: RegionText, emissions: Emissions | None, method: str = "linear_neighbors"
) -> list[Word]:
    """Contract words of one region: CTC times where possible, interpolated elsewhere."""
    texts = region.words()
    if emissions is None:  # region too short for the CTC model: nothing can be aligned
        spans, scores = [None] * len(texts), [None] * len(texts)
    else:
        alignments = align_words(
            emissions.log_probs, texts, emissions.vocabulary, emissions.blank, emissions.delimiter
        )
        spans = [
            (_seconds(a.start, region, emissions), _seconds(a.end, region, emissions))
            if a.aligned
            else None
            for a in alignments
        ]
        scores = [a.score for a in alignments]
    times = interpolate_unaligned(spans, texts, (region.start, region.end), method)
    return [
        Word(
            word=text,
            start=round(start, 3),
            end=round(end, 3),
            conf=None if span is None else round(score, 3),
            interpolated=span is None,
        )
        for text, (start, end), span, score in zip(texts, times, spans, scores)
    ]


def _seconds(frame: int, region: RegionText, emissions: Emissions) -> float:
    """Absolute time of a frame boundary, kept inside the region."""
    return min(region.start + frame * emissions.frame_duration, region.end)
