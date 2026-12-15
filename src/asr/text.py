"""Text normalisation and word error rate for transcripts (P3, issue #10; design doc §4, eq. 9).

WER = (S + D + I) / N is computed on *normalised* text, so that differences that are not
recognition errors do not count:

- Unicode NFKC and lower case (``Use`` = ``use``);
- AMI spells letters as ``T_V_``: underscores are removed (``tv``);
- hesitation fillers (``uh``, ``um``, ``mm-hmm``, ``eh``...) are removed from both texts: Whisper
  rarely writes them and corpora annotate them inconsistently;
- punctuation is removed, except apostrophes inside a word (``don't``); hyphens split words;
- accents are kept: in Spanish they can change the word (``sí`` / ``si``).

Numbers are left as written: if the reference spells them (``veinte``) and Whisper writes digits
(``20``) the WER counts an error. This is a known limitation of the comparison, not of the ASR.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Hesitations removed before computing the WER, per language (``None`` = no removal).
FILLERS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {"uh", "um", "er", "erm", "hmm", "mm", "mmm", "mhm", "mm-hmm", "uh-huh", "mm-mm"}
    ),
    "es": frozenset({"eh", "ehm", "em", "mm", "mmm", "hmm", "mhm"}),
}

_EDGE_APOSTROPHES = re.compile(r"(?<!\w)'|'(?!\w)")  # 'cause -> cause, but don't stays
_PUNCTUATION = re.compile(r"[^\w'-]")  # everything but letters, digits, ' and -
_HYPHENS = re.compile(r"-+")


def normalize_words(text: str, language: str | None = None) -> list[str]:
    """Normalised tokens of ``text`` (see the module docstring for the rules)."""
    fillers = FILLERS.get(language or "", frozenset())
    tokens = unicodedata.normalize("NFKC", text).lower().replace("_", "").split()
    words: list[str] = []
    for token in tokens:
        token = _PUNCTUATION.sub("", token.replace("’", "'"))  # "Mm-hmm." -> "mm-hmm"
        token = _EDGE_APOSTROPHES.sub("", token).strip("-")
        if token in fillers:  # hyphenated fillers are matched whole
            continue
        words += [w for w in _HYPHENS.split(token) if w and w not in fillers]
    return words


@dataclass(frozen=True)
class WordErrors:
    """Error counts of one comparison; add them up to get a corpus-level WER."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_words: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        """(S + D + I) / N. Can exceed 1; 0 if both texts are empty, 1 if only N is 0."""
        if self.reference_words == 0:
            return float(self.insertions > 0)
        return self.errors / self.reference_words

    def __add__(self, other: WordErrors) -> WordErrors:
        return WordErrors(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_words + other.reference_words,
        )


def word_errors(reference: list[str], hypothesis: list[str]) -> WordErrors:
    """Minimum edit alignment between two token lists, with S, D and I counted separately.

    Dynamic programming (Levenshtein) over words. Among paths with the same number of errors a
    substitution is preferred to a deletion plus an insertion, as usual in ASR scoring.
    """
    n, m = len(reference), len(hypothesis)
    # prev[j] / cur[j] = (errors, S, D, I) aligning reference[:i] with hypothesis[:j]
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            e, s, d, ins = prev[j - 1]
            same = reference[i - 1] == hypothesis[j - 1]
            diagonal = (e, s, d, ins) if same else (e + 1, s + 1, d, ins)
            e, s, d, ins = prev[j]
            deletion = (e + 1, s, d + 1, ins)
            e, s, d, ins = cur[j - 1]
            insertion = (e + 1, s, d, ins + 1)
            # min() keeps the first of equal costs: diagonal (match/substitution) wins ties
            cur[j] = min((diagonal, deletion, insertion), key=lambda c: c[0])
        prev = cur
    _, s, d, ins = prev[m]
    return WordErrors(substitutions=s, deletions=d, insertions=ins, reference_words=n)


def word_error_rate(reference: str, hypothesis: str, language: str | None = None) -> WordErrors:
    """Normalise both texts and count their word errors (``.wer`` gives the rate)."""
    return word_errors(normalize_words(reference, language), normalize_words(hypothesis, language))
