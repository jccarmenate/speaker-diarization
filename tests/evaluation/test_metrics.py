"""Metrics suite (#16): known values, and agreement with the reference tools on the mocks.

The cross-checks against pyannote.metrics / jiwer / MeetEval / scikit-learn skip when the
``evaluation`` extra is not installed (the CI test job only installs ``dev``).
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from src.core.contracts import Turn, Turns, Word, Words
from src.core.testing import SAMPLE_DIR
from src.core.testing import diarization_error as framed_der
from src.evaluation import metrics as M


def turns(*items: tuple[float, float, str]) -> Turns:
    return Turns("rec", [Turn(*t) for t in items])


def words(*items: tuple[str, str | None]) -> Words:
    return Words("rec", "en", [Word(w, 0.0, 0.1, speaker=s) for w, s in items])


def perturb(reference: Words, change_words: bool = True) -> Words:
    """Reference relabelled; every 7th word given to SPK0, every 10th changed (if asked)."""
    names = {s: f"SPK{i}" for i, s in enumerate(sorted({w.speaker for w in reference.words}))}
    out = [
        replace(
            w,
            word="xyz" if change_words and i % 10 == 0 else w.word,
            speaker=names[w.speaker] if i % 7 else "SPK0",
        )
        for i, w in enumerate(reference.words)
    ]
    return Words(reference.uri, reference.language, out)


# ----------------------------------------------------------------------------- diarization


def test_der_components_on_toy_case():
    ref = turns((0, 10, "a"), (10, 20, "b"), (15, 20, "c"))  # 5 s of overlap
    hyp = turns((0, 10, "x"), (10, 18, "y"), (20, 22, "z"))
    r = M.diarization_error(ref, hyp)
    assert r["total"] == pytest.approx(25)
    assert r["miss"] == pytest.approx(3 + 2 * 2)  # c in 15-18, b and c in 18-20
    assert r["false_alarm"] == pytest.approx(2)
    assert r["confusion"] == pytest.approx(0)
    assert r["der"] == pytest.approx(9 / 25)
    # JER per reference speaker: a=0, b=1-8/10, c=1 (never covered).
    assert r["jer"] == pytest.approx((0 + 0.2 + 1) / 3)


def test_der_is_zero_for_relabelled_reference(sample):
    ref = sample.reference_turns
    hyp = Turns(ref.uri, [t._replace(speaker=f"S{t.speaker}") for t in ref.turns])
    r = M.diarization_error(ref, hyp)
    assert r["der"] == pytest.approx(0) and r["jer"] == pytest.approx(0)


def test_der_matches_manifest_and_framed_version(sample):
    manifest = json.loads((SAMPLE_DIR / "manifest.json").read_text())
    r = M.diarization_error(sample.reference_turns, sample.turns)
    assert r["der"] == pytest.approx(manifest["pyannote_der_vs_reference"], abs=5e-4)
    assert r["der"] == pytest.approx(
        framed_der(sample.reference_turns, sample.turns)["der"], abs=1e-2
    )


def test_aggregate_weights_by_time():
    a = M.diarization_error(turns((0, 10, "a")), turns((0, 10, "x")))
    b = M.diarization_error(turns((0, 30, "a")), turns())
    agg = M.aggregate([a, b])
    assert agg["der"] == pytest.approx(30 / 40)
    assert agg["miss_rate"] == pytest.approx(30 / 40)
    assert agg["jer"] == pytest.approx(0.5)


def test_der_against_pyannote_metrics(sample):
    pm = pytest.importorskip("pyannote.metrics.diarization")
    from pyannote.core import Annotation, Segment

    def annotation(t: Turns) -> Annotation:
        ann = Annotation(uri=t.uri)
        for i, turn in enumerate(t.turns):
            ann[Segment(turn.start, turn.end), i] = turn.speaker
        return ann

    ref, hyp = sample.reference_turns, sample.turns
    ours = M.diarization_error(ref, hyp)
    der = pm.DiarizationErrorRate(collar=0.0, skip_overlap=False)
    detail = der(annotation(ref), annotation(hyp), detailed=True)
    assert ours["der"] == pytest.approx(detail["diarization error rate"], abs=1e-6)
    assert ours["miss"] == pytest.approx(detail["missed detection"], abs=1e-6)
    assert ours["false_alarm"] == pytest.approx(detail["false alarm"], abs=1e-6)
    assert ours["confusion"] == pytest.approx(detail["confusion"], abs=1e-6)
    jer = pm.JaccardErrorRate(collar=0.0, skip_overlap=False)
    assert ours["jer"] == pytest.approx(jer(annotation(ref), annotation(hyp)), abs=1e-6)


def test_speaker_count_error():
    assert M.speaker_count_error([4, 4, 2], [4, 3, 4]) == {
        "accuracy": pytest.approx(1 / 3),
        "mae": pytest.approx(1),
    }


# ----------------------------------------------------------------------------- words


def test_wer_basics():
    assert M.normalize("Well, it's OK.") == ["well", "it's", "ok"]
    assert M.wer("a b c d", "a x c") == pytest.approx(2 / 4)
    assert M.wer("a b", "") == 1 and M.wer("", "") == 0


def test_word_metrics_on_the_reference(sample):
    ref = sample.reference_words
    assert M.wer(ref, ref) == M.cpwer(ref, ref) == M.wder(ref, ref) == 0
    # Relabelled speakers are free; only the words given to SPK0 count.
    assert 0 < M.wder(ref, perturb(ref, change_words=False)) < 1 / 7


def test_wder_toy_case():
    ref = words(("a", "A"), ("b", "A"), ("c", "B"), ("d", "B"))
    hyp = words(("a", "x"), ("b", "y"), ("q", "y"), ("d", None))  # c→q is a substitution
    # 4 aligned pairs; best mapping A→x, B→y gets a and q right; b and d (unattributed) are wrong.
    assert M.wder(ref, hyp) == pytest.approx(2 / 4)


def test_cpwer_toy_case():
    ref = words(("a", "A"), ("b", "A"), ("c", "B"))
    assert M.cpwer(ref, words(("c", "x"), ("a", "y"), ("b", "y"))) == 0
    # One merged stream: c is inserted in A's stream and deleted from B's.
    assert M.cpwer(ref, words(("a", "x"), ("b", "x"), ("c", "x"))) == pytest.approx(2 / 3)


def test_wer_against_jiwer(sample):
    jiwer = pytest.importorskip("jiwer")
    ref, hyp = sample.reference_words, perturb(sample.reference_words)
    expected = jiwer.wer(" ".join(M.normalize(ref.text())), " ".join(M.normalize(hyp.text())))
    assert M.wer(ref, hyp) == pytest.approx(expected)


def test_cpwer_and_tcpwer_against_meeteval(sample):
    meeteval = pytest.importorskip("meeteval")
    from meeteval.io import SegLST

    ref, hyp = sample.reference_words, perturb(sample.reference_words)

    def seglst(w: Words) -> SegLST:
        return SegLST(
            [
                {
                    "session_id": w.uri,
                    "speaker": str(x.speaker),
                    "start_time": x.start,
                    "end_time": x.end,
                    "words": t,
                }
                for x in w.words
                for t in M.normalize(x.word)
            ]
        )

    expected = meeteval.wer.cpwer(reference=seglst(ref), hypothesis=seglst(hyp))[ref.uri]
    assert M.cpwer(ref, hyp) == pytest.approx(expected.error_rate)
    assert M.tcpwer(ref, hyp) == pytest.approx(expected.error_rate)  # same timing as reference


# ----------------------------------------------------------------------------- attributes


def test_classification_metrics_known_values():
    t, p = ["f", "f", "f", "m"], ["f", "m", "m", "m"]
    assert M.uar(t, p) == pytest.approx((1 / 3 + 1) / 2)
    assert M.macro_f1(t, p) == pytest.approx((0.5 + 0.5) / 2)
    assert M.mae([20, 30], [25, 20]) == pytest.approx(7.5)


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    assert M.ece(y, np.eye(2)[y]) == 0
    assert M.ece(y, np.array([[0.9, 0.1]] * 4)) == pytest.approx(0.4)


def test_classification_metrics_against_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    t, p = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    p[:5] = 5  # a class that is only predicted
    expected_uar = skm.recall_score(t, p, labels=np.unique(t), average="macro")
    assert M.uar(t, p) == pytest.approx(expected_uar)
    assert M.macro_f1(t, p) == pytest.approx(skm.f1_score(t, p, average="macro"))
    assert M.mae(t, p) == pytest.approx(skm.mean_absolute_error(t, p))


def test_rtf():
    assert M.rtf(30, 60) == 0.5
