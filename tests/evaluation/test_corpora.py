"""Corpora (#15): committed splits, loaders on synthetic trees, strata and MUSAN degradation."""

import json

import numpy as np
import pytest
import soundfile as sf

from src.core.contracts import Audio, Turns, Words
from src.core.testing import SAMPLE_DIR
from src.evaluation import corpora as C
from src.evaluation import degradation as D

# ----------------------------------------------------------------------------- splits


@pytest.mark.parametrize("corpus, sizes", [("ami", (18, 16)), ("callhome", (249, 250))])
def test_committed_splits_are_disjoint(corpus, sizes):
    dev, test = C.read_split(corpus, "dev"), C.read_split(corpus, "test")
    assert (len(dev), len(test)) == sizes
    assert len(set(dev)) == len(dev) and not set(dev) & set(test)


def test_the_mock_comes_from_the_ami_test_set():
    assert "ES2004a" in C.read_split("ami", "test")


def test_missing_split_file_says_how_to_make_it():
    with pytest.raises(FileNotFoundError, match="make_splits"):
        C.read_split("es_recordings", "nonexistent")


def test_assign_split_is_stable_and_balanced(tmp_path, monkeypatch):
    keys = [f"rec{i}" for i in range(2000)]
    first = [C.assign_split(k) for k in keys]
    assert first == [C.assign_split(k) for k in keys]
    assert 0.45 < first.count("dev") / len(keys) < 0.55
    assert {C.assign_split(k, dev_fraction=0.0) for k in keys} == {"test"}

    monkeypatch.setattr(C, "SPLITS", tmp_path)
    splits = C.write_splits("demo", keys[:10] + keys[:3])  # duplicates collapse
    assert sorted(splits["dev"] + splits["test"]) == sorted(keys[:10])
    assert C.read_split("demo", "dev") == splits["dev"]


# ----------------------------------------------------------------------------- loaders


def test_read_rttm_with_several_recordings(tmp_path):
    path = tmp_path / "all.rttm"
    path.write_text(
        "SPEAKER a 1 0.0 1.5 <NA> <NA> s1 <NA> <NA>\n"
        "SPEAKER b 1 2.0 1.0 <NA> <NA> s2 <NA> <NA>\n"
        "SPEAKER a 1 1.0 1.0 <NA> <NA> s2 <NA> <NA>\n"
    )
    turns = C.read_rttm([path])
    assert sorted(turns) == ["a", "b"]
    assert turns["a"].speakers == ["s1", "s2"] and turns["a"].turns[1].end == 2.0


def test_ami_loader(tmp_path, monkeypatch, sample):
    base = tmp_path / "ami"
    Turns("ES2004a", sample.reference_turns.turns).save(base / "rttm" / "test" / "ES2004a.rttm")
    resources = base / "annotations" / "corpusResources"
    resources.mkdir(parents=True)
    (resources / "meetings.xml").write_text(
        '<meetings><meeting observation="ES2004a">'
        '<speaker nxt_agent="A" global_name="FEE013"/><speaker nxt_agent="B" global_name="MEE014"/>'
        "</meeting></meetings>"
    )
    words = base / "annotations" / "words"
    words.mkdir()
    ns = 'xmlns:nite="http://nite.sourceforge.net/"'
    (words / "ES2004a.A.words.xml").write_text(
        f'<nite:root {ns}><w nite:id="1" starttime="1.0" endtime="1.3">Hello</w>'
        '<w nite:id="2" starttime="1.3" endtime="1.3" punc="true">.</w><vocalsound/></nite:root>'
    )
    (words / "ES2004a.B.words.xml").write_text(  # its leading "?" must not go to A's last word
        f'<nite:root {ns}><w nite:id="2" starttime="0.4" endtime="0.4" punc="true">?</w>'
        '<w nite:id="3" starttime="0.5" endtime="0.9">okay</w></nite:root>'
    )
    monkeypatch.setattr(C, "read_split", lambda corpus, split: ["ES2004a"])

    (rec,) = C.load("ami", "test", tmp_path, mic="sdm")
    assert rec.audio.name == "ES2004a.Array1-01.wav"
    assert rec.turns.turns == sample.reference_turns.turns
    assert [(w.word, w.speaker) for w in rec.words.words] == [
        ("okay", "MEE014"),
        ("Hello.", "FEE013"),
    ]


def test_rttm_corpus_loader_and_missing_reference(tmp_path, monkeypatch):
    rttm = tmp_path / "callhome" / "rttm"
    rttm.mkdir(parents=True)
    (rttm / "part2.rttm").write_text("SPEAKER iaaa 1 0.0 2.0 <NA> <NA> A <NA> <NA>\n")
    monkeypatch.setattr(C, "read_split", lambda corpus, split: ["iaaa"])
    (rec,) = C.load("callhome", "test", tmp_path)
    assert rec.audio == tmp_path / "callhome" / "audio" / "iaaa.wav" and rec.turns.speakers == ["A"]

    monkeypatch.setattr(C, "read_split", lambda corpus, split: ["iaaa", "iaab"])
    with pytest.raises(FileNotFoundError, match="iaab"):
        C.load("callhome", "test", tmp_path)


def test_es_recordings_loader_reads_the_contract_layout(tmp_path, monkeypatch, sample):
    folder = tmp_path / "es_recordings" / "rec1"
    sample.audio.save(folder)
    sample.reference_turns.save(folder)
    sample.reference_words.save(folder)
    (folder / "speakers.json").write_text(json.dumps([{"label": "A", "sex": "female"}]))
    monkeypatch.setattr(C, "read_split", lambda corpus, split: ["rec1"])
    (rec,) = C.load("es_recordings", "dev", tmp_path)
    assert rec.audio.exists() and rec.words.words == sample.reference_words.words
    assert rec.meta["speakers"][0]["sex"] == "female"


def test_common_voice_loader(tmp_path):
    base = tmp_path / "common_voice_es"
    base.mkdir()
    (base / "test.tsv").write_text(
        "client_id\tpath\tsentence\tup_votes\tdown_votes\tage\tgender\taccents\n"
        "spk1\tcommon_voice_es_1.mp3\tHola mundo\t2\t0\ttwenties\tfemale\tCaribe\n"
        "spk2\tcommon_voice_es_2.mp3\t¿Qué tal?\t2\t0\t\t\t\n",
        encoding="utf-8",
    )
    recs = C.load("common_voice_es", "test", tmp_path)
    assert [r.uri for r in recs] == ["common_voice_es_1", "common_voice_es_2"]
    meta = recs[0].meta
    assert (meta["speaker"], meta["age"], meta["gender"], meta["accent"]) == (
        "spk1",
        "twenties",
        "female",
        "Caribe",
    )
    assert recs[1].meta["sentence"] == "¿Qué tal?"


def test_unknown_corpus():
    with pytest.raises(ValueError, match="unknown corpus"):
        C.load("timit", "test")


def test_recording_strata_on_the_mock(sample):
    rec = C.Recording("ami_sample", "ami", SAMPLE_DIR / "audio.wav", sample.reference_turns)
    assert C.duration(rec) == pytest.approx(60, abs=0.01)
    s = C.recording_strata(rec)
    assert s["K"] == "4" and s["duration"] == "<5min" and s["snr"] == "clean"
    assert C.recording_strata(C.Recording("x", "ami", rec.audio, meta={"snr_db": 5}))["snr"] == "5"


# ----------------------------------------------------------------------------- degradation


def snr(clean, noisy, mask=slice(None)):
    noise = noisy.astype(float) - clean
    return 10 * np.log10(np.mean(clean[mask] ** 2) / np.mean(noise[mask] ** 2))


@pytest.mark.parametrize("target", D.SNRS_DB)
def test_mix_at_snr_hits_the_target(target):
    rng = np.random.default_rng(0)
    speech = (0.1 * np.sin(np.arange(16000) / 5)).astype(np.float32)  # quiet enough not to clip
    noise = rng.normal(0, 0.1, 5000).astype(np.float32)  # shorter than speech: looped
    mixed = D.mix_at_snr(speech, noise, target, rng)
    assert snr(speech, mixed) == pytest.approx(target, abs=0.01)


def test_mix_at_snr_uses_speech_regions_and_never_clips():
    rng = np.random.default_rng(1)
    speech = np.zeros(16000, np.float32)
    speech[8000:] = 0.9 * np.sin(np.arange(8000) / 3)
    active = speech != 0
    mixed = D.mix_at_snr(speech, rng.normal(0, 0.5, 16000).astype(np.float32), 0, rng, active)
    assert np.abs(mixed).max() <= 1.0
    # Clipping protection scales speech too, so compare against the scaled clean signal.
    scale = np.dot(mixed[active], speech[active]) / np.dot(speech[active], speech[active])
    assert snr(speech * scale, mixed, active) == pytest.approx(0, abs=0.3)


def test_degrade_writes_a_reproducible_contract_folder(tmp_path, sample):
    noise_file = tmp_path / "musan" / "noise" / "free-sound" / "noise-0001.wav"
    noise_file.parent.mkdir(parents=True)
    sf.write(noise_file, np.random.default_rng(0).normal(0, 0.1, 8000 * 3), 8000)  # 8 kHz
    rec = C.Recording(
        "ami_sample",
        "ami",
        SAMPLE_DIR / "audio.wav",
        sample.reference_turns,
        sample.reference_words,
    )
    noises = D.musan_noises(tmp_path / "musan")
    a = D.degrade(rec, noises, 5, tmp_path / "a")
    b = D.degrade(rec, noises, 5, tmp_path / "b")
    audio = Audio.load(a)
    assert audio.duration == pytest.approx(sample.audio.duration)
    assert (a / "audio.wav").read_bytes() == (b / "audio.wav").read_bytes()
    assert Turns.load(a).turns == sample.reference_turns.turns
    assert Words.load(a).words == sample.reference_words.words
    assert json.loads((a / "degradation.json").read_text())["snr_db"] == 5
    mask = D.speech_mask(sample.reference_turns, len(audio.waveform), audio.sample_rate)
    # PCM_16 quantisation and a possible clipping rescale allow a small tolerance.
    clean = sample.audio.waveform
    scale = np.dot(audio.waveform[mask], clean[mask]) / np.dot(clean[mask], clean[mask])
    assert snr(clean * scale, audio.waveform, mask) == pytest.approx(5, abs=0.2)
