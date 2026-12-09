"""Data tools (#3): downloader helpers (offline, file:// URLs) and the Audacity label converter."""

import importlib.util
import io
import tarfile
import zipfile

import pytest

from src.core.config import ROOT
from src.core.contracts import Turns, Words


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download = script("download_data")
labels = script("labels_to_contract")


def test_fetch_is_atomic_and_skips_existing(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")
    dest = tmp_path / "out" / "file.bin"
    assert download.fetch(src.as_uri(), dest).read_bytes() == b"payload"
    src.write_bytes(b"changed")
    assert download.fetch(src.as_uri(), dest).read_bytes() == b"payload"  # already there
    assert not list(dest.parent.glob("*.part"))


def test_extract_selects_members_from_zip_and_streamed_tar(tmp_path):
    files = {
        "musan/noise/free-sound/noise-0001.wav": b"wav",
        "musan/speech/x.wav": b"speech",
        "README": b"readme",
    }
    archive_zip, archive_tar = tmp_path / "a.zip", tmp_path / "a.tar.gz"
    with zipfile.ZipFile(archive_zip, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    with tarfile.open(archive_tar, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))

    for archive in (archive_zip, archive_tar):
        out = tmp_path / archive.name.replace(".", "_")
        assert download.extract(archive, out, download.keep_from("musan/noise/")) == 1
        assert (out / "musan/noise/free-sound/noise-0001.wav").read_bytes() == b"wav"


def test_extract_refuses_paths_outside_the_destination(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.txt", b"x")
    with pytest.raises(ValueError, match="unsafe path"):
        download.extract(archive, tmp_path / "out", lambda name: name)
    assert not (tmp_path / "escape.txt").exists()


def test_labels_to_contract(tmp_path):
    folder = tmp_path / "es_reunion01"
    folder.mkdir()
    path = folder / "labels.txt"
    path.write_text(
        "0.500000\t2.500000\tS1: Hola a todos, ¿empezamos?\n"
        "\\\t0.0\t0.0\n"  # spectral-selection line exported by Audacity
        "2.000000\t3.000000\tS2: sí\n"
        "4.000000\t4.500000\tS1:\n",
        encoding="utf-8",
    )
    turns, words = labels.convert(path)
    assert turns.uri == "es_reunion01" and turns.speakers == ["S1", "S2"]
    assert len(turns.turns) == 3
    assert [w.word for w in words.words] == ["Hola", "a", "todos,", "¿empezamos?", "sí"]
    assert words.words[0].start == 0.5 and words.words[3].end == 2.5
    assert [w.speaker for w in words.words] == ["S1"] * 4 + ["S2"]
    turns.save(folder)
    words.save(folder)
    assert Turns.load(folder).turns == turns.turns and Words.load(folder).words == words.words


def test_labels_to_contract_reports_bad_lines(tmp_path):
    path = tmp_path / "rec" / "labels.txt"
    path.parent.mkdir()
    path.write_text("0.5 2.5 S1: sin tabuladores\n")
    with pytest.raises(ValueError, match="labels.txt:1"):
        labels.convert(path)
