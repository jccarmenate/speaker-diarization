"""Fetch the public corpora into data/raw/ (layout in data/README.md).

    python scripts/download_data.py ami                  # dev+test, IHM-mix and SDM (~2.2 GB)
    python scripts/download_data.py ami --split test --mic ihm
    python scripts/download_data.py musan                # 10.5 GB archive, keeps only noise/
    python scripts/download_data.py callhome --ldc /path/to/LDC2001S97
    python scripts/download_data.py status               # what is already in place

Files already present are skipped, and downloads go to ``*.part`` first, so an interrupted run can
simply be restarted. Common Voice and Albayzin need a manual step (see data/README.md).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.corpora import AMI_MICS, DATA_ROOT, read_split  # noqa: E402

AMI_AUDIO = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{uri}/audio/{uri}.{mic}.wav"
AMI_ANNOTATIONS = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AMI_SETUP = "https://github.com/BUTSpeechFIT/AMI-diarization-setup/archive/refs/heads/main.zip"
MUSAN = "https://www.openslr.org/resources/17/musan.tar.gz"
SRE2000_KEY = "https://www.openslr.org/resources/10/sre2000-key.tar.gz"  # CALLHOME reference RTTM


def fetch(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it exists (atomic: ``.part`` then rename)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    part.replace(dest)
    return dest


def extract(archive: Path, dest: Path, select: Callable[[str], str | None]) -> int:
    """Extract the members ``select`` maps to a relative path; returns how many were written.

    Members are copied one by one (never ``extractall``), refusing paths that leave ``dest``.
    Tar archives are read as a stream, so a 10 GB .tar.gz is decompressed only once.
    """
    dest = dest.resolve()
    count = 0

    def write(name: str, open_member: Callable) -> None:
        nonlocal count
        rel = select(name)
        if rel is None:
            return
        out = (dest / rel).resolve()
        if dest not in out.parents:
            raise ValueError(f"unsafe path in {archive}: {name}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open_member() as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
        count += 1

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not info.is_dir():
                    write(info.filename, lambda info=info: z.open(info))
    else:
        with tarfile.open(archive, "r|*") as t:
            for member in t:
                if member.isfile():
                    write(member.name, lambda member=member: t.extractfile(member))
    return count


def keep_from(*markers: str) -> Callable[[str], str | None]:
    """Keep members whose path contains a marker, dropping whatever comes before it."""

    def select(name: str) -> str | None:
        for marker in markers:
            _, sep, rest = name.partition(marker)
            if sep:
                return marker + rest
        return None

    return select


# ----------------------------------------------------------------------------- corpora


def ami(root: Path, splits: list[str], mics: list[str]) -> None:
    base = root / "ami"
    for split in splits:
        for uri in read_split("ami", split):
            for mic in mics:
                name = f"{uri}.{AMI_MICS[mic]}.wav"
                fetch(
                    AMI_AUDIO.format(uri=uri, mic=AMI_MICS[mic]),
                    base / "amicorpus" / uri / "audio" / name,
                )
    downloads = base / "downloads"
    annotations = fetch(AMI_ANNOTATIONS, downloads / "ami_public_manual_1.6.2.zip")
    extract(annotations, base / "annotations", keep_from("words/", "corpusResources/meetings.xml"))
    setup = fetch(AMI_SETUP, downloads / "AMI-diarization-setup.zip")

    def rttms(name: str) -> str | None:  # only_words/rttms/{dev,test,train}/<uri>.rttm
        _, sep, rest = name.partition("only_words/rttms/")
        return rest if sep and rest.endswith(".rttm") else None

    extract(setup, base / "rttm", rttms)


def musan(root: Path) -> None:
    archive = fetch(MUSAN, root / "musan" / "downloads" / "musan.tar.gz")
    n = extract(archive, root, keep_from("musan/noise/"))
    print(f"{n} MUSAN noise files; the archive can be deleted: {archive}")


def callhome(root: Path, ldc: Path) -> None:
    """Convert the LDC2001S97 SPHERE files to WAV and fetch the NIST SRE 2000 reference RTTM."""
    base = root / "callhome"
    for sph in sorted(ldc.rglob("*.sph")):
        out = base / "audio" / f"{sph.stem}.wav"
        if out.exists():
            continue
        try:
            audio, sr = sf.read(sph, dtype="int16")
        except RuntimeError as err:  # e.g. shorten-compressed SPHERE: libsndfile cannot read it
            sys.exit(f"{sph}: {err}. Convert it with sph2pipe -f wav, then rerun.")
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, audio, sr, subtype="PCM_16")
    key = fetch(SRE2000_KEY, base / "downloads" / "sre2000-key.tar.gz")
    n = extract(
        key, base / "rttm", lambda name: Path(name).name if name.endswith(".rttm") else None
    )
    print(f"{n} RTTM file(s) in {base / 'rttm'}")


def status(root: Path) -> None:
    for corpus in ("ami", "callhome", "albayzin", "es_recordings", "common_voice_es", "musan"):
        base = root / corpus
        audio = (
            sum(1 for p in base.rglob("*") if p.suffix in {".wav", ".mp3"}) if base.exists() else 0
        )
        rttm = sum(1 for _ in base.rglob("*.rttm")) if base.exists() else 0
        print(
            f"{corpus:16s} {'present' if base.exists() else 'missing':8s} audio={audio} rttm={rttm}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("corpus", choices=["ami", "musan", "callhome", "status"])
    p.add_argument("--root", type=Path, default=DATA_ROOT)
    p.add_argument("--split", nargs="+", default=["dev", "test"])
    p.add_argument("--mic", nargs="+", choices=sorted(AMI_MICS), default=sorted(AMI_MICS))
    p.add_argument("--ldc", type=Path, help="CALLHOME: folder of the LDC2001S97 release")
    args = p.parse_args()

    if args.corpus == "ami":
        ami(args.root, args.split, args.mic)
    elif args.corpus == "musan":
        musan(args.root)
    elif args.corpus == "callhome":
        if not args.ldc:
            p.error("callhome needs --ldc (the corpus is licensed by LDC, it cannot be downloaded)")
        callhome(args.root, args.ldc)
    status(args.root)


if __name__ == "__main__":
    main()
