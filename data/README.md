# Data

Only two folders are versioned: `mocks/` (the 60 s AMI sample every block tests against) and
`splits/` (which recordings are dev and which are test). Audio, annotations, degraded copies and
system outputs live in `data/raw/`, `data/interim/` and `outputs/`, which git ignores. Never commit
them: several corpora are licensed, and our own recordings contain personal data.

```
data/
├── mocks/ami_sample/      versioned: one artifact per contract (CONTRIBUTING.md §5)
├── splits/<corpus>/       versioned: dev.txt / test.txt, one uri per line
├── raw/                   ignored: corpora as downloaded (layout below)
└── interim/               ignored: derived sets, e.g. interim/degraded/ami_test_snr5/<uri>/
outputs/                   ignored: baselines/<pipeline>/<set>/, search/, reports/
```

Check what is in place at any time with `python scripts/download_data.py status`.

## Corpora

| Corpus | Use | Access | How |
|---|---|---|---|
| AMI (IHM-mix, SDM) | diarization reproduction, Table 1 | free, CC BY 4.0 | `python scripts/download_data.py ami` (~2.2 GB for dev+test, both mics) |
| CALLHOME (NIST SRE 2000 disk 8) | diarization reproduction, Table 1 | LDC2001S97, needs an LDC licence | `python scripts/download_data.py callhome --ldc <LDC folder>` |
| Our Spanish recordings | end-to-end evaluation in Spanish | own, with signed consent | [annotation guideline](../docs/data/annotation_guideline.md) + [consent form](../docs/data/consent_form.md) |
| Albayzin / RTVE | Spanish diarization (if granted) | licence agreement with RTVE–Universidad de Zaragoza | request (status below), then copy to `raw/albayzin/` |
| Common Voice es | attributes (sex, age, accent) for P5 | free, CC0, account and terms on Mozilla's site | manual download (below) |
| MUSAN (noise) | controlled degradation at 20/10/5/0 dB | free, OpenSLR 17 | `python scripts/download_data.py musan` (10.5 GB archive, only `noise/` is kept) |

Downloads are resumable: existing files are skipped and partial ones are written as `*.part`.

### Layout under `data/raw/`

The loaders (`src/evaluation/corpora.py`) expect exactly this. `load(corpus, split)` returns, for each
recording, the audio path, the reference turns and words, and metadata.

```
raw/
├── ami/
│   ├── amicorpus/<uri>/audio/<uri>.Mix-Headset.wav    IHM-mix   (mic="ihm")
│   ├── amicorpus/<uri>/audio/<uri>.Array1-01.wav      SDM       (mic="sdm")
│   ├── rttm/{dev,test,train}/<uri>.rttm               BUTSpeechFIT/AMI-diarization-setup, only_words
│   └── annotations/
│       ├── words/<uri>.<A-E>.words.xml                AMI manual annotations 1.6.2
│       └── corpusResources/meetings.xml               agent letter -> global speaker id
├── callhome/
│   ├── audio/<uri>.wav                                converted from the LDC SPHERE files
│   └── rttm/*.rttm                                    NIST SRE 2000 key (OpenSLR 10), as in Kaldi
├── albayzin/
│   ├── audio/<uri>.wav
│   └── rttm/**/*.rttm
├── es_recordings/
│   ├── <uri>/audio.wav, turns.rttm, words.json, speakers.json, labels.txt    contract layout
│   └── enrollment/<subject>.wav                       only for participants who consented
├── common_voice_es/
│   ├── dev.tsv, test.tsv                              release splits (already speaker-disjoint)
│   └── clips/*.mp3
└── musan/noise/{free-sound,sound-bible}/*.wav
```

### Manual steps

- **CALLHOME.** The LDC release is licensed, so the script cannot download it.
  1. Point `--ldc` at the release; the script converts its `.sph` files to WAV. If libsndfile cannot read a file (shorten-compressed SPHERE), convert it with `sph2pipe -f wav` and rerun.
  2. The script downloads the reference RTTM from OpenSLR 10.
- **Common Voice es.**
  1. Download the Spanish release from Mozilla Common Voice. This needs an account and accepting the terms.
  2. Extract the `es/` folder to `raw/common_voice_es/`.
  3. Write the release version here: _not downloaded yet_.
- **Albayzin / RTVE.**
  1. Request access through the RTVE–Universidad de Zaragoza chair (Cátedra RTVE), which licenses the RTVE2018/2020 diarization databases.
  2. Once granted, copy the audio and RTTMs to `raw/albayzin/`.
  3. Create the splits with `python scripts/make_splits.py albayzin`, or copy the official partition into `splits/albayzin/`.

| Request | Sent | Answer | Notes |
|---|---|---|---|
| Albayzin / RTVE | _pending_ | – | tracked in issue #3 |
| LDC (CALLHOME) | _pending_ | – | institutional licence? |

## Splits

- **AMI**: Full-corpus-ASR partition, 18 dev and 16 test meetings (BUTSpeechFIT lists). The mock `ES2004a` belongs to **test**.
- **CALLHOME**: part1 (249 recordings) is dev and part2 (250) is test, as in the pyannote benchmark.
- **Common Voice**: the release's own `dev.tsv` and `test.tsv`.
- **Our recordings and Albayzin**: `python scripts/make_splits.py <corpus>`. The split is a hash of the uri (`assign_split`), so adding recordings never moves the existing ones. For attributes, split by participant code instead.

Commit the split files. Tune only on dev; test is touched once per system, with the configuration chosen on dev.

## Derived data

| What | Command | Output |
|---|---|---|
| Degraded copies | `python scripts/degrade.py --corpus ami --split test` | `interim/degraded/ami_test_snr{20,10,5,0}/<uri>/` |
| Baselines | `python scripts/run_baseline.py --pipeline 3.1 --corpus ami --split test` | `outputs/baselines/3.1/ami_test_ihm/` |
| Random-search trials | `python scripts/random_search.py --out outputs/search/<system>` | `trial_XXX.yaml` |
| Comparison report | `python scripts/compare_systems.py --reference … --system … --baseline …` | Markdown + JSON |
