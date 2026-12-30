# Contributing

How the six of us work in parallel without waiting for each other. Read it once before your first PR.

## 1. Team, blocks and review pairs

| Block | Owner | Folder | Review pair |
|---|---|---|---|
| P1 Segmentation and reconstruction | @Bazan49 | `src/diarization/segmentation/`, `src/diarization/reconstruction/`, `src/diarization/oracle/` | @MaureenSales |
| P2 Embeddings and clustering | @MaureenSales | `src/diarization/clustering/` | @Bazan49 |
| P3 ASR branch (and audio preprocessing) | @AmandaMedina17 | `src/asr/` | @LianetSoto |
| P4 Word–speaker fusion and A1 | @LianetSoto | `src/fusion/` | @AmandaMedina17 |
| P5 Vocal attributes, A3 and speaker identity | @sebagonz106 | `src/attributes/` | @jccarmenate |
| P6 Data, metrics and experimental protocol | @jccarmenate | `src/evaluation/` | @sebagonz106 |
| Shared contracts | everyone | `src/core/contracts/` | every consumer |

Tests mirror the folders (`tests/diarization/clustering/`, …). `CODEOWNERS` requests the right reviewer automatically.

**Rule:** you only edit your folder, your tests and your section of `configs/pipeline.yaml`. Anything in `src/core/contracts/` follows [§5](#5-contracts-and-mocks).

## 2. One-time setup

```bash
git clone https://github.com/jccarmenate/speaker-diarization.git
cd speaker-diarization
git switch develop

python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"            # core + ruff, pytest, pre-commit (light, what CI uses)
pip install -e ".[diarization]"    # plus the extra of your block: diarization | asr | fusion | attributes | evaluation | all
pre-commit install                 # lint + format on every commit

cp .env.example .env               # then set HF_TOKEN (accept the pyannote model terms on Hugging Face first)
```

GPU users: install the CUDA build of `torch` first, following pytorch.org, then the extras.

## 3. Branches

```
main      ← stable; only receives release PRs from develop at the end of each milestone
develop   ← integration branch; every feature PR targets develop
  └─ <type>/<issue#>-<short-slug>   ← your work, short-lived (days, not weeks)
```

Branch names: `feat/8-centroid-ahc`, `fix/10-numeral-interpolation`, `exp/24-ward-linkage`, `docs/26-p2-section`, `chore/1-repo-setup`.

Always branch from an up-to-date `develop`:

```bash
git switch develop && git pull
git switch -c feat/8-centroid-ahc
```

If `develop` moves while you work: `git pull --rebase origin develop` (or merge it in), then push again.

## 4. Daily workflow, step by step

1. **Pick your issue.** Each issue is assigned to its owner and has a milestone (M0–M4). Work top-down by milestone and `priority:high` first. Tick the checklist in the issue as you progress.
2. **Branch** from `develop` as above.
3. **Commit small and often** using [Conventional Commits](https://www.conventionalcommits.org):

   ```
   <type>(<scope>): <imperative description, lower case, no period>
   ```

   | type | use for |
   |---|---|
   | `feat` | new functionality |
   | `fix` | bug fix |
   | `test` | tests only |
   | `refactor` / `perf` | restructuring / speed, same behaviour |
   | `exp` | experiment code, configs or results (M3) |
   | `docs` | documentation and report |
   | `chore` / `ci` / `build` | tooling, workflows, dependencies |

   Scopes: `seg` (P1), `clust` (P2), `asr` (P3), `fusion` (P4), `attr` (P5), `eval` (P6), `contracts`, `config`, `ci`, `docs`.

   Examples: `feat(clust): add centroid-linkage AHC`, `test(seg): compare b with pyannote 3.1`, `fix(asr): keep punctuation in words.json`.

4. **Test locally:**
   - `pytest -m "not slow"` → fast tests (same as CI). Use synthetic tensors or `data/mocks/`.
   - `pytest -m slow` → validation against pyannote / real models / real data. Mark these tests with `@pytest.mark.slow`; they never run in PR CI.
5. **Open a PR into `develop`** (a draft PR early is welcome):
   - Title in Conventional Commits format — it becomes the single commit on `develop` (squash merge). CI checks it.
   - Body: `Closes #<issue>` and fill the template.
   - Keep PRs small (≲ 400 changed lines). Split big issues into several PRs; only the last one says `Closes`, the others `Part of #N`.
6. **CI must be green:** `lint` (ruff), `test` (fast + contract tests), `conventional-title`.
7. **Review:** your pair is requested automatically and should answer within ~1 working day. Address comments with new commits (no force-push needed).
8. **Squash and merge** once approved. The branch is deleted and the issue is closed automatically.

### Releases (`develop → main`)

At the end of each milestone a PR `develop → main` titled `release: M1 independent development` (etc.) is opened and merged with a **merge commit** (not squash, so both branches stay in sync). Tag it `v0.<milestone>.0`.

## 5. Contracts and mocks

This is what lets everyone work in parallel from day one.

### 5.1 Contracts

Every artifact exchanged between blocks is a class in `src/core/contracts/` with the same interface: `validate()`, `save(path)`, `load(path)` and a registered `make_mock`. **Never read or write these files by hand**: `load` validates on read, `save` validates on write, so a format error fails at the boundary between blocks.

```python
from src.core.contracts import Segmentation, SpeakerEmbeddings

seg = Segmentation.load("data/mocks/ami_sample")  # a folder or a file path
emb = SpeakerEmbeddings(e=e, n_wk=n_wk, pi_w=pi_w, mu_c=mu_c)
emb.save("outputs/ES2004a")  # -> outputs/ES2004a/embeddings.npz
```

| Contract (class) | File | Producer → consumers | Key content |
|---|---|---|---|
| `Audio` | `audio.wav` | P3 → all | mono 16 kHz float32 |
| `Segmentation` | `segmentation.npz` | P1 → P2 | `s`, `b` (C×F×K), window starts, frame timing |
| `SpeakerEmbeddings` | `embeddings.npz` | P2 → P1, P5 | `e` (C×K×256, NaN = inactive), `n_wk`, `pi_w` (−1 = inactive, not necessarily injective, see `is_injective()`), `mu_c` |
| `Turns` | `turns.rttm` | P1 → P3, P4, P6 | RTTM; cluster *i* is labelled `SPEAKER_{i:02d}`; `speech_regions()` = V_f (P3's voice regions) |
| `ExclusiveTurns` | `turns_exclusive.rttm` | P1 → P4, P6 | same, at most one speaker at a time (K_f ≤ 1) |
| `ClusterScores` | `cluster_scores.npz` | P1 → P4 | S(f, c) from the probabilities `s` on the global frame grid (T × N), column c ↔ `SPEAKER_{c:02d}`; `coverage` = windows per frame |
| `Words` | `words.json` | P3 → P4 | `word`, `start`, `end`, `conf`, `interpolated`, `speaker`; punctuation attached |
| `Attributes` | `attributes.json` | P5 → P6 | per-speaker distributions (sum to 1) + estimates |
| `IdentityMap` | `identity_map.json` | P5 → P4, P6 | label → enrolled subject or `null`, score |

Artifacts of one recording live in a folder named after the recording (`outputs/<uri>/`).

### 5.2 Mocks

`data/mocks/ami_sample/` holds one valid artifact per contract for a 60 s clip of AMI ES2004a (4 speakers, CC BY 4.0), produced by **pyannote 3.1** (segmentation, embeddings, clusters, turns) or the **oracle reference** (words = R5, attributes and identities from corpus metadata). It also has `reference/` (true turns, words with speaker, speaker metadata) and `golden/` (pyannote's speaker count and discrete diarization).

They are committed, so you just `git pull`. Only whoever changes a contract regenerates them:

```bash
pip install -e ".[diarization]"      # + Hugging Face access to pyannote/segmentation-3.0 and speaker-diarization-3.1
python scripts/make_mocks.py         # runs pyannote 3.1 once and calls every contract's make_mock
```

### 5.3 Entry points, golden tests and the sample report

Each block exposes fixed entry points in its package `__init__.py` (stubs raising `NotImplementedError` until implemented):

| Block | Entry points |
|---|---|
| P1 `src/diarization/segmentation` | `segment(audio, config) -> Segmentation` |
| P1 `src/diarization/reconstruction` | `reconstruct(segmentation, embeddings, config, exclusive=False) -> Turns`, `score_clusters(segmentation, embeddings, config) -> ClusterScores` |
| P1 `src/diarization/oracle` (only for the experiments) | `oracle_speech(segmentation, reference) -> Segmentation` (R2), `oracle_segmentation(segmentation, reference, config) -> Segmentation` (R3), `oracle_identity(segmentation, embeddings, reference) -> SpeakerEmbeddings` (R4) |
| P2 `src/diarization/clustering` | `embed(audio, segmentation, config) -> SpeakerEmbeddings`, `cluster(embeddings, segmentation, config) -> SpeakerEmbeddings` |
| P3 `src/asr` | `preprocess(path, config) -> Audio`, `transcribe(audio, turns, config) -> Words` |
| P4 `src/fusion` | `assign_speakers(words, turns, exclusive_turns, config) -> Words` |
| P5 `src/attributes` | `estimate_attributes(...) -> Attributes`, `match_identities(...) -> IdentityMap` |

`config` is your block's section of `configs/pipeline.yaml`. Keep the signatures; write the implementation in other modules of your package if you like.

- **Golden tests** (`tests/<block>/test_golden.py`) call your entry point on the mock inputs and compare with pyannote 3.1 or the reference (e.g. *your `cluster` must reproduce pyannote's `pi_w`*). They are skipped while you still have a stub and start checking you the moment you implement it. Numpy-only stages run in CI on every PR; stages that need model weights are `slow`.
- **Sample report** (`python scripts/sample_report.py`): runs the whole chain, using your code where it exists and mocks elsewhere, and prints each stage's check plus the end-to-end DER against the AMI reference. CI posts it as a comment on every PR, with the difference against `develop`.
- **Full pipeline** (`python -m src.pipeline <audio or video> [--language en] [--out folder]`): runs the real code of every block on any file and writes all the contract artifacts, the transcript and `run.json` (time per stage, RTF) to `outputs/<uri>/`. Needs the models (`pip install -e ".[all]"` and the Hugging Face token). `tests/test_pipeline.py` checks its wiring in CI with mocks, and with the real models in `integration.yml`.

### 5.4 Example: implementing a block

Melissa (P2) implements clustering (#8):

```bash
git switch develop && git pull
git switch -c feat/8-centroid-ahc
pytest tests/diarization/clustering        # SKIPPED: cluster not implemented yet (#8)
```

She writes `src/diarization/clustering/ahc.py` and calls it from the stub:

```python
def cluster(embeddings, segmentation, config):
    pi_w, mu_c = centroid_ahc(
        embeddings.e, threshold=config["threshold"], min_cluster_size=config["min_cluster_size"]
    )
    return SpeakerEmbeddings(e=embeddings.e, n_wk=embeddings.n_wk, pi_w=pi_w, mu_c=mu_c)
```

```bash
pytest tests/diarization/clustering        # FAILED: pi_w agreement with pyannote 3.1 = 82% -> fix -> PASSED
python scripts/sample_report.py            # cluster ✅ 100 %, end-to-end DER
git commit -m "feat(clust): add centroid-linkage AHC"
git push -u origin HEAD                    # open PR -> develop, body "Closes #8"
```

On the PR, CI runs lint and tests (including her golden test) and comments the sample report: `cluster ✅ pi_w agreement 100 %`. Aixa reviews it, it is squash-merged and #8 closes. Nobody waited for anyone: she used pyannote's embeddings as input, and when P1/P2's real outputs exist (M2) only `sources:` in the YAML changes.

### 5.5 Changing a contract

Open an issue with the *Contract change* template, then a PR labelled `type:contract-change` that updates the class, its `make_mock`, the regenerated `data/mocks` and the contract tests. It needs the approval of **every consumer** (GitHub only enforces one; the rest is our rule). Never change a format silently inside your module.

## 6. Configuration

All tunable parameters (design doc, Table 2) live in `configs/pipeline.yaml`, one section per block, never hard-coded. P6's random search reads this file, so it can tune your module without touching your code.

## 7. Data, models and secrets

- Never commit raw data, model weights, outputs or `.env`. Only small files in `data/mocks/` are versioned.
- Data locations and download instructions: `data/README.md` (issue #3).
- Spanish recordings with participants' metadata or enrollment audio require signed consent.

## 8. Milestones

| Milestone | What happens | Sync points |
|---|---|---|
| M0 Setup & contracts | #1 setup, #2 contracts and mocks (everyone), #3 data | Joint review of the contracts PR |
| M1 Independent development | Each block validated against pyannote or the oracle reference | Pair reviews only |
| M2 Integration | Mocks replaced by real modules (#19), end-to-end pipeline (#20) | One integration meeting |
| M3 Experiments | Reductions and alternatives with the P6 harness and equal tuning budget | — |
| M4 Final report | Each owner writes their block's section (#26) | Final review |

## 9. CI at a glance

| Workflow | When | What |
|---|---|---|
| `ci.yml` | PRs and pushes to `develop`/`main` | ruff lint + format check; fast and contract tests (no model downloads) |
| `pr-title.yml` | PRs | Conventional Commits title |
| `labeler.yml` | PRs | `block:Px` / `type:contract-change` labels from changed paths |
| `pr-issue-sync.yml` | PRs | Copies the labels and milestone of the issue in `Closes #N` / `Part of #N` to the PR; warns if there is none |
| `sample-report.yml` | PRs touching `src/`, `configs/`, `data/mocks/` | Comments the sample report (per-stage checks, DER) vs the base branch |
| `integration.yml` | manual / weekly | `pytest -m slow` + full sample report with real models (needs the `HF_TOKEN` secret) |

Branch rules and repository settings are in [`.github/rulesets/README.md`](.github/rulesets/README.md) (applied by the repo owner).
