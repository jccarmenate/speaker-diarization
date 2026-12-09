# Contributing

How the six of us work in parallel without waiting for each other. Read it once before your first PR.

## 1. Team, blocks and review pairs

| Block | Owner | Folder | Review pair |
|---|---|---|---|
| P1 Segmentation and reconstruction | @Bazan49 | `src/diarization/segmentation/` | @MaureenSales |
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

- Every artifact exchanged between blocks has a contract in `src/core/contracts/`: a typed schema, `load_*`/`save_*` functions, a validator and a **mock generator**.
- Mocks live in `data/mocks/<recording>/` and come from pyannote 3.1 or the oracle reference, so they are realistic.
- **Read your inputs only through the contract loaders**, from the path given in `configs/pipeline.yaml`. Each input has `source: mock | real`. Integration (M2) just flips it to `real`.

| Contract | Producer → consumers | Mock you start from |
|---|---|---|
| Audio (WAV mono 16 kHz) | P3 → all | preprocessed sample |
| Segmentation `segmentation.npz` (`s`, `b` C×589×3, window starts, frame step) | P1 → P2, P3 | pyannote 3.1 segmentation, or R3 from the RTTM |
| Embeddings & clustering `embeddings.npz` (`e` C×3×256, `n_wk`, `pi_w`, `mu_c`) | P2 → P1, P5 | pyannote 3.1 embeddings/clusters, or R4 oracle `pi_w` |
| Turns RTTM (normal + exclusive) | P1 → P4, P6 | reference RTTM / pyannote output |
| Words `words.json` (`word`, `start`, `end`, `conf`, punctuation kept) | P3 → P4 | reference words (R5) / WhisperX |
| Attributes `attributes.json` (per-speaker probability distributions) | P5 → P6 | — |
| Speaker identity map `identity_map.json` | P5 → P4, P6 | — |
| Config `configs/pipeline.yaml` (Table 2 parameters) | all → P6 | — |

**Changing a contract:** open an issue with the *Contract change* template, then a PR labelled `type:contract-change` that updates schema + mock generator + `data/mocks` + contract tests. It needs the approval of **every consumer** listed above (GitHub only enforces one; the rest is our rule). Never change a format silently inside your module.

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
| `integration.yml` | manual / weekly | `pytest -m slow` with real models (needs the `HF_TOKEN` secret) |

Branch rules and repository settings are in [`.github/rulesets/README.md`](.github/rulesets/README.md) (applied by the repo owner).
