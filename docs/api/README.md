# API between the UI and the pipeline

Status: **proposal**. [`openapi.yaml`](openapi.yaml) is the contract; this page says why it is like
that. The UI in [`ui/`](../../ui/README.md) follows it and its types are generated from
it. **The real server does not exist yet**: [`src/api/dev_server.py`](../../src/api/dev_server.py)
serves finished runs, read-only, to work on the UI.

## Flow

1. `POST /recordings` stores the file and answers `202` with a `queued` recording.
2. The UI polls `GET /recordings/{id}` and shows its `stages`.
3. When `status` is `done`, `GET /recordings/{id}/result` returns everything the page needs, and
   `/audio` serves the sound.

There is one result document instead of one endpoint per artifact, because the page needs all of
them at once. The artifacts are still available, unchanged, in `/files/{name}`.

## Where each field comes from

`src/api/result.py` builds the result from an output folder of `src.pipeline`. `tests/api/` checks it,
and every answer of the development server, against `openapi.yaml`.

| Field | Source | Owner |
|---|---|---|
| `turns` | `turns.rttm` | P1 |
| `overlaps` | Computed from `turns` | API |
| `utterances`, `words[].conf` | `words.json` | P4 |
| `speakers[].style` | `style.json` | P4 |
| `speakers[].attributes` | `attributes.json`; `null` until #13 | P5 |
| `speakers[].identity` | `identity_map.json`; `null` until #14 | P5 |
| `speakers[].name` | Typed by the user; the server stores it | API |
| `waveform` | `audio.wav` | API |
| `stages`, `rtf` | `run.json` | Pipeline (#20) |

## Decisions

- **No percentage or remaining time.** No stage reports its progress. The UI shows which stage is
  running and how long the finished ones took.
- **`conf` is not accuracy.** It says how well a word fits the audio in the CTC alignment. The UI
  only uses it to underline doubtful words (`conf < low_confidence`). The threshold, 0.2, is a
  starting value: nobody has measured it against real errors.
- **`null` means "did not run"**, never "found nothing".
- **Names do not change labels.** `SPEAKER_00` stays in every artifact; `name` is only for display.

## Changes from the sketch

| In the sketch | In the UI | Reason |
|---|---|---|
| "Contexto y resumen" page (topics, decisions, tasks, tone) | "Hablantes" tab: conversation dynamics and voice profile | No block of the design produces a summary |
| Estimated accuracy (94 %) | Doubtful words | Accuracy needs a reference transcript |
| Percentage per stage, time left, e-mail notice | State and time of each stage | See above |
| Choose what to analyse | Language, number of speakers, noise reduction | The pipeline always runs every stage; these are its real options |
| Account, quota, settings, share | Nothing | No user accounts in the project |
| DOCX and SRT export | TXT, RTTM and JSON | They are what the pipeline writes |
| Merge speakers, correct words | Rename speakers | Open question below |

## What the server needs

- A queue with one worker: one analysis takes several GB of memory.
- A callback in `run_pipeline` for each stage that starts or ends. Today the times are only known
  at the end, in `run.json`.
- A way to cancel a running analysis (`DELETE`).
- `Range` requests in `/audio`, or browsers cannot jump inside the recording.
- CORS for the address of the UI, or to serve the built UI itself.
- Limits on size and type, and generated file names on disk.

## Open questions

1. Who builds the server? It is not in any issue.
2. Should users be able to merge two speakers or correct a word? Both would change the artifacts
   that the evaluation reads, so they would need a separate copy.
3. How are voices enrolled for identity (#14)? A voice print is biometric data: it needs consent and
   a way to delete it. The contract leaves it out.
4. Is a summary in scope? If so, it needs a new block and a contract of its own.
