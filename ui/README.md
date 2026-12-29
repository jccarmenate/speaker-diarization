# UI

React + TypeScript project, built with Vite. It is separate from the Python code: the only link is
the API contract, [`docs/api/openapi.yaml`](../docs/api/README.md). The interface text is in Spanish,
like the sketch it comes from.

**The UI contains no results, not even as examples.** Everything it shows comes from the API.

## Run it

You need Node 22.12 or later and at least one run of the pipeline.

1. **Get a run.** `outputs/` is not in git, so without this step the list is empty. Until #49 is
   merged, `src.pipeline` is only in the branch `feat/20-p0-pipeline`. It needs the models: the
   extras `asr` and `diarization`, and access to pyannote on Hugging Face. From the root of the
   repository, with the 60 s sample (about one minute on a CPU, plus the first download):

   ```bash
   git switch feat/20-p0-pipeline
   pip install -e ".[asr,diarization]"
   python -m src.pipeline data/mocks/ami_sample/audio.wav --language en --out outputs/ami_sample
   git switch feat/ui-api-contract
   ```

   Someone else's run works too: copy its folder inside `outputs/`.

2. **Start the API**, from the root of the repository. It shows every `outputs/<recording>/`:

   ```bash
   python -m src.api.dev_server
   ```

3. **Start the UI**, in another terminal:

   ```bash
   cd ui
   npm install
   npm run dev        # http://localhost:5173
   ```

The development server is read-only: uploading and deleting answer that they are not available. They
will work with the real server, which does not exist yet.

| Command | What it does |
|---|---|
| `npm run dev` | Development server; sends `/api` to `127.0.0.1:8000` |
| `npm run build` | Checks the types and builds the static site in `dist/` |
| `npm test` | Unit tests |
| `npm run types` | Generates `src/api/schema.d.ts` again. Run it when the contract changes: what no longer fits stops compiling |

The built site calls `/api/v1` on its own server. To use another address, build with `VITE_API_URL`.

## Screens

| Route | Screen |
|---|---|
| `#/` | New analysis and recent recordings |
| `#/grabaciones` | Every recording: search, delete |
| `#/g/<id>` | One recording: progress, error, or result (transcript and speakers) |

## Code

| Path | Job |
|---|---|
| `src/api/` | `client.ts` (calls), `queries.ts` (hooks), `types.ts` (generated types, with short names) |
| `src/lib/` | Logic without React: formats, transcript search, player |
| `src/components/`, `src/pages/` | What is on screen |

- **The player clock is outside React.** It changes 60 times a second, so each component subscribes
  only to the value it shows (`usePlayer`). Putting the time in a state would render the whole
  transcript on every frame.
- **A speaker keeps the colour of their label**, always with the name next to it. The eight colours
  were checked for colour blindness; from the ninth speaker on, grey.
- **The voice profile is shown as probabilities**, never as a fact about the person.
- Fonts are in `src/fonts/` (Inter and Space Grotesk, SIL Open Font License), so opening the page
  calls no third party.
