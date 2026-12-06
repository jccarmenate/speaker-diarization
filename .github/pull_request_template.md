<!-- Title: Conventional Commits, e.g. `feat(clust): add centroid-linkage AHC`. It becomes the squash commit on develop. -->

Closes #

## What
<!-- What changes and why, in a few lines -->

## How to verify
<!-- Commands, data, expected numbers (e.g. DER vs pyannote) -->

## Checklist
- [ ] Base branch is `develop` (only release PRs target `main`)
- [ ] Only touches my block's folder/tests/config section (or is labelled `type:contract-change`)
- [ ] Fast tests added/updated; `pytest -m "not slow"` passes locally
- [ ] Validation against pyannote / reference run locally (`pytest -m slow`) if applicable
- [ ] New parameters live in `configs/pipeline.yaml`, not hard-coded
- [ ] No data, models or secrets committed
