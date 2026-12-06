# Branch rulesets (to be applied by the repository owner)

Collaborators cannot manage rulesets on a personal repository, so the owner (@jccarmenate) applies them once:

```bash
gh api -X POST repos/jccarmenate/speaker-diarization/rulesets --input .github/rulesets/develop.json
gh api -X POST repos/jccarmenate/speaker-diarization/rulesets --input .github/rulesets/main.json
```

Also in **Settings**:
- **General → Default branch**: `develop` (issues then auto-close natively and new PRs target `develop` by default).
- **General → Pull Requests**: allow *squash merging* (default message: *Pull request title*) and *merge commits*; enable *Automatically delete head branches*.
- **Secrets and variables → Actions**: add `HF_TOKEN` for `integration.yml`.

| Branch | Merge method | Required | Why |
|---|---|---|---|
| `develop` | squash | 1 code-owner approval, `lint`, `test`, `conventional-title` | One clean commit per issue |
| `main` | merge commit | 1 approval, `lint`, `test` | Release PRs `develop → main` keep both branches in sync (squash would make them diverge) |
