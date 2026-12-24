# Kaggle runner

Use the private Kaggle notebook `akash2970/cloud-anime-shorts-pipeline` to run the existing daily pipeline without GitHub Actions compute. The notebook bootstrap loads Kaggle Secrets, clones `Akash2953/cloud-anime-shorts-factory`, and runs `kaggle/pipeline.py`.

The runner installs the Python requirements and missing FFmpeg/font packages, runs the offline test suite, executes `python main.py`, and pushes only `state.json` and `data/used_theories.json` after a successful run. The existing same-day duplicate guard remains in `factory.py`.

**Do not enable scheduling until an external single-run lock and upload-recovery procedure are configured.** Kaggle can run concurrent batch sessions, and a failed state write or push can otherwise allow another upload. The runner does not provide distributed locking or durable recovery.

Minimum safeguard: use a scheduler or external lock so only one notebook session is active at a time. If an upload succeeds but the state push fails, manually record that video in `state.json`, push the recovery commit, and only then rerun the pipeline.

## Kaggle Secrets

Add these under Kaggle notebook **Settings → Secrets** with the exact names below. Values stay in Kaggle Secrets and must not be pasted into git, notebook outputs, logs, or chat.

- Required by the runner: `GITHUB_PAT` (repository read/write access), `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN`.
- Provider credentials: `ANTIGRAVITY_REFRESH_TOKEN`, `ANTIGRAVITY_OAUTH_CLIENT_ID`, `ANTIGRAVITY_OAUTH_CLIENT_SECRET`, `ANTIGRAVITY_PROJECT_ID`, `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `CFAI_TOKEN`, `CF_API_TOKEN`, `CF_ACCOUNT_ID`, `SILICONFLOW_API_KEY`, `IMAGE_API_KEY`, and `AGNES_API_KEY`. Each provider is optional individually because the existing pipeline has fallbacks; a production run needs working text, image, and narration configuration. Antigravity uses the consumer CLI headers and falls back to NVIDIA NIM (when `NIM_ENABLED=true`, default) if every configured Antigravity text model fails.
- Model and pipeline configuration overrides: `ANTIGRAVITY_ENABLED`, `NIM_ENABLED`, `ANTIGRAVITY_TEXT_MODEL` (comma-separated, default `gemini-helium-high,gemini-4-hydrogen-sonar`), `ANTIGRAVITY_IMAGE_MODEL`, `ANTIGRAVITY_IMAGE_FALLBACK_MODEL`, `ANTIGRAVITY_IMAGE_MODELS`, `OPENROUTER_MODELS`, `GEMINI_IMAGE_MODEL`, `CF_IMAGE_MODEL`, `CF_HERO_IMAGE_MODEL`, `IMAGE_API_BASE`, `IMAGE_API_MODEL`, `AGNES_TEXT_MODEL`, `AGNES_IMAGE_MODEL`, `TTS_BACKEND`, `KOKORO_VOICE`, `SHOTS_PER_SHORT`, `PLAN_CANDIDATES`, `PUBLISH_PRIVACY`, `REDDIT_THEORY_FETCH`, `REDDIT_SUBREDDITS`, `USED_THEORIES_PATH`, and `IMAGE_CACHE_DIR`.
- Optional renderer override: `JP_FONT_PATH`.

`CFA_REPO_URL` can be set as a notebook environment variable to override the clone URL; it is not a provider secret. Existing environment values take precedence over Kaggle Secrets, and missing optional secrets are ignored.

## Schedule and first run

1. Commit and push the repository runner files to the branch used by `CFA_REPO_URL` (or merge them to the default branch); the bootstrap clones that remote.
2. Create or import the private notebook using `kernel-metadata.json`, then add the secrets above.
3. From the repository root, push the runner with `kaggle kernels push -p kaggle` after authenticating the Kaggle CLI.
4. Configure the external single-run lock and upload-recovery procedure described above.
5. After that safeguard is in place, open the notebook in Kaggle and use **Settings → Schedule a notebook to run**. Kaggle supports daily, weekly, or monthly frequency, not an exact cron time; the old cron was `0 12 * * *` (12:00 UTC). Verify the actual run time in Kaggle's Active Events.
6. Run the notebook manually once and verify the YouTube upload and state commit before relying on the schedule.

## Known limitations

- The runner does not serialize concurrent runs or durably recover uploads whose state push failed; use the safeguard above.
- It deletes `/kaggle/working/repo` before each run, so `models/` and `build/` do not persist between sessions.
- A custom `USED_THEORIES_PATH` is not committed; keep the runner at the default `data/used_theories.json`.

`bootstrap.ipynb` is a clean mirror of `bootstrap.py`; the runner tests check that they stay identical. Push-time injected credentials live only in the private kernel version, so direct pushes can overwrite them with empty values unless the values are also stored in Kaggle Secrets.

See the [migration design](../docs/superpowers/specs/2026-12-23-kaggle-pipeline-design.md) and [implementation plan](../docs/superpowers/plans/2026-12-23-kaggle-pipeline-plan.md).
