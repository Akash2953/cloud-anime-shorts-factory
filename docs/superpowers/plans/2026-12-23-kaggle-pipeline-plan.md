# Kaggle Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the existing anime-short render, upload, and state-update pipeline from a private Kaggle notebook instead of GitHub Actions compute.

**Architecture:** A notebook bootstrap loads Kaggle Secrets and clones the repository with an askpass Git credential. `kaggle/pipeline.py` installs the existing runtime, runs the offline tests and `python main.py`, then commits only publication-state files. The notebook mirrors `bootstrap.py` because Kaggle's script kernel has unreliable post-run conversion.

**Tech Stack:** Python 3, pytest, subprocess, Git, Kaggle Secrets, FFmpeg, existing `main.py`/`factory.py` pipeline.

**Spec:** `docs/superpowers/specs/2026-12-23-kaggle-pipeline-design.md`

## Global Constraints

- Never write secret values to source, notebook outputs, logs, git remotes, or tests.
- Use the existing pipeline; do not rewrite provider, rendering, or upload logic.
- Commit only `state.json` and `data/used_theories.json` after successful publication.
- Disable the GitHub Actions cron; retain manual dispatch only for explicit recovery.
- Mirror `bootstrap.py` exactly in `bootstrap.ipynb` and keep the notebook private.

## Review Focus

- Missing Kaggle Secrets: fail before spending on generation and print only key names.
- Existing environment values: environment values win over Kaggle Secrets.
- Credential handling: PAT never appears in askpass contents, commands, or logs.
- Failed or duplicate run: no state commit; existing same-day guard remains authoritative.
- Partial state update: upload success with failed state write remains a loud failure for recovery.
- Notebook drift: metadata selects a clean notebook whose code exactly matches `bootstrap.py`.

---

### Task 1: Kaggle bootstrap and notebook mirror

**Files:**
- Create: `kaggle/bootstrap.py`
- Create: `kaggle/bootstrap.ipynb`
- Create: `kaggle/kernel-metadata.json`
- Create: `tests/test_kaggle_runner.py`

**Interfaces:**
- Consumes: Kaggle `UserSecretsClient`, environment, `git clone`.
- Produces: `KAGGLE_KEYS`, `DEFAULT_ENV`, `_INJECTED_ENV`, `load_secrets()`, `configure_env()`, `configure_git()`, `apply_injected_env()`, `main() -> int`.

- [ ] **Step 1: Write failing tests**

Add tests for: missing secrets do not print values; existing environment wins; defaults do not override explicit values; injected values do not override environment; askpass contains no PAT; repeated `main()` survives a deleted clone; notebook JSON exactly matches `bootstrap.py`; metadata is private, internet-enabled, CPU, and points to `bootstrap.ipynb`.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_kaggle_runner.py -q`
Expected: collection/import failure because `kaggle/bootstrap.py` and metadata do not exist.

- [ ] **Step 3: Implement bootstrap**

Create `kaggle/bootstrap.py` with repository default `https://github.com/Akash2953/cloud-anime-shorts-factory.git`, override `CFA_REPO_URL`, clone destination `/kaggle/working/repo`, and askpass `/tmp/cf_kaggle_git_askpass.sh`.

`KAGGLE_KEYS` must include exactly the credentials and configuration consumed by this repository: `GITHUB_PAT`; `ANTIGRAVITY_REFRESH_TOKEN`, `ANTIGRAVITY_OAUTH_CLIENT_ID`, `ANTIGRAVITY_OAUTH_CLIENT_SECRET`, `ANTIGRAVITY_PROJECT_ID`, `ANTIGRAVITY_TEXT_MODEL`, `ANTIGRAVITY_IMAGE_MODEL`, `ANTIGRAVITY_IMAGE_FALLBACK_MODEL`, `ANTIGRAVITY_IMAGE_MODELS`; `OPENROUTER_API_KEY`, `OPENROUTER_MODELS`; `GEMINI_API_KEY`, `GEMINI_IMAGE_MODEL`; `CFAI_TOKEN`, `CF_API_TOKEN`, `CF_ACCOUNT_ID`, `CF_IMAGE_MODEL`, `CF_HERO_IMAGE_MODEL`; `SILICONFLOW_API_KEY`, `IMAGE_API_BASE`, `IMAGE_API_MODEL`, `IMAGE_API_KEY`; `AGNES_API_KEY`, `AGNES_TEXT_MODEL`, `AGNES_IMAGE_MODEL`; `TTS_BACKEND`, `KOKORO_VOICE`; `SHOTS_PER_SHORT`, `PLAN_CANDIDATES`; `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`, `PUBLISH_PRIVACY`; `REDDIT_THEORY_FETCH`, `REDDIT_SUBREDDITS`, `USED_THEORIES_PATH`, `IMAGE_CACHE_DIR`.

`load_secrets()` fills only absent/empty environment values and suppresses absent-secret errors. `configure_env()` sets only `ANTIGRAVITY_TEXT_MODEL=gemini-4-hydrogen-sonar`, `ANTIGRAVITY_IMAGE_MODEL=gemini-3.1-flash-image`, `ANTIGRAVITY_IMAGE_FALLBACK_MODEL=gemini-3.1-flash-image`, `ANTIGRAVITY_IMAGE_MODELS=gemini-nano-banana-3,gemini-3.1-flash-image`, `AGNES_TEXT_MODEL=agnes-2.5-flash`, `AGNES_IMAGE_MODEL=agnes-image-2.5-flash`, `TTS_BACKEND=kokoro`, `KOKORO_VOICE=auto`, `SHOTS_PER_SHORT=12`, `PLAN_CANDIDATES=3`, `PUBLISH_PRIVACY=public`, `REDDIT_THEORY_FETCH=1`, `IMAGE_CACHE_DIR=build/image_cache` using `setdefault`.

`configure_git()` writes a shell askpass returning `x-access-token` for username prompts and `$GITHUB_PAT` otherwise, chmod `0700`, and sets `GIT_ASKPASS` and `GIT_TERMINAL_PROMPT=0` without embedding the PAT. `main()` applies injected environment, loads secrets, applies defaults, requires nonblank `GITHUB_PAT`, clones depth 1, and runs `kaggle/pipeline.py`; it returns nonzero on missing PAT or clone failure and supports repeated calls after clone deletion.

- [ ] **Step 4: Create notebook and metadata**

Create `kernel-metadata.json` with a new private kernel id suffix `cloud-anime-shorts-pipeline`, title `Cloud Anime Shorts Pipeline`, `code_file: bootstrap.ipynb`, `kernel_type: notebook`, `enable_internet: true`, and GPU/TPU disabled. Create one clean code cell whose source exactly equals `bootstrap.py`, with no outputs and null execution count.

- [ ] **Step 5: Verify**

Run: `python -m pytest tests/test_kaggle_runner.py -q`
Expected: all Task 1 tests pass.

### Task 2: Kaggle pipeline runtime and publication state

**Files:**
- Create: `kaggle/pipeline.py`
- Modify: `tests/test_kaggle_runner.py`

**Interfaces:**
- Consumes: cloned repository root derived from `pipeline.py`, environment loaded by bootstrap.
- Produces: `run(cmd, check=True) -> int`, `setup_runtime()`, `run_pipeline()`, `commit_state() -> bool`, `main() -> int`.

- [ ] **Step 1: Write failing tests**

Add tests proving runtime setup installs requirements and FFmpeg/fonts only as needed; `run_pipeline()` executes `python -m pytest -q` then `python main.py`; successful changed state commits and pushes exactly those two paths; unchanged state skips commit; pipeline failure prevents state commit; required YouTube credentials missing returns 1 before runtime setup; commands never include credential values.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_kaggle_runner.py -q`
Expected: failure because `kaggle/pipeline.py` does not exist.

- [ ] **Step 3: Implement pipeline**

`setup_runtime()` checks `ffmpeg` and required fonts; when absent, uses apt-get for `ffmpeg fonts-dejavu-core fonts-noto-cjk`. It installs `requirements.txt` with the current Python. `run_pipeline()` runs the existing offline test suite and then `python main.py` from repository root. `commit_state()` stages only existing files among `state.json` and `data/used_theories.json`, skips when the staged diff is empty, commits as `kaggle-bot <kaggle-bot@users.noreply.github.com>` with message `state: daily short published [skip ci]`, and pushes. `main()` validates `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN` before setup, prints only missing key names, and propagates failures.

- [ ] **Step 4: Verify**

Run: `python -m pytest tests/test_kaggle_runner.py -q`
Expected: all runner tests pass.

### Task 3: Setup documentation and GitHub Actions cutover

**Files:**
- Create: `kaggle/README.md`
- Modify: `README.md`
- Modify: `.github/workflows/daily.yml`

**Interfaces:**
- Consumes: completed Kaggle runner and existing daily workflow environment list.
- Produces: operator setup steps and a non-production GitHub workflow.

- [ ] **Step 1: Document Kaggle setup**

Create `kaggle/README.md` with the private notebook name, clone flow, exact secret names from `KAGGLE_KEYS`, optional versus required behavior, UI scheduling instructions, `kaggle kernels push -p kaggle`, and the warning that direct pushes can overwrite injected private-kernel credentials. Link the design spec. Add a short link from the main `README.md` Run section.

- [ ] **Step 2: Disable GitHub production scheduling**

In `.github/workflows/daily.yml`, remove the `schedule` trigger and reduce the workflow to tests plus an explicitly named manual recovery path. Do not leave a second automatic uploader active. Preserve the existing environment mappings for manual recovery.

- [ ] **Step 3: Verify**

Run: `python -m pytest tests/test_kaggle_runner.py -q` and `python -m pytest -q`.
Expected: all tests pass. Parse the workflow YAML and confirm no `schedule` key exists.

### Task 4: Final verification and handoff

**Files:**
- Review all created and modified files.

- [ ] **Step 1: Run full verification**

Run `python -m pytest -q`, Python compile checks for new runner files, JSON parsing for notebook/metadata, and YAML parsing for the workflow. Inspect the diff for secrets, debug output, unintended files, and unsafe credential handling.

- [ ] **Step 2: Obtain code review**

Request a fresh code review of the complete diff and address any findings before handoff.

- [ ] **Step 3: Operator handoff**

Report that repository code is ready, but Kaggle notebook creation, secret entry, UI scheduling, and the first live upload remain operator actions. Do not claim the migration is live until those actions and a successful manual run are verified.
