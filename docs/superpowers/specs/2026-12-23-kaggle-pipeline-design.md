# Kaggle pipeline migration design

## Intent

Move the daily anime-short render, upload, and state-update flow off GitHub Actions compute so it does not depend on GitHub Actions minutes. Preserve the existing `python main.py` pipeline and upload behavior.

## Goals

- Add a private Kaggle notebook runner that loads secrets, clones this repository, installs runtime dependencies, runs the existing pipeline, and pushes publication state.
- Migrate every environment variable and secret currently supplied by `.github/workflows/daily.yml`, including optional provider credentials.
- Keep GitHub Actions available for offline tests and explicit manual recovery; disable the daily schedule so it cannot upload automatically.

## Non-goals

- No pipeline rewrite, provider changes, new abstraction, or new application dependency beyond the Kaggle runner.
- No secret values in git, notebook outputs, logs, or documentation.
- No automated Kaggle secret upload or secret-value transfer through this session.

## Constraints

- Use the existing `opus-shorts-auto/kaggle` clone-based pattern: `bootstrap.py`, a notebook mirror, `pipeline.py`, kernel metadata, and focused tests.
- Kaggle schedules are configured in the notebook UI; GitHub Actions remains a fallback only if explicitly re-enabled.
- The runner must preserve `state.json` and `data/used_theories.json` updates and the same-day duplicate guard.
- `ffmpeg` and the Python dependencies in `requirements.txt` must be available in the Kaggle runtime.

## Approaches

1. **Clone-based Kaggle runner (selected):** the notebook clones the repository and executes `kaggle/pipeline.py`, which runs `python main.py` and commits state changes.
2. **Self-contained notebook:** embed the pipeline in the notebook. Rejected because it duplicates code and can drift from the repository.

## Decided implementation

- Add `kaggle/bootstrap.py`, `kaggle/bootstrap.ipynb`, `kaggle/pipeline.py`, `kaggle/kernel-metadata.json`, and `kaggle/README.md`.
- Add focused runner tests covering secret loading without logging values, environment defaults, git credential handling, pipeline command order, and state-file commits.
- Load `GITHUB_PAT` plus all provider, YouTube, image, TTS, and configuration keys used by the daily workflow and `factory.load_config()`.
- Use a temporary askpass script so the repository token is not embedded in clone or push URLs.
- Install `ffmpeg` and fonts when missing, install `requirements.txt`, run tests, then run `python main.py`.
- Commit and push only `state.json` and `data/used_theories.json` after a successful upload; do not commit rendered media or build artifacts.
- Disable the cron schedule in `.github/workflows/daily.yml` and retain manual dispatch only for explicit recovery, with production execution moved to Kaggle.

## Remaining builder work

- Keep Kaggle scheduling disabled until the operator configures an external single-run lock and durable upload-recovery procedure. The runner preserves the existing local same-day guard only; concurrent runs or a failed state push can otherwise permit duplicate uploads.
- Create a private Kaggle notebook named `cloud-anime-shorts-pipeline` and configure its schedule in the UI only after that safeguard is in place.
- Add the listed secrets to Kaggle **Settings → Secrets** using the existing values; never paste them into chat or git.
- Run one manual Kaggle execution and verify the YouTube upload and state commit before relying on the schedule.
