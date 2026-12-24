#!/usr/bin/env python3
"""Kaggle entrypoint: load secrets, clone this repo, and run the daily pipeline."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = os.environ.get("CFA_REPO_URL", "https://github.com/Akash2953/cloud-anime-shorts-factory.git")
REPO_DIR = Path("/kaggle/working/repo")
ASKPASS_PATH = Path("/tmp/cf_kaggle_git_askpass.sh")

KAGGLE_KEYS = (
    "GITHUB_PAT",
    "ANTIGRAVITY_REFRESH_TOKEN",
    "ANTIGRAVITY_OAUTH_CLIENT_ID",
    "ANTIGRAVITY_OAUTH_CLIENT_SECRET",
    "ANTIGRAVITY_PROJECT_ID",
    "NVIDIA_API_KEY",
    "ANTIGRAVITY_ENABLED",
    "NIM_ENABLED",
    "ANTIGRAVITY_TEXT_MODEL",
    "ANTIGRAVITY_IMAGE_MODEL",
    "ANTIGRAVITY_IMAGE_FALLBACK_MODEL",
    "ANTIGRAVITY_IMAGE_MODELS",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODELS",
    "GEMINI_API_KEY",
    "GEMINI_IMAGE_MODEL",
    "CFAI_TOKEN",
    "CF_API_TOKEN",
    "CF_ACCOUNT_ID",
    "CF_IMAGE_MODEL",
    "CF_HERO_IMAGE_MODEL",
    "SILICONFLOW_API_KEY",
    "IMAGE_API_BASE",
    "IMAGE_API_MODEL",
    "IMAGE_API_KEY",
    "AGNES_API_KEY",
    "AGNES_TEXT_MODEL",
    "AGNES_IMAGE_MODEL",
    "TTS_BACKEND",
    "KOKORO_VOICE",
    "JP_FONT_PATH",
    "SHOTS_PER_SHORT",
    "PLAN_CANDIDATES",
    "YOUTUBE_CLIENT_ID",
    "YOUTUBE_CLIENT_SECRET",
    "YOUTUBE_REFRESH_TOKEN",
    "PUBLISH_PRIVACY",
    "REDDIT_THEORY_FETCH",
    "REDDIT_SUBREDDITS",
    "USED_THEORIES_PATH",
    "IMAGE_CACHE_DIR",
)

DEFAULT_ENV = {
    "ANTIGRAVITY_ENABLED": "true",
    "NIM_ENABLED": "true",
    "ANTIGRAVITY_TEXT_MODEL": "gemini-helium-high,gemini-4-hydrogen-sonar",
    "ANTIGRAVITY_IMAGE_MODEL": "gemini-3.1-flash-image",
    "ANTIGRAVITY_IMAGE_FALLBACK_MODEL": "gemini-3.1-flash-image",
    "ANTIGRAVITY_IMAGE_MODELS": "gemini-nano-banana-3,gemini-3.1-flash-image",
    "GEMINI_IMAGE_MODEL": "gemini-3.1-flash-image",
    "CF_IMAGE_MODEL": "@cf/black-forest-labs/flux-2-klein-4b",
    "CF_HERO_IMAGE_MODEL": "@cf/black-forest-labs/flux-2-dev",
    "IMAGE_API_BASE": "https://api.siliconflow.cn/v1",
    "IMAGE_API_MODEL": "Kwai-Kolors/Kolors",
    "AGNES_TEXT_MODEL": "agnes-2.5-flash",
    "AGNES_IMAGE_MODEL": "agnes-image-2.5-flash",
    "TTS_BACKEND": "kokoro",
    "KOKORO_VOICE": "auto",
    "SHOTS_PER_SHORT": "12",
    "PLAN_CANDIDATES": "3",
    "PUBLISH_PRIVACY": "public",
    "REDDIT_THEORY_FETCH": "1",
    "IMAGE_CACHE_DIR": "build/image_cache",
}
_INJECTED_ENV: dict[str, str] = {}


def load_secrets() -> None:
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        return
    for name in KAGGLE_KEYS:
        if os.environ.get(name):
            continue
        try:
            value = client.get_secret(name)
        except Exception:
            continue
        if not value:
            continue
        value = str(value).lstrip("\ufeff").strip()
        if value:
            os.environ[name] = value


def configure_env() -> None:
    for key, value in DEFAULT_ENV.items():
        os.environ.setdefault(key, value)


def configure_git() -> None:
    ASKPASS_PATH.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  *[Uu]sername*) printf "%s\\n" "x-access-token" ;;\n'
        '  *) printf "%s\\n" "$GITHUB_PAT" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    ASKPASS_PATH.chmod(0o700)
    os.environ["GIT_ASKPASS"] = str(ASKPASS_PATH)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"


def apply_injected_env() -> None:
    for key, value in _INJECTED_ENV.items():
        value = str(value).lstrip("\ufeff").strip() if value else ""
        if value and not os.environ.get(key):
            os.environ[key] = value


def main() -> int:
    apply_injected_env()
    load_secrets()
    configure_env()
    if not os.environ.get("GITHUB_PAT", "").strip():
        print("[kaggle] missing required secret: GITHUB_PAT", flush=True)
        return 1
    configure_git()
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_DIR.parent)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    cloned = subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)],
        check=False,
    )
    if cloned.returncode != 0:
        print(f"[kaggle] git clone failed ({cloned.returncode})", flush=True)
        return cloned.returncode
    os.chdir(REPO_DIR)
    return subprocess.run([sys.executable, "kaggle/pipeline.py"], check=False).returncode


if __name__ == "__main__":
    status = main()
    if status:
        raise SystemExit(status)
