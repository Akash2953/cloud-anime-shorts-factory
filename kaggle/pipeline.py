#!/usr/bin/env python3
"""Run the existing anime-short pipeline inside the Kaggle kernel."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_FILES = ("state.json", "data/used_theories.json")
LATIN_FONT_PATHS = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)
CJK_FONT_PATHS = (
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansJP-Bold.ttf"),
)


def run(cmd: list[str], *, check: bool = True) -> int:
    print("[kaggle] " + " ".join(str(c) for c in cmd), flush=True)
    result = subprocess.run([str(c) for c in cmd], check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(str(c) for c in cmd)}")
    return result.returncode


def _fonts_available() -> bool:
    return (
        any(path.exists() for path in LATIN_FONT_PATHS)
        and any(path.exists() for path in CJK_FONT_PATHS)
    )


def setup_runtime() -> None:
    if not shutil.which("ffmpeg") or not _fonts_available():
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg", "fonts-dejavu-core", "fonts-noto-cjk"])
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


def run_pipeline() -> None:
    os.chdir(ROOT)
    run([sys.executable, "-m", "pytest", "-q"])
    run([sys.executable, "main.py"])


def commit_state() -> bool:
    os.chdir(ROOT)
    paths = [path for path in STATE_FILES if (ROOT / path).exists()]
    if not paths:
        return False
    run(["git", "add", "-f", "--", *paths])
    diff = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], check=False)
    if diff.returncode == 0:
        print("[kaggle] publication state unchanged; skipping commit", flush=True)
        return False
    if diff.returncode != 1:
        raise RuntimeError(f"git diff failed ({diff.returncode})")
    run([
        "git",
        "-c", "user.name=kaggle-bot",
        "-c", "user.email=kaggle-bot@users.noreply.github.com",
        "commit", "-m", "state: daily short published [skip ci]", "--", *paths,
    ])
    run(["git", "push"])
    return True


def main() -> int:
    os.chdir(ROOT)
    missing = [
        key for key in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")
        if not os.environ.get(key, "").strip()
    ]
    if missing:
        print("[kaggle] missing required secrets: " + ", ".join(missing), flush=True)
        return 1
    try:
        setup_runtime()
        run_pipeline()
        commit_state()
    except Exception as exc:
        print(f"[kaggle] pipeline failed: {type(exc).__name__}", flush=True)
        return 1
    print("[kaggle] pipeline complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
