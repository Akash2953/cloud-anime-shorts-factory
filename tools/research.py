#!/usr/bin/env python3
# Based on Jakeschincariol/youtube-agent-skill yt-viral/swipe.py ranking (MIT, LICENSE-mit.txt);
# dissection via JuneYaooo/rea-video CLI (separate optional install, see below).
"""research.py - competitor research stage: yt-viral ranking -> download -> rea-video dissection -> seeds.

    python3 tools/research.py --channels data/channels.json [--top 3] [--min 2.0] [--vlm]
    python3 tools/research.py --files ref1.mp4 ref2.mp4        # dissect local files only
    python3 tools/research.py --urls https://youtube.com/shorts/...  # download + dissect given URLs

channels.json: [{"name": "AniPunch", "url": "https://www.youtube.com/@AniPunch"}, ...]

Optional external tools (NOT in requirements.txt; this stays a manual research tool like
swipe.py/retention.py): `pip install yt-dlp` and rea-video (`pip install "rea-video[ocr]
@ git+https://github.com/JuneYaooo/rea-video"`). With --vlm, rea-video uses GEMINI_API_KEY
from the environment; without it, run `rea-video review <dir>` afterwards with a vision
agent for per-shot narrative labels.

Cookies: public videos/metadata normally need NO cookies. Pass --cookies FILE or
--cookies-from-browser chrome only if yt-dlp hits bot/age-gate blocks (or set
YTDLP_COOKIES). Never commit a cookies file.

Output: data/research_seeds.json (ranked winners + extracted timing/style seeds + guidance),
consumed by factory.plan_story() like THEORY_SPEC. Downloaded videos and dissection outputs
live under data/research/ (gitignored) and are for ANALYSIS ONLY — never reuse the footage.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    FORMULAS = json.loads((ROOT / "hooks.json").read_text(encoding="utf-8"))["hooks"]
except Exception:  # noqa: BLE001 — ranking still works without formula labels
    FORMULAS = []


def classify(title: str) -> str:
    scored = []
    for f in FORMULAS:
        n = sum(1 for p in f["match"] if re.search(p, title or "", re.I))
        if n:
            scored.append((n, f["name"]))
    scored.sort(reverse=True)
    return scored[0][1] if scored else "Unclassified"


def rank_videos(rows: list[dict], min_multiple: float = 2.0) -> tuple[list[dict], list[tuple[str, int]]]:
    """yt-viral rule: multiple over each channel's own median; <4 videos/channel is skipped."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r.get("channel", "?"), []).append(r)
    out, thin = [], []
    for ch, vids in by.items():
        views = [float(v.get("views", 0) or 0) for v in vids]
        med = statistics.median(views) if views else 0
        if len(vids) < 4:
            thin.append((ch, len(vids)))
            continue
        for v in vids:
            m = float(v.get("views", 0) or 0) / med if med else 0
            if m >= min_multiple:
                out.append({"channel": ch, "title": v.get("title", ""), "views": int(v.get("views", 0) or 0),
                            "median": int(med), "multiple": round(m, 2),
                            "formula": classify(v.get("title", "")), "url": v.get("url", ""),
                            "duration": v.get("duration")})
    out.sort(key=lambda r: -r["multiple"])
    return out, thin


def cookie_args(cookies: str | None = None, cookies_from_browser: str | None = None, env=None) -> list[str]:
    """yt-dlp cookie passthrough; browser wins over file wins over $YTDLP_COOKIES. Default: none."""
    env = os.environ if env is None else env
    if cookies_from_browser:
        return ["--cookies-from-browser", cookies_from_browser]
    path = cookies or env.get("YTDLP_COOKIES", "")
    return ["--cookies", path] if path else []


def rows_from_yt_dlp(data: dict, channel: str = "") -> list[dict]:
    """Flat-playlist JSON -> swipe rows (pure; testable without yt-dlp)."""
    rows = []
    for e in data.get("entries") or []:
        if not isinstance(e, dict) or not e.get("id"):
            continue
        rows.append({"channel": e.get("channel") or e.get("uploader") or channel,
                     "title": e.get("title", ""), "views": int(e.get("view_count") or 0),
                     "url": f"https://www.youtube.com/watch?v={e['id']}",
                     "duration": e.get("duration")})
    return rows


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def collect_channel(url: str, name: str = "", cookies: list[str] | None = None) -> list[dict]:
    # yt-dlp tab support varies by channel (some error on /videos or /shorts, bare channel
    # URLs can return 0 entries): try given URL, /videos, /shorts; first non-empty wins.
    base = url.rstrip("/")
    tabs = [f"{base}/{tab}" for tab in ("videos", "shorts")
            if re.search(r"youtube\.com/(?:@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)$", base)]
    variants = tabs + [base]  # tabs first: bare channel roots can return pseudo-entries, not videos
    last_err = ""
    for cand in variants:
        r = _run(["yt-dlp", "--flat-playlist", "-J", "--no-warnings", *(cookies or []), cand])
        if r.returncode != 0:
            last_err = r.stderr[-300:]
            continue
        rows = rows_from_yt_dlp(json.loads(r.stdout), name)
        if rows:
            return rows
        last_err = f"no entries at {cand}"
    raise RuntimeError(f"yt-dlp collect failed for {url}: {last_err}")
    r = _run(["yt-dlp", "--flat-playlist", "-J", "--no-warnings", *(cookies or []), url])
    if r.returncode != 0:
        raise RuntimeError(f"yt-dlp collect failed for {url}: {r.stderr[-300:]}")
    return rows_from_yt_dlp(json.loads(r.stdout), name)


def download_video(url: str, out: Path, cookies: list[str] | None = None) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    r = _run(["yt-dlp", "-f", "bv*[height<=720]+ba/b[height<=720]/b", "--merge-output-format", "mp4",
              "--no-warnings", *(cookies or []), "-o", str(out), url])
    if r.returncode != 0:
        print(f"  download failed {url}: {r.stderr[-200:]}", file=sys.stderr)
        return False
    return out.exists()


def dissect(mp4: Path, out_dir: Path, vlm: bool = False) -> bool:
    exe = shutil.which("rea-video")
    if not exe:
        print("rea-video not installed: pip install \"rea-video[ocr] "
              "@ git+https://github.com/JuneYaooo/rea-video\" — skipping dissection", file=sys.stderr)
        return False
    cmd = [exe, "decompose", str(mp4), "-o", str(out_dir), "--lang", "en"]
    if vlm:
        cmd.append("--vlm")
    r = _run(cmd)
    if r.returncode != 0:
        print(f"  rea-video failed for {mp4}: {r.stderr[-300:]}", file=sys.stderr)
        return False
    return True


def _parse_srt(path: Path) -> list[tuple[float, str]]:
    cues = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="replace")):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", block)
        lines = [ln.strip() for ln in block.splitlines() if ln.strip() and "-->" not in ln and not ln.strip().isdigit()]
        if m and lines:
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000
            cues.append((t, " ".join(lines)))
    return cues


def extract_seeds(dissect_dir: Path, meta: dict) -> dict:
    """Pull only the compact, measured fields from a rea-video package (VIDEO.md/video/*.md,
    packaging/subtitles.srt) — never the huge breakdown.json."""
    seeds = dict(meta)
    srt = dissect_dir / "packaging" / "subtitles.srt"
    if srt.exists():
        cues = _parse_srt(srt)
        if cues:
            seeds["first_cue_at"] = round(cues[0][0], 2)
            seeds["first_cue"] = cues[0][1][:120]
            seeds["cue_count"] = len(cues)
            seeds["max_cue_words"] = max(len(c.split()) for _t, c in cues)
    rhythm = dissect_dir / "video" / "rhythm.md"
    if rhythm.exists():
        text = rhythm.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"([\d.]+)\s*(?:cuts per minute|cuts/min)", text, re.I)
        if m:
            seeds["cuts_per_minute"] = float(m.group(1))
        m = re.search(r"(?:median|mean|average)[^.\n]{0,40}?([\d.]+)\s*(?:s\b|seconds)", text, re.I)
        if m:
            seeds["typical_shot_seconds"] = float(m.group(1))
    card = dissect_dir / "VIDEO.md"
    if card.exists():
        m = re.search(r"made_mix[^\n]*", card.read_text(encoding="utf-8", errors="replace"))
        if m:
            seeds["made_mix"] = m.group(0).strip()[:160]
    return seeds


def build_guidance(seeds: list[dict]) -> list[str]:
    guidance = []
    formulas = [s.get("formula") for s in seeds if s.get("formula") and s["formula"] != "Unclassified"]
    if formulas:
        top = max(set(formulas), key=formulas.count)
        guidance.append(f"Outlier titles cluster on the '{top}' formula — open Shorts in that shape, "
                        "with a verifiable canon detail, in the first 3 seconds.")
    cuts = [s["cuts_per_minute"] for s in seeds if isinstance(s.get("cuts_per_minute"), (int, float))]
    if cuts:
        guidance.append(f"Winners cut ~{statistics.median(cuts):.0f}x/min — keep beats <=4s and cut visuals on every beat.")
    first = [s["first_cue_at"] for s in seeds if isinstance(s.get("first_cue_at"), (int, float))]
    if first:
        guidance.append(f"Winners' first on-screen caption lands at ~{statistics.median(first):.1f}s — hook text visible immediately.")
    words = [s["max_cue_words"] for s in seeds if isinstance(s.get("max_cue_words"), int)]
    if words:
        guidance.append(f"Winners' captions run <= {int(statistics.median(words))} words — keep captions short, bold, boxed.")
    mixes = [s["made_mix"] for s in seeds if s.get("made_mix")]
    if mixes:
        guidance.append(f"Winner production mix ({mixes[0]}): copy structure/timing only, render with original panels.")
    return guidance


def _slug(url_or_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", url_or_name).strip("_")[:48] or "video"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="yt-viral ranking + rea-video dissection -> research seeds")
    ap.add_argument("--channels", type=Path, help="JSON list of {name,url} competitor channels")
    ap.add_argument("--urls", nargs="*", default=[], help="direct video URLs to download + dissect")
    ap.add_argument("--files", nargs="*", default=[], help="local mp4s to dissect without downloading")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--min", type=float, default=2.0, dest="min_multiple")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "research_seeds.json")
    ap.add_argument("--workdir", type=Path, default=ROOT / "data" / "research")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--no-dissect", action="store_true")
    ap.add_argument("--vlm", action="store_true", help="pass --vlm to rea-video (needs GEMINI_API_KEY/REA_VLM_*)")
    ap.add_argument("--cookies", default=None, help="yt-dlp cookies file (only if bot/age-gate blocks)")
    ap.add_argument("--cookies-from-browser", default=None)
    a = ap.parse_args(argv)
    cookies = cookie_args(a.cookies, a.cookies_from_browser)
    targets: list[tuple[Path, dict]] = []

    if a.channels:
        chans = json.loads(a.channels.read_text(encoding="utf-8"))
        rows: list[dict] = []
        for ch in chans:
            name, url = (ch.get("name", ""), ch.get("url", "")) if isinstance(ch, dict) else ("", str(ch))
            try:
                rows += collect_channel(url, name, cookies)
            except Exception as e:  # noqa: BLE001 — one dead channel must not kill the refresh
                print(f"  collect failed {url}: {e}", file=sys.stderr)
        winners, thin = rank_videos(rows, a.min_multiple)
        print(f"collected {len(rows)} videos; thin channels skipped: {thin}")
        winners = [w for w in winners if not w.get("duration") or w["duration"] <= 180]  # Shorts niche only
        for w in winners[:a.top]:
            print(f"  {w['multiple']:5.2f}x  {w['channel'][:22]:<22} {w['title'][:60]}")
            if not a.no_download:
                mp4 = a.workdir / "vendor" / f"{_slug(w['url'])}.mp4"
                if download_video(w["url"], mp4, cookies):
                    targets.append((mp4, w))
    for url in a.urls:
        meta = {"url": url, "title": "", "formula": classify(url)}
        if not a.no_download:
            mp4 = a.workdir / "vendor" / f"{_slug(url)}.mp4"
            if download_video(url, mp4, cookies):
                targets.append((mp4, meta))
    for f in a.files:
        targets.append((Path(f), {"url": str(f), "title": Path(f).stem}))

    seeds = []
    for mp4, meta in targets:
        if a.no_dissect:
            seeds.append(dict(meta))
            continue
        out_dir = a.workdir / "dissect" / mp4.stem
        if dissect(mp4, out_dir, vlm=a.vlm):
            seeds.append(extract_seeds(out_dir, meta))
            print(f"  dissected {mp4.name} -> {out_dir} "
                  "(run `rea-video review <dir>` with a vision agent for narrative labels)")
        else:
            seeds.append(dict(meta))
    payload = {"generated_at": date.today().isoformat(), "winners": seeds, "guidance": build_guidance(seeds)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {a.out}: {len(seeds)} winner(s), guidance: {payload['guidance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
