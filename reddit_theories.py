"""Reddit anime-theory source: public JSON, lore filter, dedupe log, curated fallback.

Reddit datacenter IPs often 403 the public JSON — every failure path falls back
to CURATED_THEORIES so the daily pipeline never blocks on Reddit.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path

import requests

log = logging.getLogger(__name__)

UA = "cloud-anime-shorts-factory/1.0 (reddit theory fetcher; +https://github.com/Akash2953/cloud-anime-shorts-factory)"
SUBREDDITS = ["Jujutsushi"]  # expandable: OnePiece, BlackClover, DrStone, ChainsawMan, ShingekiNoKyojin, Naruto, ...
SUBS = tuple(SUBREDDITS)  # legacy alias
MIN_SCORE = 250

_BAD = re.compile(r"\b(meme|fanart|fan art|shipping|\bship\b|tier\s*list|power\s*scal\w*|"
                  r"what\s*if|cosplay|wallpaper|edit\s+compilation)\b", re.I)
_LORE = re.compile(r"\b(theory|theories|canon|chapter|foreshadow\w*|clue|hidden|actually|"
                   r"never|explain\w*|evidence|detail|retcon|secret|true\s+(power|identity|form))\b", re.I)


def _curated(cid: str, title: str, body: str) -> dict:
    return {"id": f"curated-{cid}", "title": title, "selftext": body, "score": 0,
            "author": "curated-bank", "subreddit": "curated", "stickied": False,
            "permalink": ""}


CURATED_THEORIES = [
    _curated("sukuna-never-one", "Sukuna Was NEVER One Person",
             "Jujutsu Kaisen Chapter 1: the finger is found by the lettered cursed object, Yuji swallows it, "
             "and Sukuna speaks as if the name predates the vessel. Fan deduction: the two names in the "
             "early chapters, the split reactions, and the vessel never being introduced as one whole person "
             "suggest two identities sharing one cursed object. Evidence to cite: Chapter 1 finger, Chapter 2 "
             "heart swap, the narrator calling him by two forms."),
    _curated("gojo-six-eyes-clue", "Why Did Gojo Hide His Eyes From Chapter 1?",
             "Chapter 1-3 clue: Gojo keeps his eyes covered until the fight matters, Geto and the curses react "
             "to the blindfold itself, and the Six Eyes are treated as a targeting system, not just vision. "
             "The blindfold limits output, so removing it tells everyone the enemy just crossed a threshold."),
    _curated("kenjaku-scar", "What Was Kenjaku's Real Body Before Shibuya?",
             "Chapter 143 clue: the stitched forehead scar is never treated as a wound, and multiple hosts "
             "share the same technique through different bodies. Fans read the scar as the vessel mechanism: "
             "the body is a tool, the brain keeps the cursed technique, and every host is disposable."),
    _curated("megumi-domain", "Why Did Megumi's Domain Change In Shibuya?",
             "Shibuya arc clue: Megumi's shadows behave differently around the barrier and domain users, and "
             "his incomplete domain is described before it is shown. Deduction: the technique was always a "
             "domain-shaped shadow garden; Shibuya only forced him to name it under pressure."),
    _curated("yuji-execution", "Gojo Was NEVER Sentencing Yuji — Chapter 1 Proof",
             "Chapter 1 clue: Gojo classifies Yuji as strong enough to execute later rather than killing him "
             "on sight, and the death sentence is delayed by a specific condition. Fans argue the delay was "
             "the plan: keep the vessel alive until every finger is inside one body."),
    _curated("nobara-nail", "What Was Nobara's Real Technique Before Shibuya?",
             "Early chapters clue: the straw doll technique needs a body part link, and her hammer strikes "
             "are treated as distance attacks. Deduction: the resonance was never the nail itself; the "
             "target link is established by contact, and the doll only makes it visible."),
    _curated("toji-shadow", "Why Did Toji Bypass Every Barrier In Chapter 021?",
             "Chapter 021 clue: Toji has no cursed energy yet moves through barriers built to sense cursed "
             "energy. Fans read this as the core rule stated backwards: barriers detect energy, so a body "
             "with none is invisible to the system, not protected by it."),
    _curated("mahito-mechamaru-ch79", "Mahito Was NEVER Healing Souls",
             "Chapter 79-80 clue: Kokichi Muta (Mechamaru) made a Binding Vow with Mahito for a healthy "
             "body, and Mahito used Idle Transfiguration — which rewrites the soul's shape — not Reverse "
             "Cursed Technique, which regenerates tissue. Deduction: the flesh obeyed the rewritten soul "
             "at zero cost to Mahito, and the healed spy was then a live test subject. Kenjaku's trap: "
             "the only spy who could warn Gojo before Shibuya was removed."),
]


def is_theory_post(post: dict) -> bool:
    """High-upvote canon-contradiction lore only: no memes/fanart/shipping/tier-lists/what-ifs."""
    if not post or post.get("stickied") or int(post.get("score") or 0) < MIN_SCORE:
        return False
    text = f"{post.get('title', '')} {post.get('selftext', '')}"
    if _BAD.search(text):
        return False
    return bool(_LORE.search(post.get("title", "") + " " + post.get("selftext", "")))


def fetch_reddit(sub: str = "Jujutsushi", limit: int = 25, timeout: float = 6) -> list[dict]:
    """Public top.json for one sub. Raises on any non-200 (caller falls back)."""
    r = requests.get(f"https://www.reddit.com/r/{sub}/top.json?t=month&limit={limit}",
                     headers={"User-Agent": UA}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"reddit r/{sub} -> {r.status_code}")
    children = (((r.json() or {}).get("data") or {}).get("children") or [])
    out = []
    for c in children:
        d = (c or {}).get("data") or {}
        out.append({"id": str(d.get("id") or d.get("name") or ""), "title": str(d.get("title") or ""),
                    "selftext": str(d.get("selftext") or "")[:4000], "score": int(d.get("score") or 0),
                    "author": str(d.get("author") or ""), "subreddit": sub,
                    "stickied": bool(d.get("stickied")), "permalink": str(d.get("permalink") or "")})
    return out


def load_used(path: Path) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001 — missing/corrupt log starts empty, never blocks the run
        return []


def _used_ids(path: Path) -> set[str]:
    return {str(u.get("id")) for u in load_used(path) if u.get("id")}


def mark_used(theory: dict, path: Path) -> None:
    path = Path(path)
    used = load_used(path)
    if theory.get("id") and theory["id"] not in {u.get("id") for u in used}:
        used.append({"id": theory["id"], "title": theory.get("title", ""),
                     "subreddit": theory.get("subreddit", ""), "date": date.today().isoformat()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(used, indent=2), encoding="utf-8")
    tmp.replace(path)


def select_theory(used_path: Path = Path("data/used_theories.json"), fetcher=fetch_reddit,
                  subs=None) -> dict | None:
    """First unused passing theory by score; curated bank when Reddit is down/empty/exhausted."""
    subs = list(subs) if subs else list(SUBREDDITS)
    seen = _used_ids(Path(used_path))
    candidates: list[dict] = []
    for sub in subs:
        try:
            candidates += [p for p in fetcher(sub) if is_theory_post(p)]
        except Exception as e:  # noqa: BLE001 — 403/timeout must never block the pipeline
            log.warning("reddit r/%s unavailable (%s); curated fallback armed", sub, e)
    candidates.sort(key=lambda p: -int(p.get("score") or 0))
    for p in candidates:
        if p.get("id") and p["id"] not in seen:
            return p
    for p in CURATED_THEORIES:
        if p["id"] not in seen:
            return p
    log.warning("all theories used; reusing curated bank head as last resort")
    return CURATED_THEORIES[0] if CURATED_THEORIES else None


def theory_prompt_block(theory: dict | None) -> str:
    if not theory:
        return ""
    body = re.sub(r"\s+", " ", theory.get("selftext") or "").strip()[:1200]
    return (f"\nREDDIT THEORY SOURCE (r/{theory.get('subreddit', '?')}, id={theory.get('id', '')} — "
            f"build the Short from THIS thread, do not invent a different topic): "
            f"\"{theory.get('title', '')}\". Evidence: {body}\n"
            "Convert it into the 5-beat script: contradiction, missed canon clue, 2-step deduction, "
            "twist + 3 punchlines, debate trigger. Title: one of the 3 formulas, under 60 chars.")
