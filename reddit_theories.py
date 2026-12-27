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
    _curated("megumi-mahoraga-wheel", "Why Did Mahoraga's Wheel Keep Turning?",
             "Shinjuku Showdown clue: the eight-handled dharma wheel hovering above Mahoraga's head "
             "rotates each time the shikigami adapts to a phenomenon, and against Gojo's Limitless "
             "the turns tracked its way to cutting through Infinity. Deduction: the wheel is an "
             "adaptation counter, not decoration — every turn brings it closer to a perfect counter. "
             "Visual evidence: a golden eight-handled ritual dharma wheel (a ring with eight projecting "
             "handles) floating above a towering pale humanoid in black hakama with a white sash and "
             "a forearm blade."),
    _curated("gojo-prison-realm", "Why Did Gojo Let The Prison Realm Close?",
             "Shibuya clue: the Prison Realm only seals a target who stays in range for one full "
             "minute of hesitation. Gojo had already survived the curses around him; fans read the "
             "pause as the trap's real condition — not strength, but a flicker of doubt."),
    _curated("yuta-copy-condition", "What Was Yuta's Real Copy Condition?",
             "Culling Game clue: Yuta Okkotsu uses copied techniques through Rika, and the granted "
             "techniques are treated as borrowed, not owned. Deduction: Rika must consume part of "
             "the original wielder's body or cursed object before the copy exists — the price is physical."),
    _curated("inumaki-cursed-speech", "Why Did Inumaki Stop Talking After Shibuya?",
             "Shibuya clue: Inumaki's throat is damaged and he stops using Cursed Speech freely. "
             "Deduction: every command costs his own vocal cords, so his short vocabulary was never "
             "a quirk — it was the only way to survive his own technique."),
    _curated("maki-heavenly-restriction", "Why Did Maki Survive Mai's Sacrifice?",
             "Shibuya clue: the Zenin twins are split — Mai has cursed energy, Maki has almost none. "
             "Deduction: when Mai gives her remaining life to the blade, the Heavenly Restriction "
             "transfers in full, which is why Maki wakes with a body that sees curses without eyes."),
    _curated("todo-boogie-woogie", "Why Did Todo's Boogie Woogie Change?",
             "Shinjuku clue: Todo's hand is rebuilt after the Shibuya injury and his Boogie Woogie "
             "swaps differently than before. Deduction: the swap needs a clap to mark the target; "
             "the prosthetic lets him fake the clap, turning a movement tell into a feint."),
    _curated("hakari-idle-gamble", "Why Did Hakari's Domain Need A Door?",
             "Culling Game clue: Idle Death Gamble is a pachinko-style domain with a door on its "
             "barrier. Deduction: the door is the exit condition, not decoration — Hakari wins only "
             "if the target is still trapped behind the domain's rules when the jackpot resolves."),
    _curated("higuruma-domain-judgment", "Why Did Higuruma's Domain Have No Barrier?",
             "Culling Game clue: Higuruma's domain is an open courtroom with no sealed barrier, and "
             "the executioner's sword appears only when guilt is proven. Deduction: the domain "
             "brings the law rather than the room; anyone who enters is bound by the verdict, not by walls."),
    _curated("kashimo-lightning-ct", "What Was Kashimo's Real Cursed Technique?",
             "Shinjuku clue: Kashimo's body carries an electric cursed technique built for a single "
             "fight, and he says he only cares about Sukuna. Deduction: the lightning is stored in "
             "his own flesh as a one-shot charge, which is why he never planned to survive the exchange."),
    _curated("tengen-plasma-vessel", "Why Did Tengen Need The Star Plasma Vessel?",
             "Hidden Inventory clue: Tengen needs a compatible vessel to reset the aging of his body, "
             "and the merger is a fate the strongest sorcerers guard. Deduction: the vessel is not a "
             "sacrifice for Tengen alone — the barrier around Jujutsu High depends on Tengen staying human."),
    _curated("choso-death-painting-memory", "Why Did Choso Remember Yuji As A Brother?",
             "Shibuya clue: Choso sees a memory of a shared meal with brothers he has never met, and "
             "it stops his attack on Yuji. Deduction: the Death Painting blood link carries a memory "
             "from the same cursed womb, not a vision — the family bond is literally in the blood."),
    _curated("nanami-overtime-ratio", "Why Did Nanami's Ratio Cut So Cleanly?",
             "Shibuya clue: Nanami's 7:3 technique levels a line between his blade and the target, "
             "and the weak point is always the 7:3 point of that line. Deduction: it is not a cutting "
             "power but a coordinate system — once he measures the length, the slash lands where the ratio says."),
    _curated("geto-body-swap", "Why Did Geto's Body Still Work For Kenjaku?",
             "Premise clue: Kenjaku wears Geto's body years after Geto dies, and the body still uses "
             "Geto's cursed technique. Deduction: the brain carries the technique memory, so the "
             "vessel must stay alive enough to keep the body's original technique available."),
    _curated("rika-curse-origin", "What Was Rika Before She Became A Curse?",
             "Volume 0 clue: Yuta's childhood promise turns into a Special Grade Vengeful Spirit "
             "bound to a ring. Deduction: Rika is the promise itself — she stays as long as Yuta "
             "refuses to let go, and the curse weakens when he finally accepts her death."),
    _curated("jogo-volcano-origin", "Why Did Jogo's Flame Feel Like A Natural Disaster?",
             "Premise clue: Jogo is a cursed spirit born from humanity's fear of volcanic land, and "
             "his attacks behave like eruptions rather than spells. Deduction: special grade curses "
             "are not people using techniques — they are the fears they were born from."),
    _curated("yuji-body-reject-sukuna", "Why Did Yuji's Body Fight Sukuna's Control?",
             "Shinjuku clue: Yuji can still move and speak while Sukuna holds the body, and he "
             "forces Sukuna out at the shrine. Deduction: the vessel is not a passive container; "
             "Yuji's own cursed energy resists the transfer, which is why Sukuna needs him alive, not empty."),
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


_TOPIC_STOP = set(
    "a an the in on at to of and or but was were is are be been being never not no did do does "
    "why what how who when where which that this it its his her their they them he she we you "
    "your our from by with for as into than then so if chapter chapters part episode".split())


def topic_key(title: str) -> str:
    """Normalized topic identity: ignores ids, chapter numbers, stopwords and word order so
    'Mahito Was NEVER Healing Souls In Chapter 053' matches 'Healing Souls, Mahito Was Never'."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", (title or "").lower())
              if t.isalpha() and len(t) > 1 and t not in _TOPIC_STOP]
    return " ".join(sorted(set(tokens)))


def published_topics(used_path: Path, state_path: Path | None = None) -> list[str]:
    """Published titles from the used log and state.json, deduped by topic_key, oldest first."""
    titles = [str(u.get("title") or "").strip() for u in load_used(Path(used_path))]
    if state_path and Path(state_path).exists():
        try:
            state = json.loads(Path(state_path).read_text(encoding="utf-8"))
            titles += [str(p.get("title") or "").strip() for p in state.get("published", [])]
        except Exception:  # noqa: BLE001 — corrupt state must not block planning
            pass
    seen, out = set(), []
    for t in titles:
        k = topic_key(t)
        if t and k and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def used_topics_block(used_path: Path, state_path: Path | None = None, limit: int = 20) -> str:
    """Prompt ban-list of already published topics so the planner never drifts back to them."""
    titles = published_topics(Path(used_path), state_path)[-limit:]
    if not titles:
        return ""
    joined = "; ".join(f'"{t}"' for t in titles)
    return ("\nALREADY PUBLISHED TOPICS (hard uniqueness rule — every Short must be a NEW topic; "
            f"do NOT reuse or rephrase any of these): {joined}\n")


def _used_ids(path: Path) -> set[str]:
    return {str(u.get("id")) for u in load_used(path) if u.get("id")}


def _used_keys(used_path: Path, state_path: Path | None = None) -> set[str]:
    keys = {topic_key(str(u.get("title") or "")) for u in load_used(Path(used_path))}
    if state_path and Path(state_path).exists():
        try:
            state = json.loads(Path(state_path).read_text(encoding="utf-8"))
            keys |= {topic_key(str(p.get("title") or "")) for p in state.get("published", [])}
        except Exception:  # noqa: BLE001
            pass
    keys.discard("")
    return keys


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
                  subs=None, state_path: Path | None = None) -> dict | None:
    """First unused passing theory by score; curated bank when Reddit is down/empty.
    Dedupes by id AND normalized topic (used log + published state), and never reuses a topic."""
    subs = list(subs) if subs else list(SUBREDDITS)
    used_path = Path(used_path)
    seen_ids = _used_ids(used_path)
    seen_keys = _used_keys(used_path, state_path)
    candidates: list[dict] = []
    for sub in subs:
        try:
            candidates += [p for p in fetcher(sub) if is_theory_post(p)]
        except Exception as e:  # noqa: BLE001 — 403/timeout must never block the pipeline
            log.warning("reddit r/%s unavailable (%s); curated fallback armed", sub, e)
    candidates.sort(key=lambda p: -int(p.get("score") or 0))
    for p in candidates:
        if (p.get("id") and p["id"] not in seen_ids
                and topic_key(p.get("title", "")) not in seen_keys):
            return p
    for p in CURATED_THEORIES:
        if p["id"] not in seen_ids and topic_key(p["title"]) not in seen_keys:
            return p
    log.warning("all theories used; refusing to repeat — planner must pick a fresh topic")
    return None


def theory_prompt_block(theory: dict | None) -> str:
    if not theory:
        return ""
    body = re.sub(r"\s+", " ", theory.get("selftext") or "").strip()[:1200]
    return (f"\nREDDIT THEORY SOURCE (r/{theory.get('subreddit', '?')}, id={theory.get('id', '')} — "
            f"build the Short from THIS thread, do not invent a different topic): "
            f"\"{theory.get('title', '')}\". Evidence: {body}\n"
            "Convert it into the 5-beat script: contradiction, missed canon clue, 2-step deduction, "
            "twist + 3 punchlines, debate trigger. Title: one of the 3 formulas, under 40 chars. "
            "Total script: 65-75 spoken words.")
