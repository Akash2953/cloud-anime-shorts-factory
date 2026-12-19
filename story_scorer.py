"""Deterministic local story scorer — no LLM, no network.

Scores a planned script (title + narration beats) on 5 dimensions, 0-100 each,
with weakest-link weighting: overall = 0.6*mean + 0.4*min, so one dead metric
cannot hide behind four good ones. Pure text statistics; same input, same score.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

# Hook formulas vendored from Jakeschincariol/youtube-agent-skill (MIT, hooks.json at repo root).
try:
    HOOK_FORMULAS = json.loads((Path(__file__).parent / "hooks.json").read_text(encoding="utf-8"))["hooks"]
except Exception:  # noqa: BLE001 — scorer must work without the vendored data file
    HOOK_FORMULAS = []


def classify_hook(text: str) -> str:
    """Best-matching hook formula name for text ('' if none)."""
    best, hits = "", 0
    for f in HOOK_FORMULAS:
        n = sum(1 for p in f.get("match", []) if re.search(p, text or "", re.I))
        if n > hits:
            best, hits = f.get("name", ""), n
    return best if hits else ""


# --- yt-script hookscore.py (Jakeschincariol/youtube-agent-skill, MIT): 5-property hook scoring.
# Ported faithfully; ADDRESS/STAKES bias toward viewer-addressed creator hooks, so in _hook()
# below it is an advisory panel (note + small penalty only for very low verdicts), not the score.
_HS_FILLER = {"basically", "actually", "literally", "just", "really", "very", "so", "kind",
              "sort", "like", "guys", "hey", "welcome", "today", "video", "subscribe", "channel"}
_HS_VAGUE = {"amazing", "incredible", "insane", "crazy", "huge", "massive", "game", "changer",
             "secret", "powerful", "ultimate", "best", "revolutionary", "mind", "blowing", "unbelievable"}
_HS_CONCRETE = re.compile(r"\b(\d[\d,.]*\s?(%|k|m|x|s|m|h)?|\$\d|\d+\s?(second|minute|hour|day|week|month|year)s?)\b", re.I)
_HS_YOU = re.compile(r"\b(you|your|you're|youre|yourself)\b", re.I)
_HS_STAKE = re.compile(r"\b(lose|lost|wasting|waste|quit|fail|broke|cost|risk|before|stop|never|die|dying|dead)\b", re.I)
_HS_CURIOSITY = re.compile(r"\b(why|how|what|which|until|before|but|nobody|almost|except|reason|actually)\b", re.I)


def _hs_words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9'%$.]+", (t or "").lower())


def hook_score(text: str) -> dict:
    """Upstream yt-script hookscore: SPECIFICITY/ADDRESS/STAKES/CURIOSITY/BREVITY, verdict =
    0.6*mean + 0.4*weakest. Returns {properties, verdict, band, formula, weakest}."""
    t = text or ""
    w = _hs_words(t)
    specificity = 0 if not w else max(0, min(100, 34 + len(_HS_CONCRETE.findall(t)) * 22
                                    - sum(1 for x in w if x in _HS_VAGUE) * 16
                                    - sum(1 for x in w if x in _HS_FILLER) * 5
                                    + min(18, 6 * sum(1 for x in t.split()[1:] if x[:1].isupper()))))
    address = max(0, min(100, 26 + len(_HS_YOU.findall(t)) * 20
                         + (30 if _HS_YOU.search(" ".join(t.split()[:6])) else 0)))
    stakes = max(0, min(100, 22 + len(_HS_STAKE.findall(t)) * 26
                        + (14 if _HS_CONCRETE.search(t) else 0)))
    curiosity = max(0, min(100, 24 + len(_HS_CURIOSITY.findall(t)) * 17
                           + (18 if t.strip().endswith("?") else 0)
                           + (-18 if re.search(r"\b(because|so that|which means)\b", t, re.I) else 0)))
    n = len(w)
    brevity = 0 if n == 0 else 100 if 9 <= n <= 24 else max(30, 100 - (9 - n) * 11) if n < 9 else max(10, 100 - (n - 24) * 7)
    parts = {"SPECIFICITY": specificity, "ADDRESS": address, "STAKES": stakes,
             "CURIOSITY": curiosity, "BREVITY": brevity}
    vals = list(parts.values())
    verdict = round(0.6 * (sum(vals) / len(vals)) + 0.4 * min(vals))
    return {"properties": parts, "verdict": verdict,
            "band": "STRONG" if verdict >= 72 else "WORKABLE" if verdict >= 55 else "WEAK",
            "formula": classify_hook(t), "weakest": min(parts, key=parts.get)}

WPM = 165                      # measured narrator pace (~2.75 words/sec)
WORDS_PER_SEC = WPM / 60
TARGET_SECONDS = (36.0, 48.0)  # theory band 95-115 words spoken (~35-42s) + inter-beat pauses
TARGET_BEATS = (9, 12)
MAX_BEAT_SECONDS = 5.8         # ~16 words/beat (prevents mid-clause truncation)

STOP = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
        "with", "was", "were", "is", "are", "it", "its", "she", "he", "her", "his",
        "they", "them", "that", "this", "had", "has", "have", "been", "would",
        "could", "when", "then", "than", "into", "from", "over", "under"}

TENSION = {"never", "no", "not", "gone", "missing", "stolen", "wrong", "strange",
           "lied", "lying", "betrayed", "broke", "broken", "locked", "vanished",
           "disappeared", "dead", "killed", "price", "sold", "debt", "cursed",
           "haunted", "watching", "followed", "scream", "screamed", "blood",
           "burned", "burning", "fallen", "lost", "trapped", "impossible"}

GREETINGS = ("today", "in this video", "stop scrolling", "welcome", "hey guys",
             "hello everyone", "let me tell you", "in this story", "once upon a time")

SLOP = ("little did", "what happened next", "will shock you", "mind-blowing",
        "game-changer", "game changer", "delve", "furthermore", "moreover",
        "in conclusion", "it is important to note", "in today's fast-paced",
        "in a world", "unbelievable", "jaw-dropping",
        "step one", "step two", "examine the", "notice how")  # essay-outline filler (audit fix)

CLICHES = ("impossible truth", "something moving", "a presence", "unspeakable",
           "dark secret", "chilling truth", "haunting presence", "something lurks",
           "not what it seems", "nothing could prepare", "unspeakable horror")

CLICKBAIT = {"insane", "ultimate", "secret", "shocking", "unbelievable",
             "mind-blowing", "jaw-dropping", "outrageous", "incredible"}

TITLE_VAGUE = {"amazing", "crazy", "huge", "massive", "best", "powerful", "revolutionary",
               "epic", "perfect", "complete", "everything"}  # yt-package/title.py VAGUE (minus CLICKBAIT overlap)


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text or "")


def _lower_words(text: str) -> list[str]:
    return [w.lower() for w in _words(text)]


def _content_words(text: str) -> set[str]:
    return {w for w in _lower_words(text) if len(w) >= 4 and w not in STOP}


def _sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"[.!?]+", text or "") if s.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


def _clamp(score: float) -> int:
    return max(0, min(100, round(score)))


def beat_seconds(beat: str) -> float:
    return len(_words(beat)) / WORDS_PER_SEC


# ---------------------------------------------------------------- dimensions
def _hook(title: str, beats: list[str]) -> tuple[int, str, str]:
    if not beats:
        return 0, "no beats", "write a spoken script with beats"
    b1 = beats[0]
    w = _lower_words(b1)
    score, notes, hints = 100.0, [], []
    if len(w) < 5:
        score -= (5 - len(w)) * 8; notes.append(f"beat 1 only {len(w)} words"); hints.append("make beat 1 5-11 words")
    elif len(w) > 11:
        score -= (len(w) - 11) * 12; notes.append(f"beat 1 is {len(w)} words (max ~11 / 3s)")
        hints.append("cut beat 1 to 5-11 words so the hook lands in the first 3 seconds")
    if not (set(w[:8]) & TENSION) and not any(ch.isdigit() for ch in b1):
        score -= 25; notes.append("no tension/anomaly word in the first 8 words"); hints.append("put a tension word (never, gone, sold, locked...) in the first 8 words")
    if not (_content_words(title) & _content_words(b1)):
        score -= 20; notes.append("beat 1 does not confirm the title subject"); hints.append("name the title's subject in beat 1")
    low = b1.lower()
    for g in GREETINGS:
        if g in low:
            score -= 30; notes.append(f"beat 1 opens with a greeting/preamble ({g!r})"); hints.append("delete the greeting; open mid-action on the stake")
            break
    formula = classify_hook(" ".join(beats[:3]))  # first ~15s, as upstream hookscore measures
    if HOOK_FORMULAS and not formula:
        score -= 10; notes.append("no recognizable hook formula in the first 3 beats (reads as summary)")
        hints.append("open with a hook formula: The Warning, The Statistic, The Mistake, The Question, The Clock")
    elif formula:
        notes.append(f"formula: {formula}")
    hs = hook_score(b1)  # yt-script hookscore panel (advisory: story hooks are 3rd-person lore)
    notes.append(f"hookscore {hs['verdict']} {hs['band']} (weakest {hs['weakest']})")
    if hs["verdict"] < 40:
        score -= 10
    return _clamp(score), "; ".join(notes) or "hook lands in the first 3s", hints[0] if hints else "keep beat 1 short, tense, title-confirming"


def _pacing(beats: list[str]) -> tuple[int, str, str]:
    if not beats:
        return 0, "no beats", "write a spoken script with beats"
    score, notes, hints = 100.0, [], []
    total_s = sum(beat_seconds(b) for b in beats)
    lo, hi = TARGET_SECONDS
    if total_s < lo:
        score -= (lo - total_s) * 2; notes.append(f"runtime ~{total_s:.0f}s is under the {lo:.0f}-{hi:.0f}s band"); hints.append(f"add ~{round((lo-total_s)*WORDS_PER_SEC)} words to reach {lo:.0f}s")
    elif total_s > hi:
        score -= (total_s - hi) * 2; notes.append(f"runtime ~{total_s:.0f}s is over the {lo:.0f}-{hi:.0f}s band"); hints.append(f"cut ~{round((total_s-hi)*WORDS_PER_SEC)} words to land at {lo:.0f}-{hi:.0f}s")
    if not (TARGET_BEATS[0] <= len(beats) <= TARGET_BEATS[1]):
        score -= 15; notes.append(f"{len(beats)} beats (target {TARGET_BEATS[0]}-{TARGET_BEATS[1]})"); hints.append(f"use {TARGET_BEATS[0]}-{TARGET_BEATS[1]} beats")
    long_beats = [i + 1 for i, b in enumerate(beats) if beat_seconds(b) > MAX_BEAT_SECONDS]
    if long_beats:
        score -= min(32, 8 * len(long_beats))
        notes.append(f"beat(s) {','.join(map(str, long_beats))} exceed {MAX_BEAT_SECONDS}s spoken")
        hints.append("split beats over 5.8s (~16 words) into shorter complete sentences")
    if not (_content_words(beats[0]) & _content_words(beats[-1])):
        score -= 15; notes.append("final beat shares no content word with beat 1 (no replay loop)"); hints.append("echo a beat-1 content word in the final beat to close the loop")
    filler = []
    for i, b in enumerate(beats):
        if len(_words(b)) <= 2:
            neigh = _content_words(beats[i - 1]) if i > 0 else set()
            neigh |= _content_words(beats[i + 1]) if i + 1 < len(beats) else set()
            if not (_content_words(b) & neigh):
                filler.append(i + 1)
    filler_hint = ""
    if filler:
        score -= min(30, 12 * len(filler))
        notes.append(f"disconnected filler beat(s) {','.join(map(str, filler))} (<=2 words, no story link)")
        filler_hint = "replace filler fragments with real story beats that cause the next beat"
        hints.append(filler_hint)
    return _clamp(score), "; ".join(notes) or "runtime and beat lengths in band, loop closes", filler_hint or (hints[0] if hints else "keep runtime 36-48s and beats under 5.8s")


def _burstiness(beats: list[str]) -> tuple[int, str, str]:
    lengths = [len(_words(s)) for b in beats for s in _sentences(b)]
    lengths = [n for n in lengths if n]
    if len(lengths) < 2:
        return 0, "fewer than 2 sentences to measure", "vary sentence lengths: 3-6 word punches mixed with 10-14 word beats"
    mean = statistics.mean(lengths)
    cv = (statistics.pstdev(lengths) / mean) if mean else 0.0
    score = 0.0 if cv <= 0.22 else 100.0 if cv >= 0.55 else (cv - 0.22) / 0.33 * 100
    notes = [f"sentence-length CV {cv:.2f} (sentences {min(lengths)}-{max(lengths)} words)"]
    hints = []
    if cv < 0.55:
        hints.append("vary sentence lengths: punch with 3-6 word sentences between 10-14 word story beats")
    text = " ".join(beats)
    dashes = text.count("—") + text.count("...")
    if dashes:
        score -= min(30, 10 * dashes); notes.append(f"{dashes} em-dash/ellipsis occurrence(s)"); hints.append("replace em dashes with full stops")
    low = text.lower()
    hits = [p for p in SLOP if p in low]
    if hits:
        score -= min(30, 10 * len(hits)); notes.append(f"AI-slop phrase(s): {', '.join(hits)}"); hints.append("cut stock phrases (" + hits[0] + ") and write plain spoken lines")
    contractions = len(re.findall(r"\w+'(?:t|re|ve|ll|d|s|m)\b", low))
    notes.append(f"{contractions} contraction(s)")
    if contractions == 0:
        score -= 20
        hints.insert(0, "use natural contractions (don't, can't, didn't, couldn't) at least 2-3 times so narration sounds spoken")
    elif contractions == 1:
        score -= 10
        hints.append("add 1-2 more natural contractions (don't, can't, didn't)")
    return _clamp(score), "; ".join(notes), hints[0] if hints else "keep the mix of punches and longer beats"


def _specificity(beats: list[str]) -> tuple[int, str, str]:
    text = " ".join(beats)
    total = max(1, len(_words(text)))
    markers = 0
    for beat in beats:
        for sent in _sentences(beat):
            toks = _words(sent)
            for i, tok in enumerate(toks):
                if any(c.isdigit() for c in tok):
                    markers += 1
                elif i > 0 and tok[:1].isupper() and tok.lower() not in STOP:
                    markers += 1  # proper name / named place mid-sentence
    per100 = markers * 100 / total
    score = min(100.0, per100 / 4 * 100)
    notes = [f"{markers} concrete marker(s) = {per100:.1f}/100 words (target >= 4)"]
    hints = []
    if per100 < 4:
        hints.append("name concrete things: numbers, a person's name, a named place/object in most beats")
    low = text.lower()
    hits = [c for c in CLICHES if c in low]
    if hits:
        score -= min(40, 8 * len(hits)); notes.append(f"vague cliché(s): {', '.join(hits)}"); hints.append("replace clichés (" + hits[0] + ") with one concrete sensory detail")
    return _clamp(score), "; ".join(notes), hints[0] if hints else "keep naming numbers, names and objects"


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[len(b)]


_DANGLING_END = {
    "the", "a", "an", "of", "to", "for", "with", "in", "on", "at", "by", "from", "into",
    "and", "but", "or", "nor", "every", "each", "some", "any", "previous", "absolute",
    "their", "his", "her", "its", "my", "your", "our", "that", "this", "these", "those",
    "very", "most", "such", "another", "other", "whether", "because", "although", "while",
}


def clean_text_issues(title: str, beats: list[str]) -> list[str]:
    """Deterministic spell/clean-text check: duplicate words, triple letters,
    dangling mid-clause truncations, malformed punctuation, and proper names spelled two ways."""
    issues: list[str] = []
    all_text = [title or ""] + list(beats or [])
    names: set[str] = set()
    for idx, text in enumerate(all_text):
        raw = str(text or "")
        if idx > 0:  # beats only
            if re.search(r"\s+[.,!?]|,\.|\.,", raw):
                issues.append(f"malformed punctuation in beat {idx}")
            toks_end = _words(raw)
            if toks_end and toks_end[-1].lower() in _DANGLING_END:
                issues.append(f"truncated/dangling beat {idx} ending on {toks_end[-1]!r}")
        words = _words(text)
        for i in range(1, len(words)):
            if words[i].lower() == words[i - 1].lower() and len(words[i]) > 2:
                issues.append(f"duplicated word {words[i]!r}")
        for w in words:
            if re.search(r"(.)\1\1", w.lower()):
                issues.append(f"triple letter in {w!r}")
        for sent in _sentences(text):
            toks = _words(sent)
            for tok in toks[1:]:  # mid-sentence capitals only (not sentence starts)
                name = tok[:-2] if tok.lower().endswith("'s") else tok
                if len(name) >= 4 and name[:1].isupper() and not name.isupper():
                    names.add(name)
    ordered = sorted(names)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a[0].lower() == b[0].lower() and a.lower() != b.lower() and _lev(a.lower(), b.lower()) <= 2:
                issues.append(f"proper name spelled two ways: {a!r} / {b!r}")
    if beats and re.match(r"^\s*you missed why\b", beats[0], re.I):
        issues.append("beat 1 uses banned template opener 'You missed why...'")
    if len(beats) >= 3:
        b0_norm = re.sub(r"[^a-z0-9 ]+", "", beats[0].lower()).split()
        bn_norm = re.sub(r"[^a-z0-9 ]+", "", beats[-1].lower()).split()
        if len(bn_norm) >= 4 and len(set(b0_norm) & set(bn_norm)) / max(1, len(set(bn_norm))) >= 0.75:
            issues.append("final beat is a redundant copy of beat 1 instead of a fresh debate trigger")
    return issues


def _packaging(title: str, beats: list[str], hook_card: str | None) -> tuple[int, str, str]:
    score, notes, hints = 100.0, [], []
    t = (title or "").strip()
    if len(t) > 60:  # theory swipe spec: titles under 60 chars
        score -= 45; notes.append(f"title is {len(t)} chars (>60)"); hints.append("shorten the title to <60 characters")
    elif len(t) > 55:
        score -= 10; notes.append(f"title is {len(t)} chars (>55)"); hints.append("shorten the title to <60 characters")
    if 40 < len(t) <= 60:  # yt-package title.py: mobile feed truncates near 40 chars (independent of desktop)
        score -= 10; notes.append(f"title is {len(t)} chars (>40 mobile feed truncates)"); hints.append("front-load the subject inside 40 characters for mobile")
    caps = [w for w in _words(t) if len(w) > 1 and w.isupper()]
    if len(caps) > 2:
        score -= 10 * (len(caps) - 2); notes.append(f"{len(caps)} ALL-CAPS title words"); hints.append("use at most 2 ALL-CAPS words in the title")
    bad = [w for w in _lower_words(t) if w in CLICKBAIT]
    if bad:
        score -= 15 * len(bad); notes.append(f"clickbait word(s) in title: {', '.join(bad)}"); hints.append("drop clickbait words (" + bad[0] + ") from the title")
    vague = sorted({w for w in _lower_words(t) if w in TITLE_VAGUE and w not in CLICKBAIT})  # yt-package title.py
    if vague:
        score -= 10 * len(vague); notes.append(f"vague word(s) in title: {', '.join(vague)}"); hints.append("swap vague words (" + vague[0] + ") for a number, name or date")
    card = hook_card if hook_card is not None else " ".join(_words(beats[0])[:4]) if beats else ""
    card_words = _words(card)
    if not (2 <= len(card_words) <= 5):
        score -= 20; notes.append(f"frame-1 hook card is {len(card_words)} words (need 2-5)"); hints.append("make the hook card 2-5 words")
    elif len(_content_words(t) & _content_words(card)) >= 2:
        shared = sorted(_content_words(t) & _content_words(card))
        score -= 15; notes.append(f"hook card repeats title words ({', '.join(shared)}) — wasted surface")
        hints.append("hook card should say what the title does not")
    # title.py lints (upstream yt-package): concrete figure + front-loaded subject
    if not re.search(r"\d", t) and not any(w[:1].isupper() for w in _words(t)[1:]):
        score -= 10; notes.append("title has no number, date or proper name"); hints.append("add a number, date or name to the title")
    title_stop = {"the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are",
                  "with", "your", "you", "my", "i", "this", "that", "it", "how", "what", "why"}
    if _lower_words(t)[:3] and all(w in title_stop for w in _lower_words(t)[:3]):
        score -= 10; notes.append("first 3 title words are filler — subject buried"); hints.append("front-load the title subject into the first 3 words")
    issues = clean_text_issues(t, beats)
    if issues:
        score -= min(36, 12 * len(issues))
        notes.append(f"clean-text: {issues[0]}" + (f" (+{len(issues) - 1} more)" if len(issues) > 1 else ""))
        hints.append("spell-check pass: fix duplicated words and spell every proper name identically throughout")
    first_person = any(set(_lower_words(b)) & {"i", "my", "me", "we"} for b in beats)
    third_person = any(set(_lower_words(b)) & {"he", "she", "they", "his", "her"} for b in beats)
    only_first = any((set(_lower_words(b)) & {"i", "my", "me", "we"}) and not (set(_lower_words(b)) & {"he", "she", "they"}) for b in beats)
    only_third = any((set(_lower_words(b)) & {"he", "she", "they", "his", "her"}) and not (set(_lower_words(b)) & {"i", "my", "me"}) for b in beats)
    if only_first and only_third:
        score -= 25; notes.append("POV drifts between first and third person across beats"); hints.append("lock one POV (all I or all she/he) across every beat")
    return _clamp(score), "; ".join(notes) or "title fits mobile, hook card distinct, POV locked", hints[0] if hints else "keep the title short and the POV locked"


def score_plan(title: str, beats: list[str], hook_card: str | None = None) -> dict:
    beats = [b for b in (beats or []) if str(b).strip()]
    dims = {}
    for name, fn in (("HOOK", lambda: _hook(title, beats)), ("PACING", lambda: _pacing(beats)),
                     ("BURSTINESS", lambda: _burstiness(beats)), ("SPECIFICITY", lambda: _specificity(beats)),
                     ("PACKAGING", lambda: _packaging(title, beats, hook_card))):
        s, detail, fix = fn()
        dims[name] = {"score": s, "detail": detail, "fix_hint": fix}
    scores = [d["score"] for d in dims.values()]
    overall = round(0.6 * (sum(scores) / len(scores)) + 0.4 * min(scores), 1) if scores else 0.0
    weakest = min(dims, key=lambda k: dims[k]["score"]) if dims else ""
    verdict = "STRONG" if overall >= 75 else "WORKABLE" if overall >= 60 else "WEAK"
    return {"overall": overall, "verdict": verdict, "dimensions": dims, "weakest": weakest}


def score_script(plan, hook_card: str | None = None) -> dict:
    """Score a factory Plan (title + shots[].narration) or a plain dict of the same shape."""
    if isinstance(plan, dict):
        title = str(plan.get("title") or "")
        beats = [str(s.get("narration") or s.get("speech") or "") for s in plan.get("shots") or []]
        card = hook_card or str(plan.get("hook_card") or "") or None
    else:
        title = str(getattr(plan, "title", "") or "")
        beats = [str(getattr(s, "narration", "") or getattr(s, "speech", "")) for s in getattr(plan, "shots", [])]
        card = hook_card or str(getattr(plan, "hook_card", "") or "") or None
    return score_plan(title, beats, card)


def _bar(score: int, width: int = 20) -> str:
    filled = round(score / 100 * width)
    return "█" * filled + "░" * (width - filled)


def format_scorecard(result: dict, beats: list[str] | None = None) -> str:
    lines = [f"STORY SCORE {result['overall']:.1f}/100  [{result['verdict']}]  weakest: {result['weakest']}"]
    for name, d in result["dimensions"].items():
        lines.append(f"  {name:<12} {_bar(d['score'])} {d['score']:>3}  {d['detail']}")
        lines.append(f"  {'':<12} fix: {d['fix_hint']}")
    if beats:
        lines.append("  beats:")
        for i, b in enumerate(beats, 1):
            lines.append(f"    {i:>2}. {len(_words(b)):>2}w ~{beat_seconds(b):.1f}s  {b.strip()[:60]}")
    return "\n".join(lines)
