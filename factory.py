"""Cloud Anime Shorts Factory — rewrite.

One story per run: TEXT via Antigravity -> OpenRouter -> Agnes, IMAGES via Antigravity -> Agnes
(OpenRouter has no free image models)
(first working stage wins per shot/plan; per-model quota buckets mean cheap
Antigravity text calls do not consume the image bucket).
Kokoro reads, Pillow+ffmpeg render a 1080x1920 Short, YouTube uploads it.
Everything else the original had (multi-part arcs, provider fallback chains,
repair loops, music/foley/CTA/thumbnail, word-synced captions) is deleted;
see README "Deleted on purpose".
"""
from __future__ import annotations

import base64
import inspect
import io
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import time
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from story_scorer import format_scorecard, score_script

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
PAUSE_S = 0.3
W, H, FPS = 1080, 1920, 24
STYLE_SUFFIX = ("black-and-white Japanese manga art, G-pen ink: crisp tapered lines, thick contours, "
                "solid spot blacks, flat light-grey washes only, pure black ink on warm cream paper, "
                "no colour whatsoever in the artwork, vertical 9:16 composition filling the frame edge "
                "to edge, no text, no letters, no watermark, no panel borders")


# ---------------------------------------------------------------- config
def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


DEFAULT_OPENROUTER_MODELS = ("nvidia/nemotron-3-ultra-550b-a55b:free",
                             "nvidia/nemotron-3.5-super-vl:free",
                             "meta/muse-ember-1.1:free",
                             "google/gemma-4-31b-it:free")  # top free models, verified vs live catalog 2026-12-13


@dataclass(frozen=True)
class Config:
    # Provider chain secrets: Antigravity OAuth -> OpenRouter -> Agnes
    ag_refresh_token: str = ""
    ag_client_id: str = ""
    ag_client_secret: str = ""
    ag_project_id: str = ""
    ag_text_model: str = "gemini-3-flash"
    ag_image_model: str = "gemini-3.1-flash-image"
    openrouter_key: str = ""
    openrouter_models: tuple = DEFAULT_OPENROUTER_MODELS
    agnes_key: str = ""
    agnes_text_model: str = "agnes-2.5-flash"
    agnes_image_model: str = "agnes-image-2.5-flash"
    voice: str = "auto"  # auto = map from (genre, protagonist_gender); a named voice wins
    shots: int = 12
    plan_candidates: int = 3
    privacy: str = "public"
    yt_client_id: str = ""
    yt_client_secret: str = ""
    yt_refresh_token: str = ""


def load_config() -> Config:
    load_dotenv()
    g = lambda k, d="": os.environ.get(k, d).strip()  # noqa: E731
    def _int_env(key: str, default: int, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(g(key) or default)))
        except ValueError:
            log.warning("ignoring invalid %s=%r, using %d", key, g(key), default)
            return default
    privacy = g("PUBLISH_PRIVACY", "public").lower()
    if privacy not in ("public", "private", "unlisted"):
        log.warning("invalid PUBLISH_PRIVACY=%r; failing safe to private", privacy)
        privacy = "private"
    models = tuple(m.strip() for m in g("OPENROUTER_MODELS").split(",") if m.strip())
    return Config(
        openrouter_key=g("OPENROUTER_API_KEY"),
        openrouter_models=models or DEFAULT_OPENROUTER_MODELS,
        ag_refresh_token=g("ANTIGRAVITY_REFRESH_TOKEN"),
        ag_client_id=g("ANTIGRAVITY_OAUTH_CLIENT_ID"),
        ag_client_secret=g("ANTIGRAVITY_OAUTH_CLIENT_SECRET"),
        ag_project_id=g("ANTIGRAVITY_PROJECT_ID"),
        ag_text_model=g("ANTIGRAVITY_TEXT_MODEL", "gemini-3-flash") or "gemini-3-flash",
        ag_image_model=g("ANTIGRAVITY_IMAGE_MODEL", "gemini-3.1-flash-image") or "gemini-3.1-flash-image",
        agnes_key=g("AGNES_API_KEY"),
        agnes_text_model=g("AGNES_TEXT_MODEL", "agnes-2.5-flash") or "agnes-2.5-flash",
        agnes_image_model=g("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash") or "agnes-image-2.5-flash",
        voice=g("KOKORO_VOICE", "auto") or "auto",
        shots=_int_env("SHOTS_PER_SHORT", 12, 3, 20),
        plan_candidates=_int_env("PLAN_CANDIDATES", 3, 1, 5),
        privacy=privacy,
        yt_client_id=g("YOUTUBE_CLIENT_ID"), yt_client_secret=g("YOUTUBE_CLIENT_SECRET"),
        yt_refresh_token=g("YOUTUBE_REFRESH_TOKEN"),
    )


# ---------------------------------------------------------------- planning (Gemini, text)
@dataclass
class Shot:
    narration: str
    image_prompt: str
    character: bool = False


@dataclass
class Plan:
    title: str
    character: str  # one-line appearance signature, reused in every image prompt
    shots: list[Shot]
    genre: str = ""       # one of GENRE_PRESETS top-10 (preset drives color/particles/music)
    hook_card: str = ""   # 3-5 word UPPERCASE frame-1 flash card
    protagonist_gender: str = "neutral"  # male | female | neutral (drives narrator voice)


# Top-10 famous anime genres (2026 Japan survey top genres, adapted: Horror/Sci-Fi retained,
# Thriller folded into Mystery). Each maps to (spot, particles, music mood engine).
GENRE_PRESETS = {
    "Action":       {"spot": "#FF5722", "particles": "sparks", "mood": "synth"},
    "Adventure":    {"spot": "#00B894", "particles": "embers", "mood": "piano_strings"},
    "Comedy":       {"spot": "#FFC400", "particles": "sparks", "mood": "piano_strings"},
    "Drama":        {"spot": "#5B6ABF", "particles": "ash",    "mood": "piano_strings"},
    "Fantasy":      {"spot": "#2E7CF6", "alt_spot": "#E8A317", "particles": "embers", "mood": "piano_strings"},
    "Horror":       {"spot": "#DC143C", "particles": "ash",    "mood": "dark_pulse"},
    "Mystery":      {"spot": "#E8930C", "particles": "rain",   "mood": "noir_bass"},
    "Romance":      {"spot": "#FF6B9D", "particles": "embers", "mood": "piano_strings"},
    "Sci-Fi":       {"spot": "#19C2D8", "particles": "sparks", "mood": "synth"},
    "Slice of Life": {"spot": "#7FB069", "particles": "embers", "mood": "piano_strings"},
}
_GENRE_WORDS = {  # order = inference priority on multi-genre text
    "Horror": "ghost haunted blood corpse attic whispers demon curse graveyard scream bleeding".split(),
    "Mystery": "detective clue suspect evidence alibi interrogation lockedroom motive".split(),
    "Action": "battle fight warrior duel chase punch attack enemy arena combat".split(),
    "Fantasy": "dragon spell kingdom sword magic wizard elven throne enchanted potion".split(),
    "Sci-Fi": "robot spaceship android signal station orbit laser cyborg satellite mission".split(),
    "Adventure": "journey quest treasure voyage expedition map island mountain river".split(),
    "Romance": "love kiss crush blush wedding confession sweetheart beloved".split(),
    "Drama": "hospital goodbye regret tears farewell dying illness promise broken".split(),
    "Comedy": "joke prank silly laugh ridiculous comedian banana pratfall".split(),
    "Slice of Life": "neighbor bakery schoolyard afternoon porch gardening kettle neighborhood".split(),
}


def infer_genre(text: str) -> str:
    low = (text or "").lower()
    for genre, words in _GENRE_WORDS.items():
        if any(w in low for w in words):
            return genre
    return "Mystery"


# Kokoro pools (from the original audio.py): grounded/dark voices for dark genres,
# never a bright upbeat voice (af_bella) under horror/mystery.
VOICE_MAP = {
    ("Action", "male"): "am_michael", ("Action", "female"): "af_bella", ("Action", "neutral"): "af_bella",
    ("Adventure", "male"): "am_adam", ("Adventure", "female"): "af_sky", ("Adventure", "neutral"): "af_sky",
    ("Comedy", "male"): "am_michael", ("Comedy", "female"): "af_bella", ("Comedy", "neutral"): "af_bella",
    ("Drama", "male"): "bm_george", ("Drama", "female"): "af_nicole", ("Drama", "neutral"): "af_nicole",
    ("Fantasy", "male"): "am_michael", ("Fantasy", "female"): "af_bella", ("Fantasy", "neutral"): "af_bella",
    ("Horror", "male"): "am_fenrir", ("Horror", "female"): "af_nicole", ("Horror", "neutral"): "af_nicole",
    ("Mystery", "male"): "bm_george", ("Mystery", "female"): "af_sky", ("Mystery", "neutral"): "af_sky",
    ("Romance", "male"): "am_michael", ("Romance", "female"): "af_bella", ("Romance", "neutral"): "af_bella",
    ("Sci-Fi", "male"): "am_adam", ("Sci-Fi", "female"): "af_sky", ("Sci-Fi", "neutral"): "af_sky",
    ("Slice of Life", "male"): "am_michael", ("Slice of Life", "female"): "af_heart", ("Slice of Life", "neutral"): "af_heart",
}


def voice_for_plan(plan: Plan, cfg: Config) -> str:
    if cfg.voice and cfg.voice != "auto":
        return cfg.voice
    genre = genre_preset(plan.genre, plan.title)["genre"]
    gender = (plan.protagonist_gender or "neutral").lower()
    if gender not in ("male", "female", "neutral"):
        gender = "neutral"
    return VOICE_MAP.get((genre, gender), "af_heart")


def genre_preset(genre: str = "", title: str = "") -> dict:
    name = next((k for k in GENRE_PRESETS if k.lower() == (genre or "").strip().lower()), "")
    if not name:
        name = infer_genre(title)
    preset = dict(GENRE_PRESETS[name])
    alt = preset.pop("alt_spot", None)
    if alt and sum((title or "").encode()) % 2:  # Fantasy: Azure or Gold, deterministic per title
        preset["spot"] = alt
    return {"genre": name, **preset}


_NAMED_IP = re.compile(
    r"\b(sukuna|gojo|megumi|yuji|itadori|nobara|geto|kenjaku|toji|mahito|nanami|"
    r"jujutsu|byakuya|asta|anime screenshot|copyrighted|character face|face)\b",
    re.I)


def _safe_panel_prompt(prompt: str) -> str:
    """Copyright gate: drop named faces/screenshots; force symbolic G-pen panels."""
    cleaned = _NAMED_IP.sub("", prompt or "")
    # collapse extra spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (f"original B&W G-pen ink, #B91C1C crimson spot color, symbolic objects, "
            f"silhouettes, hands, eyes, diagrams, architecture, no character faces, "
            f"no anime screenshots. {cleaned}").strip()


def _derive_hook_card(beats: list) -> str:
    words = [s.narration for s in beats]
    first = (words[0].split() if words else [])[:4]
    return " ".join(first).upper().strip(".,!?")


def parse_plan(text: str) -> Plan:
    """JSON reply -> Plan. Raises ValueError on anything unusable; caller aborts the run."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    raw_shots = [s for s in data.get("shots") or [] if isinstance(s, dict)]
    shots = [Shot(str(s.get("narration", "")).strip()[:220], str(s.get("image_prompt", "")).strip()[:500],
                  s.get("character") is True)  # strict: JSON string "false" must not become a character shot
             for s in raw_shots]
    usable = [s for s in shots if s.narration and s.image_prompt and len(s.narration.split()) <= 20]
    usable = [Shot(s.narration, _safe_panel_prompt(s.image_prompt), False) for s in usable]
    if len(usable) != len(raw_shots):
        log.warning("parse_plan dropped %d/%d unusable shot(s)", len(raw_shots) - len(usable), len(raw_shots))
    shots = usable[:20]
    if len(shots) < 3:
        raise ValueError(f"plan has only {len(shots)} usable shot(s), need >= 3")
    title = str(data.get("title", "")).strip()[:100]
    if not title:
        raise ValueError("plan has no title")
    genre = str(data.get("genre", "")).strip()
    if not any(k.lower() == genre.lower() for k in GENRE_PRESETS):
        genre = infer_genre(title + " " + " ".join(s.narration for s in shots))
    card_words = [w for w in str(data.get("hook_card", "")).upper().split() if len(w) <= 24]
    hook_card = " ".join(card_words[:5]) if len(card_words) >= 3 else _derive_hook_card(shots)
    gender = str(data.get("protagonist_gender", "")).strip().lower()
    if gender not in ("male", "female", "neutral"):
        gender = "neutral"
    return Plan(title, str(data.get("character", "")).strip(), shots, genre, hook_card, gender)


PROMPT = """\
Write one 40-48 second Jujutsu Kaisen Canon-Contradiction theory Short (95-120 spoken words)
as JSON only, no prose outside the JSON. NOT What-If fanfic, NOT shipping, NOT a power-scaling list.
Title under 60 characters, one of: "[Character] Was NEVER [Canon Assumption]",
"Why Did [Character] [Contradict Canon Detail]?", or
"What Was [Character]'s Real [Power/Identity] Before [Event]?".
5 spoken groups mapped onto exactly {n} shots: (1) the contradiction in <=10 words,
(2) the missed chapter/arc clue, (3) the Reddit deduction in 2 steps, (4) the twist that
reframes a major scene, (5) one debate-trigger line ("Did Gege plan this from Chapter 1,
or is this a reach?"). Image prompts: original B&W G-pen ink, #B91C1C crimson spot,
symbolic objects, silhouettes, hands, eyes, diagrams, architecture only — never a
character face, never an anime screenshot, character always false.
{{"title": "...", "genre": "<Action|Adventure|Comedy|Drama|Fantasy|Horror|Mystery|Romance|Sci-Fi|Slice of Life>", "protagonist_gender": "<male|female|neutral>",
{{"title": "...", "genre": "<Action|Adventure|Comedy|Drama|Fantasy|Horror|Mystery|Romance|Sci-Fi|Slice of Life>", "protagonist_gender": "<male|female|neutral>",
  "hook_card": "<3-5 UPPERCASE words flashed on frame 1, e.g. IT ATE MY MEMORIES>",
  "character": "<one-line appearance: age, hair, clothes>",
  "shots": [{{"narration": "<1-2 short spoken sentences, 3-13 words per beat; vary lengths: some 3-6 word punches, some 10-13 word beats>",
               "image_prompt": "<concrete scene, place, action, objects>",
               "character": true/false}}]}}
Exactly {n} shots telling ONE causal arc in 4 parts: (1) premise/stake, (2) escalation
caused by beat 1, (3) revelation/turn, (4) payoff that clearly resolves beat 1's premise.
Every beat must directly cause or follow the previous one (because/then) — NEVER insert
disconnected filler fragments ("Shadows crawl.", "Run.", "Panic.", "Locked out!") to vary
length. HARD RULE: EVERY beat is 4-14 words, no exceptions — no beat under 4 words anywhere.
WORD BUDGET (hard): follow these per-beat word-count targets for 12 shots exactly —
[7, 14, 4, 12, 5, 14, 4, 13, 5, 14, 6, 12] words (total 110), counting each beat as you
write it; vary lengths this much (uniform 12-word beats read as machine prose); for a
different shot count keep the same spread (4-14) and a total of 105-130 words.
Per beat 4-14 words; at least 4 beats of 10-14 words and at least 3 beats of 4-6 words
(alternating lengths, never uniform, but every short beat still carries subject+action).
Include at least 5 concrete markers in total:
digit numbers (12, 3am, nine is NOT a marker, use digits), proper names, named places.
Shot 1 (5-11 words) must open on the stake — a person against one broken rule or price —
with a tension word (never, gone, sold, locked, missing...) in its first 5 words and a
recognizable hook formula (The Warning: "Never..."; The Statistic: a digit-led claim;
The Mistake; The Question; The Clock/deadline; Before and After), then a
title content word; never weather, scenery or "once upon a time". The final beat must
repeat a content word from beat 1. Lock ONE point of view (all I/my or all she/he) across
every beat. End on a resolution.
Most shots character=false (places, objects, inserts); character shots share the character above.
Every image_prompt must describe a DISTINCT scene/composition/pose — never repeat the same
portrait framing on multiple beats; action beats (grab/rip/open/run/shatter...) need their
own action framing. Use natural contractions (don't, can't, didn't, couldn't, won't, I'd)
at least 2-3 times across the script so narration sounds spoken, not formal prose.
CONSISTENCY CHECK before answering: verify physical and plot consistency across beats —
no impossible details (a headless passenger smiling), a character's state (voiceless,
injured, locked out) persists until the story resolves it, every object/ability used was
established earlier, and never claim a rule protected the protagonist if they broke it."""


# ------------------------------------------------- Antigravity OAuth (stage 1)
# shortcut: fixed IDE user-agent; upgrade to the release-feed lookup if Google rejects it.
_AG_UA = "antigravity/ide/2.5.5 darwin/arm64"
_AG_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
_token_cache: dict = {}


def _ag_token(cfg: Config) -> str:
    if (_token_cache.get("refresh") == cfg.ag_refresh_token and _token_cache.get("token")
            and float(_token_cache.get("expires_at", 0)) > time.monotonic() + 60):
        return _token_cache["token"]
    if not cfg.ag_refresh_token or not cfg.ag_client_id:
        raise RuntimeError("ANTIGRAVITY_REFRESH_TOKEN / ANTIGRAVITY_OAUTH_CLIENT_ID not set")
    data = {"grant_type": "refresh_token", "refresh_token": cfg.ag_refresh_token,
            "client_id": cfg.ag_client_id}
    if cfg.ag_client_secret:
        data["client_secret"] = cfg.ag_client_secret
    r = requests.post("https://oauth2.googleapis.com/token", data=data, timeout=30)
    body = (r.json() or {}) if r.status_code == 200 else {}
    token = body.get("access_token") if isinstance(body, dict) else None
    if not token:
        raise RuntimeError(f"Antigravity token refresh -> {r.status_code}: {r.text[:300]}")
    try:
        expires_in = max(60, int(body.get("expires_in", 3600)))
    except (TypeError, ValueError):
        expires_in = 3600
    _token_cache.update(refresh=cfg.ag_refresh_token, token=token,
                        expires_at=time.monotonic() + expires_in)
    return token


def _ag_stream(cfg: Config, model: str, request: dict, request_type: str, timeout: float) -> dict:
    """One streamGenerateContent call; returns merged candidates body. Raises on non-200."""
    if not cfg.ag_project_id:
        raise RuntimeError("ANTIGRAVITY_PROJECT_ID not set")
    r = None
    for attempt in range(2):  # one retry after a forced token refresh on 401 (expired token)
        r = requests.post(_AG_URL, stream=True, timeout=timeout, headers={
            "Authorization": f"Bearer {_ag_token(cfg)}", "Content-Type": "application/json",
            "Accept": "text/event-stream", "User-Agent": _AG_UA}, json={
            "project": cfg.ag_project_id, "requestId": str(uuid.uuid4()), "request": request,
            "model": model, "userAgent": "antigravity", "requestType": request_type})
        if r.status_code != 401 or attempt == 1:
            break
        _token_cache.clear()
    if r.status_code != 200:
        raise RuntimeError(f"Antigravity {model} -> {r.status_code}: {r.text[:300]}")
    parts: list[dict] = []
    malformed = 0
    for raw in r.iter_lines():
        line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw or "").strip()
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        try:
            body = json.loads(line[5:])
        except ValueError:
            malformed += 1
            continue
        body = body.get("response", body) if isinstance(body, dict) else {}
        for cand in body.get("candidates") or []:
            parts += [p for p in (cand.get("content") or {}).get("parts") or [] if isinstance(p, dict)]
    if malformed:
        log.warning("Antigravity stream: %d malformed SSE line(s) dropped", malformed)
    if not parts:
        raise RuntimeError(f"Antigravity {model} stream contained no usable parts")
    return {"candidates": [{"content": {"parts": parts}}]}


def _body_text(body: dict) -> str:
    parts = (((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))


def _plan_antigravity(cfg: Config, prompt: str, temperature: float) -> Plan:
    body = _ag_stream(cfg, cfg.ag_text_model, {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature}}, "agent", timeout=180)
    return parse_plan(_body_text(body))


# ---------------------------------------------------------------- planning (OpenRouter, text)
def _plan_openrouter(cfg: Config, prompt: str, temperature: float) -> Plan:
    # shortcut: free upstreams 429 when busy, so walk the model list; no per-model retry.
    if not cfg.openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    last = "no models"
    for model in cfg.openrouter_models:
        payload = {"model": model, "temperature": temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=300,
                              headers={"Authorization": f"Bearer {cfg.openrouter_key}",
                                       "Content-Type": "application/json"}, json=payload)
        except requests.RequestException as e:
            last = f"request failed: {e}"
            log.warning("OpenRouter %s failed: %s", model, e)
            continue
        if r.status_code != 200:
            last = f"{r.status_code}: {r.text[:200]}"
            log.warning("OpenRouter %s -> %s", model, last)
            continue
        try:
            content = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except (ValueError, TypeError, AttributeError):
            last = f"{model} returned a non-JSON body"
            continue
        if isinstance(content, list):  # OpenAI-style parts list
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or len(content.split()) < 40:  # reasoning model spent the reply thinking
            last = f"{model} answered only {len(content.split())} words"
            continue
        try:
            return parse_plan(content)
        except ValueError as e:
            last = f"{model} returned an unusable plan: {e}"
    raise RuntimeError(f"OpenRouter planning failed: {last}")


def _plan_agnes(cfg: Config, prompt: str, temperature: float) -> Plan:
    if not cfg.agnes_key:
        raise RuntimeError("AGNES_API_KEY not set")
    r = requests.post("https://apihub.agnes-ai.com/v1/chat/completions", timeout=300,
                      headers={"Authorization": f"Bearer {cfg.agnes_key}",
                               "Content-Type": "application/json"},
                      json={"model": cfg.agnes_text_model, "temperature": temperature,
                            "messages": [{"role": "user", "content": prompt}]})
    if r.status_code != 200:
        raise RuntimeError(f"Agnes text -> {r.status_code}: {r.text[:300]}")
    content = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return parse_plan(content)


_digest_cache: str | None = None
_theory_cache: str | None = None


def _digest_style_block() -> str:
    """Manga digest §§2-4 (materials/layouts/type), cached; '' if the file is missing."""
    global _digest_cache
    if _digest_cache is not None:
        return _digest_cache
    try:
        text = (Path(__file__).parent / "MANGA_DIGEST.md").read_text(encoding="utf-8")
        start = text.index("## 2. Materials")
        end = text.index("## 5. Motion")
        _digest_cache = text[start:end].strip()
    except (OSError, ValueError) as e:
        log.warning("MANGA_DIGEST.md unavailable (%s); planning without style injection", e)
        _digest_cache = ""
    return _digest_cache


def _theory_spec_block() -> str:
    """Swipe-file script spec; '' if the file is missing."""
    global _theory_cache
    if _theory_cache is not None:
        return _theory_cache
    try:
        _theory_cache = (Path(__file__).parent / "THEORY_SPEC.md").read_text(encoding="utf-8").strip()
    except OSError as e:
        log.warning("THEORY_SPEC.md unavailable (%s); planning without theory spec", e)
        _theory_cache = ""
    return _theory_cache


def plan_story(cfg: Config, prompt: str | None = None, temperature: float = 0.9) -> Plan:
    """TEXT provider sequence Antigravity -> OpenRouter -> Agnes; first usable plan wins.
    (Reverted from OpenRouter-first live evidence: AG text is seconds-fast and scores
    STRONG; OR free models took ~3min/plan and converged to uniform lengths.)"""
    prompt = prompt or PROMPT.format(n=cfg.shots)
    block = _digest_style_block()
    if block and block not in prompt:  # candidates + repairs all pass through here
        prompt += ("\n\nSTYLE DIGEST (MANGA_DIGEST.md §§2-4 — follow for image_prompt "
                   "wording, layout names, hook/SFX text):\n" + block)
    theory = _theory_spec_block()
    if theory and "THEORY SPEC" not in prompt:
        prompt += ("\n\nTHEORY SPEC (THEORY_SPEC.md — Canon-Contradiction scripts; "
                   "image_prompt = symbolic objects only):\n" + theory)
    errors = []
    for name, fn in (("antigravity", _plan_antigravity), ("openrouter", _plan_openrouter),
                     ("agnes", _plan_agnes)):
        try:
            plan = fn(cfg, prompt, temperature)
            log.info("planned via %s: %r (%d shots)", name, plan.title, len(plan.shots))
            return plan
        except Exception as e:  # noqa: BLE001 — any stage failure falls to the next provider
            errors.append(f"{name}: {e}")
            log.warning("planning via %s failed (%s); trying next provider", name, e)
    raise RuntimeError("all text providers failed — " + "; ".join(errors))


REPAIR_ROUNDS = 3
_CANDIDATE_TEMPS = (0.9, 1.15, 0.7)
# Antigravity largely ignores temperature: rotate a concrete story seed per candidate
# so best-of-N explores different premises instead of converging on one rut.
_THEMES = [
    "a lighthouse keeper who trades memories for fuel",
    "a night baker whose ovens remember every recipe and one debt",
    "a tram driver on route 9 who must never look at passenger 13",
    "a clockmaker's apprentice who winds other people's lost hours",
    "a violin maker whose varnish is mixed with a single secret ingredient",
    "a ferry captain charging passengers one memory per crossing",
    "a gardener on a station platform where one tree blooms backwards",
    "a tailor who can stitch shadows onto coats, for a price",
    "a radio host whose callers phone from the year 1962",
    "a beekeeper whose hives hum melodies nobody taught them",
    "a night archivist in a library that lends out finished lives",
    "a signal operator receiving weather reports from a drowned town",
]


def improve_plan(cfg: Config, gen_fn=None) -> tuple[Plan, dict]:
    """Best-of-N candidates scored locally, then score-guided repair rounds.

    gen_fn(prompt|None, temperature) -> Plan; defaults to the real provider chain.
    Returns (best_plan, best_score). Repair triggers while overall < 75 or any
    dimension < 60, injecting the weakest dimension's detail + fix_hint.
    """
    gen_fn = gen_fn or (lambda prompt, temp: plan_story(cfg, prompt, temp))
    best_plan, best_score = None, None
    def _rank(s: dict) -> tuple:
        # A gate-passing 74 beats a gate-failing 82: rank by (passes_gate, overall).
        passes = s["overall"] >= 70 and min(d["score"] for d in s["dimensions"].values()) >= 55
        return (passes, s["overall"])
    def consider(plan: Plan) -> dict:
        nonlocal best_plan, best_score
        s = score_script(plan)
        if best_score is None or _rank(s) > _rank(best_score):
            best_plan, best_score = plan, s
        return s
    def generate(prompt, temp):
        try:
            return gen_fn(prompt, temp)
        except Exception as e:  # noqa: BLE001 — one dead candidate must not kill a usable incumbent
            if best_plan is None:
                raise
            log.warning("candidate generation failed (%s); keeping incumbent %r", e, best_plan.title)
            return None
    for i in range(max(1, cfg.plan_candidates)):
        plan = generate(PROMPT.format(n=cfg.shots), _CANDIDATE_TEMPS[i % len(_CANDIDATE_TEMPS)])
        if plan is not None:
            consider(plan)
    log.info("best-of-%d: %s %.1f (%s)", cfg.plan_candidates, best_plan.title,
             best_score["overall"], best_score["verdict"])
    repairs = 0
    while repairs < REPAIR_ROUNDS and (best_score["overall"] < 75
                                       or min(d["score"] for d in best_score["dimensions"].values()) < 60):
        weak = best_score["weakest"]
        wd = best_score["dimensions"][weak]
        failing = [f"{name} ({d['score']}/100) — {d['detail']}. Fix: {d['fix_hint']}."
                   for name, d in sorted(best_score["dimensions"].items(), key=lambda kv: kv[1]["score"])
                   if d["score"] < 75]
        repair_prompt = (
            PROMPT.format(n=cfg.shots)
            + f"\nPrevious draft scored {best_score['overall']:.1f} ({best_score['verdict']}). "
              f"WEAKEST: {weak} ({wd['score']}/100) — {wd['detail']}. Fix: {wd['fix_hint']}. "
              "ALL failing checks:\n- " + "\n- ".join(failing) + "\n"
              "Rewrite the whole script fixing every failing check; keep the JSON shape exactly.")
        repairs += 1
        plan = generate(repair_prompt, _CANDIDATE_TEMPS[(cfg.plan_candidates + repairs) % len(_CANDIDATE_TEMPS)])
        if plan is not None:
            consider(plan)
        log.info("repair %d: %s %.1f (%s), weakest %s", repairs, best_plan.title,
                 best_score["overall"], best_score["verdict"], best_score["weakest"])
    return best_plan, best_score


def enforce_gate(plan: Plan, score: dict) -> None:
    """Hard gate before any image/TTS spend: overall >= 70 and every dimension >= 55."""
    worst = min(d["score"] for d in score["dimensions"].values())
    if score["overall"] < 70 or worst < 55:
        beats = [s.narration for s in plan.shots]
        raise RuntimeError(f"story score gate failed (overall {score['overall']:.1f}, "
                           f"weakest dimension {worst}) — refusing to generate images/TTS:\n"
                           + format_scorecard(score, beats))


# ---------------------------------------------------------------- images (Antigravity -> Agnes)
def _mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _ag_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    parts: list[dict] = []
    if reference:  # identity edit of the canonical character frame
        parts.append({"inlineData": {"mimeType": _mime(reference),
                                     "data": base64.b64encode(reference).decode()}})
    parts.append({"text": prompt})
    body = _ag_stream(cfg, cfg.ag_image_model, {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE"],
                             "imageConfig": {"aspectRatio": "9:16", "imageSize": "2K"}}},
        "image_gen", timeout=300)
    for part in (((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []):
        inline = (part.get("inlineData") or {}) if isinstance(part, dict) else {}
        if inline.get("data"):
            return base64.b64decode(inline["data"])
    raise RuntimeError("Antigravity image returned no image part")


def _agnes_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    if not cfg.agnes_key:
        raise RuntimeError("AGNES_API_KEY not set")
    payload: dict = {"model": cfg.agnes_image_model, "prompt": prompt, "size": "2K", "ratio": "9:16",
                     "return_base64": True, "extra_body": {"response_format": "b64_json"}}
    if reference:
        payload["extra_body"]["image"] = [f"data:{_mime(reference)};base64,{base64.b64encode(reference).decode()}"]
    r = requests.post("https://apihub.agnes-ai.com/v1/images/generations", timeout=300,
                      headers={"Authorization": f"Bearer {cfg.agnes_key}",
                               "Content-Type": "application/json"}, json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"Agnes image -> {r.status_code}: {r.text[:300]}")
    first = (r.json().get("data") or [{}])[0]
    if first.get("b64_json"):
        return base64.b64decode(first["b64_json"])
    if first.get("url"):
        return _fetch_image_url(first["url"])
    raise RuntimeError("Agnes image returned no image")


def _fetch_image_url(url: str) -> bytes:
    """Provider-returned URL -> bytes, or raise (bad bodies must fall through the chain)."""
    if not str(url).startswith("https://"):
        raise RuntimeError(f"image URL is not https: {str(url)[:80]}")
    r = requests.get(url, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"image URL -> {r.status_code}")
    if len(r.content) > 20_000_000:
        raise RuntimeError(f"image URL too large: {len(r.content)} bytes")
    return r.content


def _valid_image(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff" or data[:4] == b"RIFF"
    except Exception:  # noqa: BLE001
        return False


def _shot_image_named(cfg: Config, prompt: str, reference: bytes | None,
                      exclude: tuple = ()) -> tuple[str, bytes]:
    """Antigravity -> Agnes for one shot; first *valid image* wins.
    (OpenRouter removed from the image chain: it has no free image models,
    and the account carries no credits — every call 402'd.)"""
    stages = [("antigravity", lambda: _ag_image(cfg, prompt, reference)),
              ("agnes", lambda: _agnes_image(cfg, prompt, reference))]
    errors = []
    for name, fn in stages:
        if name in exclude:
            continue
        try:
            data = fn()
            if not _valid_image(data):
                raise RuntimeError(f"{name} returned non-image bytes ({len(data)}B)")
            return name, data
        except Exception as e:  # noqa: BLE001 — fall through the provider sequence
            errors.append(f"{name}: {e}")
            log.warning("image via %s failed (%s); trying next provider", name, e)
    raise RuntimeError("; ".join(errors) or "all providers excluded")


def _shot_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    return _shot_image_named(cfg, prompt, reference)[1]


def _fingerprint(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32)


def _is_action_beat(shot: Shot) -> bool:
    import re as _re
    return bool(_re.search(r"\b(grab|rip|shatter|run|open|pull|push|throw|attack|slam|break|tear|leap|jump|dive|fall|strike|hit|kick|chase|escape|unlock|wrench)\w*",
                           (shot.narration + " " + shot.image_prompt).lower()))


def make_images(plan: Plan, cfg: Config, out_dir: Path) -> list[Path]:
    """First character shot becomes the reference; later character shots edit it where supported."""
    if not (cfg.ag_refresh_token or cfg.agnes_key):
        raise RuntimeError("no image provider credentials (ANTIGRAVITY_REFRESH_TOKEN / AGNES_API_KEY)")
    out_dir.mkdir(parents=True, exist_ok=True)
    canon: bytes | None = None
    paths: list[Path] = []
    fingerprints: list[np.ndarray] = []
    for i, shot in enumerate(plan.shots):
        prompt = shot.image_prompt
        if shot.character and plan.character:
            prompt += f". Character: {plan.character}"
        full = f"{prompt}. {STYLE_SUFFIX}"
        data, provider, last = None, "", None
        action = _is_action_beat(shot)
        # shortcut: retry the whole sequence once with the bare scene prompt —
        # safety filters false-positive on some suffix/character wording.
        for attempt_prompt in dict.fromkeys([full, shot.image_prompt]):
            try:
                provider, data = _shot_image_named(cfg, attempt_prompt, canon if shot.character else None)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                log.warning("image %d failed (%s); retrying bare prompt", i + 1, e)
        if data is None:
            raise RuntimeError(f"shot {i + 1} image failed: {last}")
        fp = _fingerprint(data)
        def _clone(f: np.ndarray) -> bool:
            return any(float(np.abs(f - prev).mean()) < 4.0 for prev in fingerprints)
        if _clone(fp):  # never silently reuse a previous frame (esp. the intro portrait)
            log.warning("image %d via %s is a near-clone of an earlier frame; regenerating distinct",
                        i + 1, provider)
            distinct_prompt = (f"{shot.image_prompt}. Completely different composition, pose "
                               f"and framing from previous panels, showing the action: {shot.narration}")
            recovered = None
            # First try OTHER providers; if they are quota-dead (429/402), retry the full
            # chain — the same provider with a new prompt often returns a fresh frame.
            for exclude in [(provider,), ()]:
                try:
                    provider2, data2 = _shot_image_named(cfg, distinct_prompt,
                                                         canon if shot.character else None, exclude=exclude)
                except RuntimeError as e2:
                    last = e2
                    continue
                if not _clone(_fingerprint(data2)):
                    recovered = (provider2, data2, _fingerprint(data2))
                    break
            if recovered:
                provider, data, fp = recovered
            elif action:
                raise RuntimeError(f"shot {i + 1} is an action beat but every provider returned "
                                   f"a clone of an earlier frame (last error: {last})")
            else:
                log.warning("DEGRADED: shot %d still a near-clone after retry; accepting", i + 1)
        fingerprints.append(fp)
        if shot.character and canon is None:
            canon = data
        p = out_dir / f"shot_{i:02d}.png"
        p.write_bytes(data)
        paths.append(p)
        log.info("image %d/%d %s via %s", i + 1, len(plan.shots), p.name, provider)
    return paths


# ---------------------------------------------------------------- narration (Kokoro, local)
MODEL_DIR = Path("models/kokoro")
_KOKORO_URL = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
               "model-files-v1.0/kokoro-v1.0.onnx")
_VOICE_URL = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/{name}.bin"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, 5):
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            got = 0
            with urllib.request.urlopen(url, timeout=120) as r:
                expected = r.headers.get("Content-Length")
                with open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk); got += len(chunk)
            if expected and got != int(expected):
                raise OSError(f"truncated download: got {got} of {expected} bytes")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            last_exc = e
            log.warning("download %s attempt %d: %s", dest.name, attempt, e)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}") from last_exc


def _ensure_kokoro(voice: str) -> tuple[Path, Path]:
    model, voices = MODEL_DIR / "kokoro-v1.0.onnx", MODEL_DIR / "voices-v1.0.bin"
    if not model.exists():
        _download(_KOKORO_URL, model)
    bundled: set[str] = set()
    if voices.exists():
        try:
            with np.load(voices) as z:
                bundled = set(z.files)
        except Exception as e:  # noqa: BLE001 — corrupt bundle: rebuild below
            log.warning("voices bundle unreadable (%s); rebuilding", e)
            voices.unlink(missing_ok=True)
    if voice not in bundled:  # pack (or extend) atomically; a cached bundle may hold another voice
        single = MODEL_DIR / f"{voice}.bin"
        if not single.exists():
            _download(_VOICE_URL.format(name=voice), single)
        packed = {voice: np.fromfile(single, dtype=np.float32).reshape(510, 1, 256)}
        if bundled:  # keep previously packed voices
            with np.load(voices) as z:
                packed.update({k: z[k] for k in z.files})
        tmp = voices.with_suffix(".bin.tmp")
        with open(tmp, "wb") as fh:  # file object: np.savez must not append .npz
            np.savez(fh, **packed)
        tmp.replace(voices)
    return model, voices


def narrate(texts: list[str], voice: str) -> list[np.ndarray]:
    """One waveform per line, retried; silence raises instead of shipping a hole."""
    from kokoro_onnx import Kokoro
    model, voices = _ensure_kokoro(voice)
    k = Kokoro(str(model), str(voices))
    lang = "en-gb" if voice.startswith("b") else "en-us"
    clips: list[np.ndarray] = []
    for text in texts:
        last = ""
        for _ in range(3):
            try:
                audio, sr = k.create(text, voice=voice, speed=1.0, lang=lang)
                audio = np.asarray(audio, dtype=np.float32)
                if sr == SAMPLE_RATE and audio.size > SAMPLE_RATE * 0.15 and float(np.abs(audio).max()) > 1e-3:
                    break
                last = "empty/silent audio"
            except Exception as e:  # noqa: BLE001 — kokoro raises varied errors
                last = str(e)
        else:
            raise RuntimeError(f"narration failed for {text[:40]!r}: {last}")
        clips.append(audio)
    return clips


def build_track(clips: list[np.ndarray]) -> tuple[np.ndarray, list[float]]:
    """Voice + 0.3s pause between lines. Returns (track, per-shot durations incl. pause)."""
    silence = np.zeros(int(PAUSE_S * SAMPLE_RATE), dtype=np.float32)
    durations = [len(c) / SAMPLE_RATE + PAUSE_S for c in clips]
    track = np.concatenate([c for pair in zip(clips, [silence] * len(clips)) for c in pair][:-1] or clips)
    if track.size and (peak := float(np.abs(track).max())) > 0:
        track = track * (0.89 / peak)
    return track.astype(np.float32), durations


# ---------------------------------------------------------------- mandatory mix (music bed + foley)
def synth_bed(mood: str, duration_s: float) -> np.ndarray:
    """Synthesized mood bed (no licensed files). Deterministic."""
    n = max(1, int(duration_s * SAMPLE_RATE))
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng(7)
    if mood == "dark_pulse":            # Horror: low pulse + audible storm layer + minor pad
        # NOTE: a bed concentrated <150Hz measures fine on RMS but is inaudible on phone
        # speakers (verified: 98% of pause energy <150Hz). Storm noise + mid pad fix that.
        pulse = (np.sin(2 * np.pi * 55 * t) * 0.7
                 + np.sin(2 * np.pi * 110 * t) * 0.25) * (0.55 + 0.45 * np.sin(2 * np.pi * 2 * t))
        pad = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.6, 329.6, 440.0)) * 0.14
        noise = np.convolve(rng.standard_normal(n), np.ones(25) / 25, mode="same")
        noise *= 0.5 * (0.7 + 0.3 * np.sin(2 * np.pi * 0.3 * t))
        bed = pulse + pad + noise * (0.6 / (float(np.sqrt(np.mean(noise ** 2))) or 1)) * 0.35
    elif mood == "synth":               # Sci-Fi: detuned harmonic pad
        bed = sum((np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t)
                   + 0.15 * np.sin(2 * np.pi * f * 3.02 * t)) * 0.12
                  for f in (196.0, 246.9, 293.7)) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    elif mood == "noir_bass":           # Mystery: continuous minor pad + slower-decay walking plucks
        bed = np.zeros(n, dtype=np.float64)
        notes = (65.4, 65.4, 98.0, 73.4, 65.4, 110.0, 98.0, 82.4)
        for i, f in enumerate(notes * (n // (SAMPLE_RATE // 2) + 1)):
            s0 = i * SAMPLE_RATE // 2
            seg = t[s0:s0 + SAMPLE_RATE // 2] - (s0 / SAMPLE_RATE)
            if len(seg):  # fundamental + octave harmonic (audible on small speakers)
                bed[s0:s0 + len(seg)] += (np.sin(2 * np.pi * f * seg)
                                          + 0.4 * np.sin(2 * np.pi * f * 2 * seg)) * np.exp(-seg * 3) * 0.8
        bed += sum(np.sin(2 * np.pi * f * t) for f in (110.0, 220.0, 261.6, 329.6, 440.0)) * 0.15
    else:                               # piano_strings (Fantasy) + fallback: pad + sparse plucks
        bed = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0, 523.3)) * 0.09
        for start in range(0, n, SAMPLE_RATE // 2):
            f = float(rng.choice([523.3, 587.3, 659.3, 783.99]))
            seg = t[start:start + SAMPLE_RATE // 2] - (start / SAMPLE_RATE)
            if len(seg):
                bed[start:start + len(seg)] += np.sin(2 * np.pi * f * seg) * np.exp(-seg * 5) * 0.25
    if duration_s > 1:  # 0.5s fade in/out so the bed never clicks on/off
        bed = bed * np.minimum(1.0, np.minimum(t / 0.5, np.maximum(0.0, duration_s - t) / 0.5))
    peak = float(np.abs(bed).max()) if bed.size else 0.0
    return (bed * (0.5 / peak) if peak > 0 else bed).astype(np.float32)


def synth_foley(durations: list[float], climax_idx: int | None = None) -> np.ndarray:
    """Varied panel-slam foley per beat (pitch/amp/burst rotate deterministically;
    no repeating whoosh — there is no pip reveal any more), bigger climax crash."""
    total = int(sum(durations) * SAMPLE_RATE)
    out = np.zeros(total, dtype=np.float64)
    rng = np.random.default_rng(11)
    starts, cursor = [], 0.0
    for d in durations:
        starts.append(cursor); cursor += d
    def add(at_s: float, wave: np.ndarray):
        s0 = int(at_s * SAMPLE_RATE)
        if 0 <= s0 < total:
            end = min(total, s0 + len(wave)); out[s0:end] += wave[:end - s0]
    tt = np.arange(int(0.22 * SAMPLE_RATE)) / SAMPLE_RATE
    noise = int(0.05 * SAMPLE_RATE)
    burst = rng.standard_normal(noise) * np.exp(-np.arange(noise) / (0.012 * SAMPLE_RATE))
    amps = (0.65, 0.5, 0.8, 0.55, 0.7)
    for i, start in enumerate(starts):
        base_freq = 68 + (i * 37) % 48          # every slam pitched differently
        thud = np.sin(2 * np.pi * (base_freq - 120 * tt) * tt) * np.exp(-tt * 22)
        amp = 1.0 if i == climax_idx else amps[i % len(amps)]
        add(start, thud * amp)
        if i % 2 == 0:                           # ink-brush burst only on alternate beats
            add(start, burst * amp * 0.7)
    if climax_idx is not None and 0 <= climax_idx < len(starts):
        crash_t = np.arange(int(0.45 * SAMPLE_RATE)) / SAMPLE_RATE
        add(starts[climax_idx], rng.standard_normal(len(crash_t)) * np.exp(-crash_t * 7) * 0.8)
    return out.astype(np.float32)


def _duck_gain(voice: np.ndarray, bed: np.ndarray, drop_db: float = -26.0) -> float:
    """Gain putting bed RMS `drop_db` dB under voice RMS (spec: -24 to -26 dB)."""
    vr = float(np.sqrt(np.mean(voice.astype(np.float64) ** 2))) if voice.size else 0.0
    br = float(np.sqrt(np.mean(bed.astype(np.float64) ** 2))) if bed.size else 0.0
    if vr == 0 or br == 0:
        return 0.0
    return vr * (10 ** (drop_db / 20)) / br


def _climax_index(clips: list[np.ndarray]) -> int | None:
    if not clips:
        return None
    return int(np.argmax([float(np.sqrt(np.mean(c.astype(np.float64) ** 2))) if c.size else 0 for c in clips]))


def build_mix(clips: list[np.ndarray], mood: str) -> tuple[np.ndarray, list[float]]:
    """Mandatory mix: voice + ducked mood bed (-26dB) + beat foley. Never dry VO."""
    voice, durations = build_track(clips)
    n = int(sum(durations) * SAMPLE_RATE)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n].astype(np.float64)
    if not float(np.abs(voice).max(initial=0)):
        raise RuntimeError("build_mix: voice track is silent — refusing to ship foley/bed only")
    bed = synth_bed(mood, n / SAMPLE_RATE)
    bed = np.pad(bed, (0, max(0, n - len(bed))))[:n].astype(np.float64)  # synth_bed(s) can be 1 sample short
    foley = synth_foley(durations, _climax_index(clips))
    foley = np.pad(foley, (0, max(0, n - len(foley))))[:n].astype(np.float64)
    gain = _duck_gain(voice, bed)
    if gain <= 0:
        raise RuntimeError("build_mix: ducking gain is zero (silent voice or bed)")
    mixed = voice + bed * gain + foley * 0.6
    _rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0  # noqa: E731
    measured_db = 20 * np.log10((_rms(bed * gain) + 1e-12) / (_rms(voice) + 1e-12))
    log.info("mix measured: bed %.1fdB under speech (target -26dB)", measured_db)
    peak = float(np.abs(mixed).max()) if mixed.size else 0.0
    if peak > 0:
        mixed *= 0.89 / peak
    return mixed.astype(np.float32), durations


# ---------------------------------------------------------------- render (Pillow -> ffmpeg)
_font_warned = False


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _font_warned
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    if not _font_warned:
        _font_warned = True
        log.warning("DejaVu font not found; falling back to PIL bitmap font (captions may clip)")
    return ImageFont.load_default()


def _cover(img: Image.Image, w: int, h: int) -> Image.Image:
    """Scale+center-crop to exactly w:h (the 1.08x Ken Burns headroom lives in the caller)."""
    scale = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


PAPER = (244, 240, 230)   # warm manga paper #F4F0E6
INK = (20, 20, 24)        # G-pen ink #141418


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if draw.textlength(f"{cur} {word}".strip(), font=font) > max_w and cur:
            lines.append(cur); cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


def _ink_panel(img: Image.Image) -> Image.Image:
    """PURE B&W ink with screentone (upstream prep.py method): detail areas
    (high local gradient: lines/hatching) hard-thresholded; flat areas become a
    45° AM dot screen (cell ~8px @1080, coverage capped 62%, >84% solid black).
    Output is pure black/white dots on paper — no continuous grey, no spot tint
    (spot is UI/FX only: hook card, divider bars, particles, katakana, end bar)."""
    from PIL import ImageOps
    arr = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1)).astype(np.float32)
    h, w = arr.shape
    gx = np.abs(np.diff(arr, axis=1, append=arr[:, -1:]))
    gy = np.abs(np.diff(arr, axis=0, append=arr[-1:, :]))
    detail = (gx + gy) > 28
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # dilate detail by 1px (keep line cores crisp)
        detail |= np.roll(np.roll(detail, dy, axis=0), dx, axis=1)
    darkness = 1.0 - arr / 255.0
    cell = max(3, int(round(w * 8 / 1080)))
    yy, xx = np.mgrid[0:h, 0:w]
    c = s = float(np.cos(np.pi / 4))
    u = (xx * c + yy * s) % cell
    v = (-xx * s + yy * c) % cell
    dist = np.sqrt((u - cell / 2) ** 2 + (v - cell / 2) ** 2)
    cov = np.clip(darkness, 0, 0.62)
    dots = dist < (cell * np.sqrt(cov / np.pi))
    flat_out = np.where(darkness > 0.84, 0, np.where(dots, 0, 255))
    detail_out = np.where(arr < 128, 0, 255)
    out = np.where(detail, detail_out, flat_out)
    return Image.fromarray(out.astype(np.uint8), mode="L").convert("RGB")  # R==G==B by construction


def _font_jp(size: int):
    """(font, has_kana). DejaVu has no katakana (tofu) — use Noto CJK when present."""
    env = os.environ.get("JP_FONT_PATH", "").strip()
    candidates = [env] if env else []
    candidates += ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                   "/usr/share/fonts/truetype/noto-cjk/NotoSansCJK-Bold.ttc",
                   "/usr/share/fonts/truetype/noto/NotoSansJP-Bold.ttf"]
    for p in candidates:
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=0), True
            except Exception:  # noqa: BLE001
                continue
    return _font(size), False


SFX_WORDS = ["ドンッ", "バンッ", "ザッ", "ピタッ"]
SFX_LATIN = ["DON!", "BANG!", "ZAT!", "PITA!"]


def _sfx_for(i: int, n: int) -> str | None:
    """Katakana SFX on 3-4 impact beats only (intro / mid / climax), never every beat."""
    if n <= 2 or i not in {0, n // 2, n - 2}:
        return None
    return SFX_WORDS[[idx for idx in (0, n // 2, n - 2)].index(i) % len(SFX_WORDS)]


def _draw_sfx(draw: ImageDraw.ImageDraw, word: str, rect: tuple, spot: tuple, scale: float = 1.0) -> None:
    """Vertical katakana SFX at the panel's right edge: spot fill, white outline.
    `scale` animates the slam-pop (1.6→1.0 overshoot in the caller). Falls back
    to a Latin SFX word if no kana-capable font is installed."""
    x0, y0, x1, y1 = rect
    font, kana = _font_jp(max(30, int((x1 - x0) // 7 * scale)))
    fs = font.size if hasattr(font, "size") else 40
    max_fs = max(16, (y1 - y0 - 24) // max(1, len(word)))  # clamp inside the panel (STYLE safe margins)
    if fs > max_fs:
        font, kana = _font_jp(max_fs)
        fs = font.size if hasattr(font, "size") else max_fs
    if not kana:
        word = SFX_LATIN[SFX_WORDS.index(word)] if word in SFX_WORDS else word
        tw = draw.textlength(word, font=font)
        pos = (x1 - tw - 14, y0 + 14)
        for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
            draw.text((pos[0] + dx, pos[1] + dy), word, font=font, fill=(255, 255, 255))
        draw.text(pos, word, font=font, fill=spot)
        return
    x = x1 - fs - 16
    y = y0 + 16
    for ch in word:
        for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
            draw.text((x + dx, y + dy), ch, font=font, fill=(255, 255, 255))
        draw.text((x, y), ch, font=font, fill=spot)
        y += int(fs * 1.12)


def _panel_layouts(i: int, n: int, Wd: int, Hd: int) -> list[tuple[str, tuple, int]]:
    """Full-width manga page layouts per beat. Returns [(kind, (x0,y0,x1,y1), frame_offset)].
    Outer margins 32-40px at 1080 wide; offset 1 = next beat's image (intro montage only)."""
    margin = max(6, int(Wd * 36 / 1080))
    top = int(Hd * 230 / 1920)
    pw = Wd - 2 * margin
    gutter = max(4, int(Wd * 24 / 1080))
    if i == 0 and n > 1:  # intro_montage: two stacked panels, BELOW the flash card (y230-300)
        card_h = int(Hd * 70 / 1920)
        top0 = top + card_h + gutter
        h1, h2 = int(Hd * 0.26), int(Hd * 0.16)  # sized so panel bottoms stay above the divider bar
        return [("intro_main", (margin, top0, margin + pw, top0 + h1), 0),
                ("intro_second", (margin, top0 + h1 + gutter, margin + pw, top0 + h1 + gutter + h2), 1)]
    if i == n - 1 and n > 1:  # closing beat (end bar drawn by caller)
        return [("closing", (margin, top, margin + pw, top + int(Hd * 0.36)), 0)]
    if i == n - 2 and n > 2:  # impact_beam_cut (climax)
        return [("impact", (margin, top, margin + pw, top + int(Hd * 0.51)), 0)]
    if i == n // 2 and n > 2:  # speedline_eye_strip
        y = int(Hd * 0.34)
        return [("eyestrip", (margin, y, margin + pw, y + int(Hd * 0.20)), 0)]
    return [("hero", (margin, top, margin + pw, top + int(Hd * 0.51)), 0)]


def _particles(draw: ImageDraw.ImageDraw, kind: str, spot: tuple, rect: tuple, frame_i: int, seed: int) -> None:
    x0, y0, x1, y1 = rect
    pw, ph = max(1, x1 - x0), max(1, y1 - y0)
    if kind == "rain":
        for x in range(x0, x1, max(18, pw // 22)):
            for yy in range(y0 - 40, y1, 110):
                y = y0 + ((yy - y0 + frame_i * 14) % (ph + 40))
                draw.line([(x + (y % 37), y), (x + (y % 37) - 14, y + 42)], fill=(170, 190, 220), width=3)
        return
    for j in range(34):  # deterministic per-particle params from seed+j
        r = random.Random(seed * 7919 + j * 104729)
        px, py, speed, rad = r.random(), r.random(), r.uniform(1.5, 5.0), r.uniform(2, 6)
        if kind == "ash":
            yy = y0 + (py * ph + frame_i * speed) % ph
            xx = x0 + px * pw + int(6 * np.sin(frame_i / 9 + j))
            draw.ellipse([xx - rad, yy - rad, xx + rad, yy + rad], fill=(205, 205, 205))
        elif kind == "embers":
            yy = y1 - (py * ph + frame_i * speed * 1.6) % ph
            xx = x0 + px * pw + int(8 * np.sin(frame_i / 7 + j * 2))
            draw.ellipse([xx - rad, yy - rad, xx + rad, yy + rad], fill=spot)
        elif kind == "sparks":
            xx, yy = x0 + px * pw, y0 + py * ph
            ang = r.uniform(0, 6.28) + frame_i * 0.05
            ln = rad * 4
            draw.line([(xx, yy), (xx + ln * np.cos(ang), yy + ln * np.sin(ang))], fill=spot, width=3)
        else:  # unknown kind: spot dots drifting down
            yy = y0 + (py * ph + frame_i * speed) % ph
            xx = x0 + px * pw
            draw.ellipse([xx - rad, yy - rad, xx + rad, yy + rad], fill=spot)


def _narration_box(draw: ImageDraw.ImageDraw, text: str, rect: tuple, spot: tuple | None = None) -> None:
    """White manga narration box, ink border, black text, spot-color offset shadow
    (UI only) — always above the safe-zone floor."""
    x0, y0, x1, y1 = rect
    if spot:
        off = max(3, (x1 - x0) // 160)
        draw.rectangle([x0 + off, y0 + off, x1 + off, y1 + off], fill=spot)
    size_pt = max(24, (x1 - x0) // 22)
    font = _font(size_pt)
    lines = _wrap_lines(draw, text, font, (x1 - x0) * 0.88)
    lh = (font.size + 10) if hasattr(font, "size") else 36
    while len(lines) * lh > (y1 - y0) * 0.92 and size_pt > 14:  # shrink-to-fit: never spill below safe_bottom
        size_pt -= 4; font = _font(size_pt)
        lines = _wrap_lines(draw, text, font, (x1 - x0) * 0.88)
        lh = (font.size + 10) if hasattr(font, "size") else 36
    draw.rectangle(rect, fill=(255, 255, 255), outline=INK, width=max(3, (x1 - x0) // 180))
    y = y0 + max(6, ((y1 - y0) - lh * len(lines)) // 2)
    for line in lines:
        draw.text(((x0 + x1 - draw.textlength(line, font=font)) / 2, y), line, font=font, fill=INK)
        y += lh


def _hook_card(draw: ImageDraw.ImageDraw, text: str, rect: tuple, spot: tuple) -> None:
    """Frame-1 flash card: spot-accent fill, ink border, uppercase bold white text."""
    x0, y0, x1, y1 = rect
    draw.rectangle(rect, fill=spot, outline=INK, width=max(4, (x1 - x0) // 140))
    size = min(max(28, (x1 - x0) // 9), max(14, int((y1 - y0) * 0.62)))
    font = _font(size)
    while size > 12 and draw.textlength(text, font=font) > (x1 - x0) * 0.9:
        size -= 4; font = _font(size)
    draw.text(((x0 + x1 - draw.textlength(text, font=font)) / 2,
               (y0 + y1 - (font.size if hasattr(font, "size") else size)) / 2),
              text, font=font, fill=(255, 255, 255))


def render_video(plan: Plan, frames: list[Path], track: np.ndarray, durations: list[float],
                 out: Path, size: tuple[int, int] = (W, H), fps: int = FPS) -> Path:
    """Manga Panels renderer (only renderer): pure B&W ink panels on warm paper
    (spot color is UI/FX only — hook card, divider bars, particles, katakana SFX,
    end bar), varied full-width layouts per beat, safe-zone narration box,
    frame-1 flash hook card (0-1.8s). No pip insets. Raw frames piped to
    ffmpeg, audio muxed in pass 2."""
    if not (len(frames) == len(plan.shots) == len(durations)):
        raise RuntimeError(f"frames/shots/durations mismatch ({len(frames)}/{len(plan.shots)}/{len(durations)})"
                           " — refusing to render a truncated video")
    import soundfile as sf
    wav = out.with_suffix(".wav")
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), track, SAMPLE_RATE, subtype="PCM_16")

    # Manga Panels is the only renderer (no slideshow fallback): warm paper page,
    # PURE B&W ink panels. Spot color is UI/FX only (hook card, divider bars,
    # particles, katakana SFX, end bar) — never a tint over the artwork.
    Wd, Hd = size
    preset = genre_preset(plan.genre, plan.title)
    spot = tuple(int(preset["spot"][i:i + 2], 16) for i in (1, 3, 5))
    safe_top, safe_bottom = int(Hd * 230 / 1920), int(Hd * 1440 / 1920)
    right_clear = int(Wd * 230 / 1080)
    margin = max(6, int(Wd * 36 / 1080))      # 32-40px outer paper margins at 1080p
    card_h = int(Hd * 70 / 1920)  # flash card sits ABOVE the panel, inside y230-300 safe zone
    hook_rect = (margin, safe_top, Wd - right_clear, safe_top + card_h)
    narr_rect = (margin, int(Hd * 0.675), Wd - margin, min(safe_bottom, int(Hd * 0.75)))
    divider_y = int(Hd * 0.655)  # in the gutter below every layout's panel bottom
    bw = max(2, int(Wd * 4 / 1080))           # 4px ink border at 1080p
    hook_text = (plan.hook_card or _derive_hook_card(plan.shots)).upper()
    # Two passes, not one muxed pipe: ffmpeg -shortest with a stdin video input exits as soon as
    # the short WAV ends, racing the frame writer into a BrokenPipe on fast runners.
    silent = out.with_suffix(".silent.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent)]
    err_file = tempfile.TemporaryFile()  # stderr to file: no pipe deadlock, tail survives exceptions
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_file)
    elapsed = 0.0
    try:
        for i, (shot, img_path, dur) in enumerate(zip(plan.shots, frames, durations)):
            prepared = []
            for kind, rect, off in _panel_layouts(i, len(plan.shots), Wd, Hd):
                src = frames[min(i + off, len(frames) - 1)]  # intro second panel = NEXT shot's image
                rw, rh = rect[2] - rect[0], rect[3] - rect[1]
                zwc, zhc = int(rw * 1.08), int(rh * 1.08)
                ink = _ink_panel(_cover(Image.open(src).convert("RGB"), zwc, zhc))
                prepared.append((kind, rect, ink, zwc, zhc))
            n = max(1, round(dur * fps))
            for f in range(n):  # slow drift across the headroom, direction alternates per beat
                t = f / max(1, n - 1)
                frame = Image.new("RGB", size, PAPER)
                draw = ImageDraw.Draw(frame)
                for kind, rect, ink, zwc, zhc in prepared:  # backdrops behind panels
                    if kind == "eyestrip":  # boiling speed lines (redrawn seeded every 2nd frame ~12fps)
                        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
                        for k, ang in enumerate(range(0, 360, 12)):
                            jitter = (((f // 2) + k) % 3 - 1) * 1.5
                            rad = np.radians(ang + jitter)
                            draw.line([(cx, cy), (cx + int(np.cos(rad) * Wd), cy + int(np.sin(rad) * Hd))],
                                      fill=INK, width=2)
                    elif kind == "impact":  # diagonal beams bursting from the panel's top corners
                        x0, y0, x1, y1 = rect
                        beam_w = max(4, int(Wd * 0.028))
                        draw.line([(x0 + int((x1 - x0) * 0.18), y0), (max(0, x0 - int(Wd * 0.05)), max(0, y0 - int(Hd * 0.09)))],
                                  fill=INK, width=beam_w)
                        draw.line([(x1 - int((x1 - x0) * 0.18), y0), (min(Wd, x1 + int(Wd * 0.05)), max(0, y0 - int(Hd * 0.09)))],
                                  fill=INK, width=beam_w)
                for pi_, (kind, rect, ink, zwc, zhc) in enumerate(prepared):
                    x0, y0, x1, y1 = rect
                    rw, rh = x1 - x0, y1 - y0
                    # panel ink-in: wipe from the right (reading direction) over 0.12s,
                    # second montage panel staggered +0.05s (STYLE SS5)
                    reveal = max(0.0, min(1.0, (f / fps - pi_ * 0.05) / 0.12))
                    if reveal <= 0:
                        continue
                    vw = max(1, int(rw * reveal))
                    cx_off = int((zwc - rw) * (t if i % 2 == 0 else 1 - t))
                    frame.paste(ink.crop((cx_off + rw - vw, (zhc - rh) // 2, cx_off + rw, (zhc - rh) // 2 + rh)),
                                (x1 - vw, y0))
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle([x1 - vw - bw, y0 - bw, x1 + bw, y1 + bw], outline=INK, width=bw)
                    if kind == "impact":  # burst split: panel subdivides as the beat progresses
                        splat = bw * 2
                        if t > 0.30:
                            draw.line([(x0 + rw // 2, y0), (x0 + rw // 2, y1)], fill=INK, width=splat)
                        if t > 0.60:
                            draw.line([(x0 + rw // 2, y0), (x0 + rw // 2, y1)], fill=INK, width=splat)
                            draw.line([(x0, y0 + rh // 2), (x1, y0 + rh // 2)], fill=INK, width=splat)
                        if t > 0.85:
                            for frac in (0.25, 0.75):
                                draw.line([(x0 + int(rw * frac), y0), (x0 + int(rw * frac), y1)],
                                          fill=INK, width=splat)
                main_rect = prepared[0][1]
                _particles(draw, preset["particles"], spot, main_rect, f, i + 1)
                sfx = _sfx_for(i, len(plan.shots))
                if sfx:  # slam-pop: 1.6x -> 1.0x overshoot in first 0.24s of the beat
                    bt = f / fps
                    pop = 1.6 - 0.6 * min(1.0, bt / 0.12) if bt < 0.12 else \
                        (1.08 - 0.08 * (bt - 0.12) / 0.12 if bt < 0.24 else 1.0)
                    _draw_sfx(draw, sfx, main_rect, spot, scale=pop)
                draw.rectangle([margin, divider_y, Wd - margin, divider_y + max(3, int(Hd * 0.008))],
                               fill=spot)  # spot divider bar (UI only)
                if prepared[0][0] == "closing":  # end-card bar
                    ex0, ey0, ex1 = main_rect[0], main_rect[3] + int(Hd * 0.018), main_rect[2]
                    ey1 = ey0 + int(Hd * 0.055)
                    draw.rectangle([ex0, ey0, ex1, ey1], fill=spot, outline=INK, width=bw)
                    font_jp, kana = _font_jp(max(18, int((ey1 - ey0) * 0.58)))
                    label = "つづく TO BE CONTINUED" if kana else "TO BE CONTINUED"
                    tw = draw.textlength(label, font=font_jp)
                    bbox = draw.textbbox((0, 0), label, font=font_jp)
                    th = bbox[3] - bbox[1]
                    draw.text(((ex0 + ex1 - tw) / 2, ey0 + max(0, ((ey1 - ey0) - th) // 2 - bbox[1])),
                              label, font=font_jp, fill=(255, 255, 255))
                _narration_box(draw, shot.narration, narr_rect, spot)
                if i == 0 and elapsed + f / fps < 1.8 and hook_text:  # frame-1 flash, 0.0-1.8s
                    _hook_card(draw, hook_text, hook_rect, spot)
                proc.stdin.write(frame.tobytes())
            elapsed += dur
    except Exception as e:
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()
        err_file.seek(0)
        tail = err_file.read().decode(errors="replace")[-500:]
        err_file.close()
        raise RuntimeError(f"ffmpeg video encode failed: {tail}") from e
    finally:
        try:
            proc.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
    err_file.seek(0)
    err = err_file.read().decode(errors="replace")
    err_file.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg video encode failed: {err[-500:]}")
    mux = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(wav),
                          "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                          "-shortest", str(out)], capture_output=True, text=True)
    silent.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {mux.stderr[-500:]}")
    return out


# ---------------------------------------------------------------- upload (YouTube, resumable; no resume-on-308)
def upload_video(cfg: Config, mp4: Path, title: str, description: str) -> str:
    r = requests.post("https://oauth2.googleapis.com/token", timeout=30, data={
        "client_id": cfg.yt_client_id, "client_secret": cfg.yt_client_secret,
        "refresh_token": cfg.yt_refresh_token, "grant_type": "refresh_token"})
    token = (r.json() or {}).get("access_token") if r.status_code == 200 else None
    if not token:
        raise RuntimeError(f"YouTube token exchange failed: {r.text[:300]}")
    meta = {"snippet": {"title": title[:100], "description": description[:5000], "categoryId": "24",
                        "tags": ["anime", "shorts"]},
            "status": {"privacyStatus": cfg.privacy, "selfDeclaredMadeForKids": False}}
    data = mp4.read_bytes()
    r = requests.post("https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                               "X-Upload-Content-Length": str(len(data)), "X-Upload-Content-Type": "video/mp4"},
                      json=meta, timeout=30)
    url = r.headers.get("Location")
    if r.status_code not in (200, 201) or not url:
        raise RuntimeError(f"upload init -> {r.status_code}: {r.text[:300]}")
    # shortcut: single PUT, no 308-resume — a dropped upload retries tomorrow, not mid-file.
    r = requests.put(url, data=data, headers={"Content-Type": "video/mp4"}, timeout=600)
    vid = (r.json() or {}).get("id")
    if r.status_code not in (200, 201) or not vid:
        raise RuntimeError(f"upload -> {r.status_code}: {r.text[:300]}")
    return vid


# ---------------------------------------------------------------- state (same-day guard only)
def load_state(path: Path = Path("state.json")) -> dict:
    if not path.exists():
        return {"published": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"published": []}
    except (ValueError, OSError) as e:
        quarantine = path.with_name(f"{path.name}.corrupt-{date.today().isoformat()}")
        try:
            path.replace(quarantine)
        except OSError:
            pass
        log.error("state.json corrupt (%s); quarantined to %s, starting empty — "
                  "check for a duplicate upload today", e, quarantine)
        return {"published": []}


def already_today(state: dict, today: str | None = None) -> bool:
    return any(p.get("date") == (today or date.today().isoformat()) for p in state.get("published", []))


def record(state: dict, path: Path, title: str, video_id: str, today: str | None = None) -> None:
    state.setdefault("published", []).append(
        {"date": today or date.today().isoformat(), "title": title, "video_id": video_id})
    tmp = path.with_suffix(".json.tmp")  # atomic: a crash mid-write must not truncate state.json
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _log_quotas(cfg: Config) -> None:
    """Best-effort Code Assist quota snapshot (agent buckets per model).

    NOTE: this tracks IDE/agent requests, NOT image_gen capacity — the 429
    error text ('reset after X') remains the authoritative signal for images.
    Costs no generation quota; failures only warn."""
    if not (cfg.ag_refresh_token and cfg.ag_client_id and cfg.ag_project_id):
        return
    try:
        r = requests.post("https://cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
                          headers={"Authorization": f"Bearer {_ag_token(cfg)}",
                                   "Content-Type": "application/json", "User-Agent": _AG_UA},
                          json={"project": cfg.ag_project_id}, timeout=30)
        if r.status_code != 200:
            log.warning("quota check -> %d", r.status_code)
            return
        watch = {cfg.ag_text_model, cfg.ag_image_model, "gemini-nano-banana-3"}
        for b in (r.json() or {}).get("buckets") or []:
            if b.get("modelId") in watch:
                log.info("quota %s remaining=%.2f reset=%s", b.get("modelId"),
                         float(b.get("remainingFraction", 0)), b.get("resetTime", "?"))
    except Exception as e:  # noqa: BLE001
        log.warning("quota check failed: %s", e)


# ---------------------------------------------------------------- pipeline
def run(*, render_only: bool = False, plan_only: bool = False, cfg: Config | None = None,
        plan_fn=plan_story, image_fn=make_images, tts_fn=None,
        out: Path = Path("output_short.mp4"), frames_dir: Path = Path("build/frames"),
        state_path: Path = Path("state.json")) -> Path:
    cfg = cfg or load_config()
    _log_quotas(cfg)
    today = date.today().isoformat()  # captured once: guard and record must agree across midnight
    state = load_state(state_path)
    if not render_only and not plan_only and already_today(state, today):
        log.info("already published today — stopping (duplicate triggers cost nothing)")
        return out
    try:  # dispatch on arity ONCE: never catch TypeError around the call itself
        _arity = len(inspect.signature(plan_fn).parameters)
    except (TypeError, ValueError):
        _arity = 3
    def _gen(prompt, temperature):
        return plan_fn(cfg, prompt, temperature) if _arity >= 2 else plan_fn(cfg)
    plan, score = improve_plan(cfg, gen_fn=_gen)
    beats = [s.narration for s in plan.shots]
    if plan_only:  # scorecard preview: no gate, no images/TTS/upload
        print(format_scorecard(score, beats))
        return out
    enforce_gate(plan, score)  # before any image/TTS spend
    frames = image_fn(plan, cfg, frames_dir)
    voice = voice_for_plan(plan, cfg)
    log.info("narrator voice %s (genre=%s protagonist=%s)", voice, plan.genre, plan.protagonist_gender)
    clips = (tts_fn or (lambda texts, v: narrate(texts, v)))(
        [s.narration for s in plan.shots], voice)
    preset = genre_preset(plan.genre, plan.title)
    track, durations = build_mix(clips, preset["mood"])  # never dry VO: ducked bed + foley
    log.info("mix: genre=%s spot=%s particles=%s mood=%s (+ foley)",
             preset["genre"], preset["spot"], preset["particles"], preset["mood"])
    render_video(plan, frames, track, durations, out)
    log.info("rendered %s (%.1fs)", out, sum(durations))
    if render_only:
        return out
    desc = "\n\n".join(s.narration for s in plan.shots)
    vid = upload_video(cfg, out, plan.title, desc)
    try:
        record(state, state_path, plan.title, vid, today=today)
    except Exception as e:  # noqa: BLE001 — uploaded but unrecorded: scream the id, then fail loud
        log.error("CRITICAL uploaded-but-unrecorded video %s (title %r): state write failed: %s",
                  vid, plan.title, e)
        raise
    log.info("uploaded https://youtu.be/%s", vid)
    return out
