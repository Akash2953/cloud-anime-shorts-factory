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
import hashlib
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
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from story_scorer import format_scorecard, score_script

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
PAUSE_S = 0.13
TTS_SPEED = 1.08  # Kokoro: 1.2x sounded rushed/robotic to listeners; 1.1x ≈ 140-150 WPM with 0.12s pauses
W, H, FPS = 1080, 1920, 30
VERMILION_HEX, VERMILION = "#DA291C", (218, 41, 28)   # flat unshaded spot, theory pivot spec
INK_101012 = (16, 16, 18)                             # 1-bit G-pen ink after halftone snap
PAPER_CREAM = (244, 240, 230)                         # #F4F0E6 warm cream
HEADROOM_PHRASE = ("framed with generous headroom, full head, hair, and eyes completely inside "
                   "the frame in the upper third, never cropped at the top edge")
HERO_PANEL_STYLE = ("original heavily stylized seinen manga character illustration, recognizable iconic "
                    "silhouette, markings, outfit and pose, " + HEADROOM_PHRASE + ", crisp 1-bit black G-pen ink linework, dense "
                    "Ben-Day halftone dot screentones, warm cream paper #F4F0E6, flat unshaded vermilion "
                    "red #DA291C spot accents only, no soft airbrush glow, no gradients, no text, "
                    "no speech bubbles, no watermark, no panel borders, no screenshot, no manga scan")
SYMBOLIC_PANEL_STYLE = ("original symbolic evidence panel — objects, hands, masks, architecture, diagrams — "
                        "crisp 1-bit black G-pen ink linework, dense Ben-Day halftone dot screentones, warm "
                        "cream paper #F4F0E6, flat unshaded vermilion red #DA291C spot accents only, "
                        "no soft airbrush glow, no gradients, no text, no speech bubbles, no watermark, "
                        "no panel borders, no screenshot, no manga scan")
BPM = 124.0
BED_DB = -19.5                                        # beat bed level under voice (theory mix)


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
# every AG image model the account is entitled to (live retrieveUserQuota 2026-12-17); quota is per-model
DEFAULT_AG_IMAGE_MODELS = ("gemini-nano-banana-3", "gemini-3.1-flash-image")
DEFAULT_AG_TEXT_MODELS = ("gemini-helium-high", "gemini-4-hydrogen-sonar")


@dataclass(frozen=True)
class Config:
    # Provider chain secrets: Antigravity OAuth -> OpenRouter -> Agnes -> NVIDIA NIM
    ag_refresh_token: str = ""
    ag_client_id: str = ""
    ag_client_secret: str = ""
    ag_project_id: str = ""
    ag_text_model: str = ",".join(DEFAULT_AG_TEXT_MODELS)  # comma list: helium then hydrogen
    ag_enabled: bool = True
    ag_image_model: str = "gemini-3.1-flash-image"
    ag_image_fallback_model: str = "gemini-3.1-flash-image"  # env compat; chain tries all ag_image_models
    ag_image_models: tuple = DEFAULT_AG_IMAGE_MODELS         # all AG image models tried in order (per-model quota)
    nvidia_key: str = ""
    nim_enabled: bool = True
    openrouter_key: str = ""
    openrouter_models: tuple = DEFAULT_OPENROUTER_MODELS
    agnes_key: str = ""
    agnes_text_model: str = "agnes-2.5-flash"
    agnes_image_model: str = "agnes-image-2.5-flash"
    gemini_key: str = ""                # direct Gemini API key: same image model, separate quota bucket
    gemini_image_model: str = "gemini-3.1-flash-image"
    cf_token: str = ""                  # Cloudflare Workers AI (free allocation): zero-budget image stage
    cf_account_id: str = ""
    cf_image_model: str = "@cf/black-forest-labs/flux-2-klein-4b"       # symbolic panels (~156 neurons/img)
    cf_hero_image_model: str = "@cf/black-forest-labs/flux-2-dev"       # Beat-1 hero only (~3k neurons/img)
    image_cache_dir: str = ""           # load_config defaults build/image_cache (CI-persisted); "" = off (tests)
    image_api_key: str = ""             # OpenAI-compatible image endpoint (SiliconFlow Kolors free tier)
    image_api_base: str = "https://api.siliconflow.cn/v1"
    image_api_model: str = "Kwai-Kolors/Kolors"
    voice: str = "auto"  # auto = map from (genre, protagonist_gender); a named voice wins
    shots: int = 12
    plan_candidates: int = 3
    privacy: str = "public"
    yt_client_id: str = ""
    yt_client_secret: str = ""
    yt_refresh_token: str = ""
    theory_fetch: bool = False          # load_config() enables from REDDIT_THEORY_FETCH (default on in prod)
    used_theories_path: str = "data/used_theories.json"
    subreddits: tuple = ("Jujutsushi",)  # REDDIT_SUBREDDITS env overrides; expand per series


def load_config() -> Config:
    load_dotenv()
    g = lambda k, d="": os.environ.get(k, d).lstrip("\ufeff").strip()  # noqa: E731
    def _flag_env(key: str) -> bool:
        value = g(key, "true").lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{key} must be true or false")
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
    ag_models = tuple(m.strip() for m in g("ANTIGRAVITY_IMAGE_MODELS").split(",") if m.strip())
    return Config(
        openrouter_key=g("OPENROUTER_API_KEY"),
        openrouter_models=models or DEFAULT_OPENROUTER_MODELS,
        ag_refresh_token=g("ANTIGRAVITY_REFRESH_TOKEN"),
        ag_client_id=g("ANTIGRAVITY_OAUTH_CLIENT_ID"),
        ag_client_secret=g("ANTIGRAVITY_OAUTH_CLIENT_SECRET"),
        ag_project_id=g("ANTIGRAVITY_PROJECT_ID"),
        ag_text_model=g("ANTIGRAVITY_TEXT_MODEL", ",".join(DEFAULT_AG_TEXT_MODELS)) or ",".join(DEFAULT_AG_TEXT_MODELS),
        ag_enabled=_flag_env("ANTIGRAVITY_ENABLED"),
        nvidia_key=g("NVIDIA_API_KEY"),
        nim_enabled=_flag_env("NIM_ENABLED"),
        ag_image_model=g("ANTIGRAVITY_IMAGE_MODEL", "gemini-3.1-flash-image") or "gemini-3.1-flash-image",
        ag_image_fallback_model=g("ANTIGRAVITY_IMAGE_FALLBACK_MODEL", "gemini-3.1-flash-image") or "gemini-3.1-flash-image",
        ag_image_models=ag_models or DEFAULT_AG_IMAGE_MODELS,
        agnes_key=g("AGNES_API_KEY"),
        agnes_text_model=g("AGNES_TEXT_MODEL", "agnes-2.5-flash") or "agnes-2.5-flash",
        agnes_image_model=g("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash") or "agnes-image-2.5-flash",
        gemini_key=g("GEMINI_API_KEY"),
        gemini_image_model=g("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image") or "gemini-3.1-flash-image",
        cf_token=g("CFAI_TOKEN") or g("CF_API_TOKEN"),
        cf_account_id=g("CF_ACCOUNT_ID"),
        cf_image_model=g("CF_IMAGE_MODEL") or "@cf/black-forest-labs/flux-2-klein-4b",
        cf_hero_image_model=g("CF_HERO_IMAGE_MODEL") or "@cf/black-forest-labs/flux-2-dev",
        image_cache_dir=g("IMAGE_CACHE_DIR", "build/image_cache") or "build/image_cache",
        image_api_key=g("SILICONFLOW_API_KEY") or g("IMAGE_API_KEY"),
        image_api_base=(g("IMAGE_API_BASE") or "https://api.siliconflow.cn/v1").rstrip("/"),
        image_api_model=g("IMAGE_API_MODEL") or "Kwai-Kolors/Kolors",
        voice=g("KOKORO_VOICE", "auto") or "auto",
        shots=_int_env("SHOTS_PER_SHORT", 12, 3, 20),
        plan_candidates=_int_env("PLAN_CANDIDATES", 3, 1, 5),
        privacy=privacy,
        yt_client_id=g("YOUTUBE_CLIENT_ID"), yt_client_secret=g("YOUTUBE_CLIENT_SECRET"),
        yt_refresh_token=g("YOUTUBE_REFRESH_TOKEN"),
        theory_fetch=g("REDDIT_THEORY_FETCH", "1").lower() not in ("0", "false", "off", "no"),
        used_theories_path=g("USED_THEORIES_PATH", "data/used_theories.json") or "data/used_theories.json",
        subreddits=tuple(s.strip() for s in g("REDDIT_SUBREDDITS", "Jujutsushi").split(",") if s.strip()) or ("Jujutsushi",),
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
    source_id: str = ""   # reddit/curated theory id this plan was built from (deduped in data/used_theories.json)
    visual_subject: dict | None = None       # {anime_title, character_name, character_visual_spec} (any-series lock)
    tts_pronunciation_map: dict | None = None  # per-script TTS-only respellings {Name: "Phonetic"}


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
    ("Drama", "male"): "am_michael", ("Drama", "female"): "af_nicole", ("Drama", "neutral"): "af_nicole",
    ("Fantasy", "male"): "am_michael", ("Fantasy", "female"): "af_bella", ("Fantasy", "neutral"): "af_bella",
    ("Horror", "male"): "am_fenrir", ("Horror", "female"): "af_nicole", ("Horror", "neutral"): "af_nicole",
    ("Mystery", "male"): "am_michael", ("Mystery", "female"): "af_nicole", ("Mystery", "neutral"): "am_michael",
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


_THEORY_TITLE = re.compile(r"\bwas never\b|\bwhy (did|is|was)\b.*\?|\bwhat was\b.*\breal\b.*\bbefore\b", re.I)


def is_theory_title(title: str) -> bool:
    return bool(_THEORY_TITLE.search(title or ""))


def genre_preset(genre: str = "", title: str = "") -> dict:
    if is_theory_title(title):  # theory pivot: fixed vermilion + 124 BPM beat, whatever the legacy genre
        return {"genre": "Mystery", "spot": VERMILION_HEX, "particles": "sparks", "mood": "theory"}
    name = next((k for k in GENRE_PRESETS if k.lower() == (genre or "").strip().lower()), "")
    if not name:
        name = infer_genre(title)
    preset = dict(GENRE_PRESETS[name])
    alt = preset.pop("alt_spot", None)
    if alt and sum((title or "").encode()) % 2:  # Fantasy: Azure or Gold, deterministic per title
        preset["spot"] = alt
    return {"genre": name, **preset}


_NAMED_IP = re.compile(
    r"\b(sukuna|gojo|megumi|yuji|itadori|nobara|geto|kenjaku|toji|mahito|nanami|mahoraga|"
    r"maki|yuta|choso|higuruma|hakari|kashimo|inumaki|tengen|jogo|todo|rika|"
    r"jujutsu|byakuya|asta|anime screenshot|copyrighted|character face|face)\b",
    re.I)


def _safe_panel_prompt(prompt: str, hero: bool = False, visual_subject: dict | None = None, use_evidence_lock: bool = True) -> str:
    """Visual lock: Beat 1 injects the structured subject (any series); later panels stay symbolic
    with an explicit no-unrelated-faces clause. Screenshot/scan wording always stripped."""
    cleaned = re.sub(r"\s+", " ", _NAMED_IP.sub("", prompt or "")).strip(" .")
    vs = visual_subject or {}
    name = re.sub(r"\s+", " ", str(vs.get("character_name") or "")).strip()
    title = re.sub(r"\s+", " ", str(vs.get("anime_title") or "")).strip()
    spec = re.sub(r"\s+", " ", str(vs.get("character_visual_spec") or "")).strip()
    evidence = re.sub(r"\s+", " ", str(vs.get("evidence_visual_spec") or "")).strip()
    if hero:
        lock = (f"Original seinen manga illustration of {name} from {title}, {spec}. "
                if name and title else "")
        return f"{lock}{HERO_PANEL_STYLE}. {cleaned}" if cleaned else f"{lock}{HERO_PANEL_STYLE}"
    guard = (f"NO unrelated characters or random human faces — focus strictly on the symbolic object, "
             f"eyes, hands, seal, or environment from {title or 'the series'}.")
    evidence_lock = f"Canonical evidence appearance: {evidence}. " if (evidence and use_evidence_lock) else ""
    return (f"{SYMBOLIC_PANEL_STYLE}. {guard} {evidence_lock}{cleaned}" if cleaned
            else f"{SYMBOLIC_PANEL_STYLE}. {guard} {evidence_lock}".rstrip())


def _derive_hook_card(beats: list) -> str:
    words = [s.narration for s in beats]
    first = (words[0].split() if words else [])[:4]
    return " ".join(first).upper().strip(".,!?")


def _sanitize_script_text(text: str) -> str:
    """Collapse whitespace and duplicate punctuation (e.g. 'canon,.' -> 'canon,')
    for narration, TTS input, and caption display."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*[.!?]+", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])\s*[,;:]+", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\1+", r"\1", cleaned)
    return cleaned


def parse_plan(text: str) -> Plan:
    """JSON reply -> Plan. Raises ValueError on anything unusable; caller aborts the run."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Antigravity intermittently emits trailing commas (live run 49265860054: candidate 2
        # fell through to slow OpenRouter). One tolerant retry before giving up on the reply.
        data = json.loads(re.sub(r",(\s*[}\]])", r"\1", text))
    raw_shots = [s for s in data.get("shots") or [] if isinstance(s, dict)]
    shots = [Shot(_sanitize_script_text(str(s.get("narration", "")))[:220],
                  str(s.get("image_prompt", "")).strip()[:500],
                  s.get("character") is True)  # strict: JSON string "false" must not become a character shot
             for s in raw_shots]
    usable = [s for s in shots if s.narration and s.image_prompt and len(s.narration.split()) <= 20]
    # structured visual lock (any series): sanitized, length-capped, dict-only
    vs_raw = data.get("visual_subject") if isinstance(data.get("visual_subject"), dict) else {}
    visual_subject = {
        "anime_title": str(vs_raw.get("anime_title") or "").strip()[:60],
        "character_name": str(vs_raw.get("character_name") or "").strip()[:60],
        "character_visual_spec": str(vs_raw.get("character_visual_spec") or "").strip()[:220],
        "evidence_visual_spec": str(vs_raw.get("evidence_visual_spec") or "").strip()[:220],
    }
    if not any(visual_subject.values()):
        visual_subject = None
    pron_raw = data.get("tts_pronunciation_map") if isinstance(data.get("tts_pronunciation_map"), dict) else {}
    pronunciation = {str(k).strip()[:30]: str(v).strip()[:40] for k, v in list(pron_raw.items())[:20]
                     if str(k).strip() and str(v).strip()}
    # hybrid visuals: ALWAYS shot 1 (Beat 1, 0-3.2s) as the character hook panel, later panels symbolic
    usable = [Shot(s.narration, _safe_panel_prompt(s.image_prompt, hero=(i == 0), visual_subject=visual_subject, use_evidence_lock=(i in (1, 4, 7))), i == 0)
              for i, s in enumerate(usable)]
    if len(usable) != len(raw_shots):
        log.warning("parse_plan dropped %d/%d unusable shot(s)", len(raw_shots) - len(usable), len(raw_shots))
    shots = usable[:20]
    if len(shots) < 3:
        raise ValueError(f"plan has only {len(shots)} usable shot(s), need >= 3")
    word_count = sum(len(s.narration.split()) for s in shots)
    if not 65 <= word_count <= 75:
        raise ValueError(f"plan has {word_count} spoken words, need 65-75 for a 26-30s runtime")
    title = str(data.get("title", "")).strip()
    if not title:
        raise ValueError("plan has no title")
    if len(title) > 40:
        raise ValueError(f"plan title is {len(title)} characters, max 40")
    genre = str(data.get("genre", "")).strip()
    if not any(k.lower() == genre.lower() for k in GENRE_PRESETS):
        genre = infer_genre(title + " " + " ".join(s.narration for s in shots))
    card_words = [w for w in str(data.get("hook_card", "")).upper().split() if len(w) <= 24]
    hook_card = " ".join(card_words[:5]) if len(card_words) >= 3 else _derive_hook_card(shots)
    gender = str(data.get("protagonist_gender", "")).strip().lower()
    if gender not in ("male", "female", "neutral"):
        gender = "neutral"
    character = (str(data.get("character", "")).strip()
                 or ((visual_subject or {}).get("character_visual_spec") or ""))
    _validate_canon_lock(shots, _load_canon_facts(), title)
    return Plan(title, character, shots, genre, hook_card, gender,
                str(data.get("source_id") or data.get("theory_id") or "").strip(),
                visual_subject, pronunciation or None)


_CANON_FACTS_PATH = Path("canon_facts.json")


def _load_canon_facts() -> dict | None:
    """Load canon_facts.json — the mandatory pre-script fact lock. Missing/invalid file
    degrades gracefully (warns) rather than blocking an unkeyed local run; prod CI fails
    loudly on a missing file via the gate below."""
    try:
        return json.loads(_CANON_FACTS_PATH.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 — missing file must not kill planning offline
        log.warning("canon_facts.json unavailable (%s); proceeding without canon lock", e)
        return None


def _validate_canon_lock(shots: list[Shot], facts: dict | None, title: str) -> None:
    """Reject any narration/image prompt that violates exact canon facts or forbidden
    continuity breaks before images/TTS are paid for."""
    if not facts:
        return
    forbid = [b.lower() for b in facts.get("forbidden_continuity_breaks", [])]
    forbidden_tokens = ("robotic", "prosthetic", "cyborg", "metal hand", "steel hand")
    for s in shots:
        blob = f"{s.narration} {s.image_prompt}".lower()
        if any(tok in blob for tok in forbidden_tokens):
            raise RuntimeError(
                f"canon lock violated: '{s.narration[:80]}' references a non-canon prosthetic/robotic "
                "prop — canon prop is the wooden Vibraslap (Todo's correct prop)")
        bad_break = next((b for b in forbid if b in blob), None)
        if bad_break:
            raise RuntimeError(
                f"canon lock violated: '{s.narration[:80]}' contains a forbidden continuity break: {bad_break!r}")


PROMPT = """\
Write one 26-30 second Canon-Contradiction theory Short (65-75 spoken words) about the anime and
character in the THEORY SOURCE block (any series: Jujutsu Kaisen, One Piece, Dr. Stone, ...)
as JSON only, no prose outside the JSON. NOT What-If fanfic, NOT shipping, NOT a power-scaling list.
Narrator tone: a calm, low, ominous mystery storyteller addressing the viewer — measured and
skeptical, never sing-song, bright, or children's storybook.
Title under 40 characters, one of: "[Character] Was NEVER [Canon Assumption]",
"Why Did [Character] [Contradict Canon Detail]?", or
"What Was [Character]'s Real [Power/Identity] Before [Event]?".
5 spoken groups mapped onto exactly {n} shots in this order:
  Beat 1 (0-4s): natural, punchy direct-address or contradiction hook in 6-11 words
  that confirms the title subject and names a tension word or digit chapter (e.g.
  "You read Mahoraga's wheel backwards in Shinjuku." or "Every fan missed what Chapter 79
  actually proved about Mahito."). NEVER force awkward synthetic question grammar like
  "You missed why X was never Y?" — write natural spoken English.
  Beat 2 (4-10s): the specific canon evidence everyone missed (digit chapter, named place/scene).
  Beat 3 (10-18s): the Reddit theory's core deduction as punchy spoken lore grounded in the
  thread's actual chapter facts — never essay-outline filler (ban "Step one:", "Step two:",
  "examine...", "notice..."; write like a person arguing online, not a school essay).
  Beat 4 (18-24s): the twist/implication reframing a major scene, ending with 3 rapid punchlines.
  Beat 5 (24-30s): ONE debate-trigger line that repeats a content word from beat 1 and poses a
           topic-specific question (e.g. "Did the author plan X from the start, or is it a retro-fit?")
           — never reuse the template "Did Gege plan … from Chapter 1?"
  that repeats a content word from beat 1.
{{"title": "...", "genre": "Mystery", "protagonist_gender": "<male|female|neutral>",
  "hook_card": "<3-5 UPPERCASE words flashed on frame 1, e.g. NEVER ONE PERSON>",
  "character": "<one-line original appearance: iconic silhouette, markings, outfit, pose>",
  "visual_subject": {{"anime_title": "<exact series name, e.g. Jujutsu Kaisen>",
                     "character_name": "<primary character, e.g. Monkey D. Luffy>",
                     "character_visual_spec": "<1 concise line: exact hairstyle/color, iconic eyes or accessory, scars/markings, signature outfit/weapon>",
                     "evidence_visual_spec": "<1 concise line: the exact canonical evidence object(s) from the THEORY SOURCE and their distinctive shape/material, e.g. golden eight-handled ritual dharma wheel with eight projecting handles>"}},
  "tts_pronunciation_map": {{"Gege": "Geh-geh", "Sukuna": "Soo-koo-nah"}},
  "source_id": "<reddit/curated theory id from the THEORY SOURCE block, or empty>",
  "shots": [{{"narration": "<1-2 short spoken sentences>",
               "image_prompt": "<scene>",
               "character": true/false}}]}}
Visual lock (any series): shot 1 (Beat 1, 0-3.2s) is ALWAYS the character hook panel — its prompt
must read "Original seinen manga illustration of {{character_name}} from {{anime_title}},
{{character_visual_spec}}", framed with generous headroom, full head, hair, and eyes completely
inside the frame in the upper third (character=true only there). Every later shot is a symbolic
evidence panel (objects, hands, masks, seals, architecture, diagrams, one wide eye strip) ending
with "NO unrelated characters or random human faces — focus strictly on the symbolic object, eyes,
hands, seal, or environment from {{anime_title}}." Style for all: 1-bit G-pen ink, dense Ben-Day
halftone, warm cream #F4F0E6, flat vermilion #DA291C spot accents only, no airbrush glow,
no gradients, no text, no speech bubbles, never a screenshot or scan. Every image_prompt is a
DISTINCT composition. tts_pronunciation_map: return a hyphenated respelling for EVERY Japanese
proper noun spoken in the narration (TTS only; on-screen text keeps normal spelling).
Exactly {n} shots, every beat directly causing the next (because/then) — NEVER insert
disconnected filler fragments ("Shadows crawl.", "Run.", "Panic.") to vary length.
HARD RULE: every beat MUST be a complete, grammatically finished sentence of 5-16 words
(NEVER chop a sentence mid-clause to hit a word count, and NEVER pad with 1-2 word filler
fragments like "It remembered." or "They split."). Total script: 65-75 spoken words.
Group targets for exactly {n} shots across a 26‑30s runtime (~65‑75 spoken words total):
 Beat 1 (~0‑4s, shot 1, 6‑11w) hook opens mid‑tension with a tension word or digit chapter.
 Beat 2 (~4‑10s, shots 2‑3, ~16w) canon evidence (digit chapter + named place/scene).
 Beat 3 (~10‑18s, shots 4‑6, ~22w) theory deduction grounded in source facts.
 Beat 4 (~18‑24s, shots 7‑10, ~18w) twist reframe + 3 rapid punchlines.
 Beat 5 (~24‑30s, shots 11‑12, ~10w) topic‑specific debate trigger, repeats one beat‑1 content word.
 Include at least 5 concrete markers in total: digit numbers, proper names, named places.
 Shot 1 opens mid‑tension — never weather, scenery, or greeting. Never open with "You missed why…".
 Lock ONE point of view (all I/my or all she/he) across every beat.
Use natural contractions (don't, can't, didn't, couldn't, won't, I'd)
at least 2-3 times across the script so narration sounds spoken, not formal prose.
CONSISTENCY CHECK before answering: verify physical and plot consistency across beats —
no impossible details (a headless passenger smiling), a character's state (voiceless,
injured, locked out) persists until the story resolves it, every object/ability used was
established earlier, and never claim a rule protected the protagonist if they broke it.
CANON GROUNDING (hard): cite only chapters, scenes and facts that appear in the THEORY SOURCE block —
never invent a chapter number, place or scene; if the source names no chapter, refer to the scene by
character/place without a digit chapter (this killed the Chapter 053 hallucination).
PROOF-FIRST PANELS: panels 2+ must depict the recognizable named evidence from the source (the
character's scars or bandages, the seal, the weapon, the named place) — never abstract filler objects
(vases, generic doors, empty boxes).
EVIDENCE APPEARANCE LOCK & VISUAL VARIETY (hard): set visual_subject.evidence_visual_spec to the
exact canonical evidence object from the THEORY SOURCE with exact shape/material (e.g. hollow circular
ring with empty center, zero spokes, and 8 ball-tipped radial handles; or fleshy stone cube with ONE
large eye per face and stitches). Use that primary evidence object on AT MOST 3-4 proof panels —
for all other panels depict the specific story beat (battle aftermath, character silhouettes/eyes,
shattering barriers, subway/city environment) so the Short never spams one object across every frame."""


# ------------------------------------------------- Antigravity OAuth (stage 1)
# shortcut: fixed consumer CLI user-agent; upgrade to the release-feed lookup if Google rejects it.
_AG_UA = ("antigravity/cli/1.6.2 (aidev_client; os_type=linux; arch=arm64; "
          "cl=1050352594; auth_method=consumer)")
_AG_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
_token_cache: dict = {}


def _ag_token(cfg: Config) -> str:
    if (_token_cache.get("refresh") == cfg.ag_refresh_token
            and _token_cache.get("client_id") == cfg.ag_client_id
            and _token_cache.get("token")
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
    _token_cache.update(refresh=cfg.ag_refresh_token, client_id=cfg.ag_client_id, token=token,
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
            "Accept": "text/event-stream", "User-Agent": _AG_UA,
            "X-Aicode-Account-Track": "consumer"}, json={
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
    models = [m.strip() for m in cfg.ag_text_model.split(",") if m.strip()] or list(DEFAULT_AG_TEXT_MODELS)
    errors = []
    for model in models:
        try:
            body = _ag_stream(cfg, model, {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature}}, "agent", timeout=180)
            return parse_plan(_body_text(body))
        except Exception as e:  # noqa: BLE001 — try the next configured Antigravity model
            errors.append(f"{model}: {e}")
            log.warning("antigravity %s failed (%s); trying next model", model, e)
    raise RuntimeError("; ".join(errors) or "no Antigravity text models configured")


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


_NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
_NIM_MODELS = (
    {"name": "nemotron", "model": "nvidia/nemotron-3-ultra-550b-a55b",
     "extra": {"chat_template_kwargs": {"enable_thinking": True, "medium_effort": True}}},
    {"name": "nemotron-3.5-super", "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
     "extra": {"chat_template_kwargs": {"enable_thinking": True}}},
)


def _plan_nim(cfg: Config, prompt: str, temperature: float) -> Plan:
    """Direct NVIDIA NIM text stage (OpenAI-compatible SSE) — fallback when AG fails."""
    if not cfg.nvidia_key:
        raise RuntimeError("NVIDIA_API_KEY not set")
    headers = {"Authorization": f"Bearer {cfg.nvidia_key}", "Content-Type": "application/json",
               "Accept": "text/event-stream"}
    last = "no usable response"
    for model in _NIM_MODELS:
        for attempt in range(1, 4):
            payload = {"model": model["model"], "messages": [{"role": "user", "content": prompt}],
                       "temperature": temperature, "max_tokens": 16384, "stream": True,
                       **model["extra"]}
            try:
                r = requests.post(_NIM_URL, headers=headers, json=payload, stream=True,
                                  timeout=(15, 90))
            except requests.RequestException as e:
                last = f"{model['name']} request failed ({type(e).__name__})"
                if attempt < 3:
                    time.sleep(min(5 * (2 ** (attempt - 1)), 60))
                continue
            with r:
                if r.status_code != 200:
                    last = f"{model['name']} returned HTTP {r.status_code}"
                    retryable = r.status_code == 429 or r.status_code == 503 or r.status_code >= 500
                    if retryable and attempt < 3:
                        time.sleep(min(5 * (2 ** (attempt - 1)), 60))
                        continue
                    break
                parts = []
                for raw in r.iter_lines():
                    line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw or "").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data in ("", "[DONE]"):
                        continue
                    try:
                        choice = (json.loads(data).get("choices") or [{}])[0]
                        token = (choice.get("delta") or {}).get("content") or ""
                    except (ValueError, AttributeError, IndexError, TypeError):
                        continue
                    if isinstance(token, str):
                        parts.append(token)
                text = "".join(parts).strip()
                if text:
                    try:
                        return parse_plan(text)
                    except ValueError as e:
                        last = f"{model['name']} returned an unusable plan: {e}"
                        break
                last = f"{model['name']} returned no usable text"
                if attempt < 3:
                    time.sleep(min(5 * (2 ** (attempt - 1)), 60))
    raise RuntimeError(f"NIM planning failed: {last}")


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


def _research_seeds_block(path: Path = Path("data/research_seeds.json")) -> str:
    """Winner-pattern guidance written by tools/research.py (yt-viral ranking + rea-video
    dissection); '' when absent/empty so planning works without a research refresh."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — missing/corrupt seeds must never block planning
        return ""
    lines = [f"- {g}" for g in (data.get("guidance") or []) if str(g).strip()]
    for w in (data.get("winners") or [])[:5]:
        lines.append(f"- {w.get('multiple', '?')}x winner ({w.get('formula', 'Unclassified')}): "
                     f"{str(w.get('title') or '')[:80]}")
    return "\n".join(lines)[:1800]


def build_upload_text(plan: Plan) -> tuple[str, list[str]]:
    """yt-seo upload text: description is ONLY the clean 2-line search snippet (hook +
    evidence beat) plus 5-6 targeted hashtags; returns a 12-tag disambiguation list
    (proper names/spellings, never a wall of unrelated tags or the script pasted twice)."""
    beats = [_sanitize_script_text(s.narration) for s in plan.shots if s.narration.strip()]
    first = beats[0] if beats else plan.title
    second = beats[1] if len(beats) > 1 else plan.title
    vs = plan.visual_subject or {}

    hashtags: list[str] = []

    def _add_hash(tag: str) -> None:
        slug = re.sub(r"[^A-Za-z0-9]", "", tag)
        if slug and len(hashtags) < 6 and slug.lower() not in {h.lower() for h in hashtags}:
            hashtags.append(slug)

    for cand in (vs.get("anime_title"), vs.get("character_name"), plan.genre,
                 "AnimeShorts", "AnimeTheory", "AnimeLore"):
        if cand:
            _add_hash(str(cand))
    for cand in ("Anime", "Manga", "AnimeEdit", "MangaEdit", "AnimeCommunity"):
        if len(hashtags) >= 5:
            break
        _add_hash(cand)
    desc = "\n".join([first, second, "", " ".join(f"#{h}" for h in hashtags[:6])])

    tags: list[str] = []
    stopwords = {
        "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "by",
        "for", "from", "with", "as", "is", "are", "was", "were", "be", "been",
        "being", "do", "does", "did", "have", "has", "had", "can", "could", "will",
        "would", "should", "may", "might", "must", "not", "no", "never", "why",
        "what", "how", "when", "where", "who", "which", "this", "that", "these",
        "those", "it", "its", "he", "she", "they", "we", "you", "i", "his", "her",
        "their", "our", "your", "my", "so", "if", "then", "than", "before", "after",
        "about", "into", "over", "under", "again", "just", "only", "also", "too",
        "very", "one", "two", "three", "first", "last", "new", "real", "true",
        "chapter", "chapters", "episode", "episodes", "vol", "volume", "part",
        "times", "time", "second", "seconds", "swap", "swaps", "break", "breaks",
        "actually", "really",
    }

    def _add(tag: str) -> None:
        tag = re.sub(r"\s+", " ", tag).strip(" .,!?;:\"'")
        if re.search(r"['’]s$", tag, flags=re.I):
            return
        if not tag or tag.lower() in stopwords:
            return
        if len(tags) < 12 and tag.lower() not in {t.lower() for t in tags}:
            tags.append(tag)

    for cand in (vs.get("anime_title"), vs.get("character_name")):
        if cand:
            _add(str(cand))
    def _tag_name(raw_tok: str) -> str | None:
        clean = raw_tok.strip(".,!?;:\"'")
        if re.search(r"['’]s$", clean, flags=re.I):
            return None
        if (len(clean) >= 3 and clean[:1].isupper() and not clean.isupper()
                and clean.lower() not in stopwords):
            return clean
        return None

    for text in beats:
        for sent in re.split(r"[.!?]+", text):
            toks = sent.split()
            i = 0
            while i < len(toks):
                name = _tag_name(toks[i])
                if name is None:
                    i += 1
                    continue
                j = i + 1
                while j < len(toks) and not re.search(r"[.,!?;:]$", toks[j - 1]):
                    nxt = _tag_name(toks[j])
                    if nxt is None:
                        break
                    j += 1
                if j - i >= 2:
                    _add(" ".join(t.strip(".,!?;:\"'") for t in toks[i:j]))
                    i = j
                elif i > 0:  # mid-sentence single capitals = names/places people search
                    _add(name)
                    i += 1
                else:  # don't tag a sentence-initial ordinary word unless part of a multi-word name
                    i += 1
    for base in ("anime", "anime shorts", "anime theory", "manga", "anime edit",
                 "manga edit", "anime lore", "anime community", "anime explained",
                 "anime breakdown", "anime recap", "anime discussion"):
        if len(tags) >= 12:
            break
        _add(base)
    return desc[:5000], tags


def plan_story(cfg: Config, prompt: str | None = None, temperature: float = 0.9) -> Plan:
    """TEXT provider sequence Antigravity -> OpenRouter -> Agnes -> NIM; first usable plan wins.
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
    seeds = _research_seeds_block()
    if seeds and "RESEARCH SEEDS" not in prompt:
        prompt += ("\n\nRESEARCH SEEDS (data/research_seeds.json — measured patterns from "
                   "outlier competitor Shorts via yt-viral + rea-video dissection; adapt the "
                   "structure/timing, never copy footage or claims unverified by the source):\n" + seeds)
    errors = []
    stages = ([("antigravity", _plan_antigravity)] if cfg.ag_enabled else [])
    stages += [("openrouter", _plan_openrouter), ("agnes", _plan_agnes)]
    if cfg.nim_enabled:
        stages.append(("nim", _plan_nim))
    for name, fn in stages:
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


def improve_plan(cfg: Config, gen_fn=None, theory: dict | None = None) -> tuple[Plan, dict]:
    """Best-of-N candidates scored locally, then score-guided repair rounds.

    gen_fn(prompt|None, temperature) -> Plan; defaults to the real provider chain.
    Returns (best_plan, best_score). Repair triggers while overall < 75 or any
    dimension < 60, injecting the weakest dimension's detail + fix_hint.
    When cfg.theory_fetch is on (prod load_config), one deduped Reddit/curated
    theory is selected once and injected into every candidate/repair prompt.
    """
    state_path = Path("state.json")
    if theory is None and cfg.theory_fetch:
        try:
            from reddit_theories import select_theory
            theory = select_theory(Path(cfg.used_theories_path), subs=list(cfg.subreddits) or None,
                                   state_path=state_path)
            if theory:
                log.info("theory source: r/%s %r", theory.get("subreddit"), theory.get("title"))
            else:
                log.warning("no unused theory left — planner will pick a fresh topic")
        except Exception as e:  # noqa: BLE001 — source failure must never block planning
            log.warning("theory fetch failed (%s); planning ungrounded", e)
            theory = None
    theory_block = ""
    used_keys: set[str] = set()
    topic_key_fn = None
    if cfg.theory_fetch:  # hard uniqueness: ban every already published topic in every prompt
        try:
            from reddit_theories import published_topics, topic_key, used_topics_block
            topic_key_fn = topic_key
            used_keys = {topic_key(t) for t in published_topics(Path(cfg.used_theories_path), state_path)}
            theory_block += used_topics_block(Path(cfg.used_theories_path), state_path)
        except Exception:  # noqa: BLE001
            pass
    if theory:
        try:
            from reddit_theories import theory_prompt_block
            theory_block = theory_prompt_block(theory) + theory_block
        except Exception:  # noqa: BLE001
            pass
    gen_fn = gen_fn or (lambda prompt, temp: plan_story(cfg, prompt, temp))
    best_plan, best_score = None, None
    def _rank(s: dict) -> tuple:
        # A gate-passing 74 beats a gate-failing 82: rank by (passes_gate, overall).
        passes = s["overall"] >= 70 and min(d["score"] for d in s["dimensions"].values()) >= 55
        return (passes, s["overall"])
    def consider(plan: Plan) -> dict | None:
        nonlocal best_plan, best_score
        if used_keys and topic_key_fn and topic_key_fn(plan.title) in used_keys:
            log.warning("candidate %r reuses a published topic — rejected", plan.title)
            return None
        # Clean whitespace/punctuation without ever chopping sentences mid-clause or padding blanks
        for shot in plan.shots:
            if shot.narration:
                cleaned = _sanitize_script_text(shot.narration)
                if cleaned and cleaned[-1] not in ".!?,:;":
                    cleaned += "."
                shot.narration = cleaned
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
        plan = generate(PROMPT.format(n=cfg.shots) + theory_block, _CANDIDATE_TEMPS[i % len(_CANDIDATE_TEMPS)])
        if plan is not None:
            consider(plan)
    if best_plan is None:
        raise RuntimeError("every candidate reused a published topic — refusing duplicate short")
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
            PROMPT.format(n=cfg.shots) + theory_block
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
    if best_plan is not None:  # per-dimension + yt-script hookscore verdict for the shipped plan
        from story_scorer import hook_score as _hook_score
        _hs = _hook_score(best_plan.shots[0].narration if best_plan.shots else "")
        log.info("scorecard %s: %s | HOOK-dim %s | hookscore %s %s (weakest %s, formula %s)",
                 best_plan.title,
                 " ".join(f"{k}={v['score']}" for k, v in best_score["dimensions"].items()),
                 best_score["dimensions"]["HOOK"]["score"], _hs["verdict"], _hs["band"],
                 _hs["weakest"], _hs["formula"] or "none")
    if theory and best_plan is not None and not best_plan.source_id:
        best_plan.source_id = str(theory.get("id") or "")  # run() marks it used after a good render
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
                             "imageConfig": {"aspectRatio": "9:16", "imageSize": "1K"}}},
        "image_gen", timeout=300)
    for part in (((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []):
        inline = (part.get("inlineData") or {}) if isinstance(part, dict) else {}
        if inline.get("data"):
            return base64.b64decode(inline["data"])
    raise RuntimeError("Antigravity image returned no image part")


def _gemini_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    """Direct Gemini API image stage (Antigravity -> Gemini -> Agnes): same flash-image
    model family as Antigravity but billed against the API key's own quota bucket, so an
    exhausted Antigravity project quota (429 QUOTA_EXHAUSTED, ~69h) doesn't force Agnes."""
    if not cfg.gemini_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    parts: list[dict] = []
    if reference:
        parts.append({"inlineData": {"mimeType": _mime(reference),
                                     "data": base64.b64encode(reference).decode()}})
    parts.append({"text": prompt})
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini_image_model}:generateContent",
        timeout=300, headers={"x-goog-api-key": cfg.gemini_key, "Content-Type": "application/json"},
        json={"contents": [{"role": "user", "parts": parts}],
              "generationConfig": {"responseModalities": ["IMAGE"],
                                   "imageConfig": {"aspectRatio": "9:16", "imageSize": "1K"}}})
    if r.status_code != 200:
        raise RuntimeError(f"Gemini image -> {r.status_code}: {r.text[:300]}")
    for part in (((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []):
        inline = ((part.get("inlineData") or part.get("inline_data") or {})) if isinstance(part, dict) else {}
        if inline.get("data"):
            return base64.b64decode(inline["data"])
    raise RuntimeError("Gemini image returned no image part")


def _cf_attempt(cfg: Config, model: str, prompt: str) -> bytes:
    url = f"https://api.cloudflare.com/client/v4/accounts/{cfg.cf_account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {cfg.cf_token}"}
    if "flux-2" in model:  # multipart form (dev changelog shape); files=(None,val) = plain fields
        dev = "dev" in model
        fields = {"prompt": (None, (prompt or "")[:2000]),
                  "width": (None, "1024" if dev else "768"),
                  "height": (None, "1024" if dev else "1344")}
        if dev:
            fields["steps"] = (None, "20")
        r = requests.post(url, timeout=300, headers=headers, files=fields)
    else:
        r = requests.post(url, timeout=300, headers={**headers, "Content-Type": "application/json"},
                          json={"prompt": (prompt or "")[:2000], "steps": 4})
    if r.status_code != 200:
        raise RuntimeError(f"Cloudflare image -> {r.status_code}: {r.text[:300]}")
    if (r.headers.get("content-type") or "").startswith("image/"):
        return r.content
    body = r.json() or {}
    b64 = body.get("image") or ((body.get("result") or {}).get("image") if isinstance(body.get("result"), dict) else None)
    if not b64:
        raise RuntimeError("Cloudflare image returned no image payload")
    if "," in b64 and b64.startswith("data:"):  # strip data URI prefix
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64)


def _cf_image(cfg: Config, prompt: str, reference: bytes | None, hero: bool = False) -> bytes:
    """Cloudflare Workers AI (free 10k Neurons/day): FLUX.2-klein-4b for symbolic panels
    (portrait 768x1344, ~156 neurons/img) and FLUX.2-dev for the Beat-1 hero only
    (1024x1024 @20 steps, ~3k neurons) — a full run costs ~4.7k of the daily allocation.
    FLUX.2-dev safety-flags named-character prompts (400/3030, live run 49273591423), so a
    flagged attempt retries the next Cloudflare model down (dev -> klein-4b -> schnell)
    instead of falling out of the stage to Agnes. Txt2img only; reference ignored.
    Responses are {"image": <base64>} JSON or binary — handle both."""
    if not (cfg.cf_token and cfg.cf_account_id):
        raise RuntimeError("CFAI_TOKEN/CF_ACCOUNT_ID not set")
    models = [cfg.cf_hero_image_model if hero else cfg.cf_image_model,
              cfg.cf_image_model,
              "@cf/black-forest-labs/flux-1-schnell"]
    seen: list[str] = []
    last: Exception | None = None
    for model in models:
        if model in seen:
            continue
        seen.append(model)
        try:
            return _cf_attempt(cfg, model, prompt)
        except Exception as e:  # noqa: BLE001 — flagged/failed attempt: next CF model down
            last = e
            log.warning("cloudflare %s failed (%s); trying next CF model", model, e)
    raise RuntimeError(f"all Cloudflare image models failed: {last}")


def _openai_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    """OpenAI-compatible image stage (default SiliconFlow Kolors, listed free per image):
    POST {base}/images/generations, b64_json or URL response (URLs expire fast — fetch now)."""
    if not cfg.image_api_key:
        raise RuntimeError("SILICONFLOW_API_KEY/IMAGE_API_KEY not set")
    r = requests.post(f"{cfg.image_api_base}/images/generations", timeout=300,
                      headers={"Authorization": f"Bearer {cfg.image_api_key}",
                               "Content-Type": "application/json"},
                      json={"model": cfg.image_api_model, "prompt": (prompt or "")[:2000]})
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI-compat image -> {r.status_code}: {r.text[:300]}")
    first = ((r.json() or {}).get("data") or [{}])[0]
    if first.get("b64_json"):
        return base64.b64decode(first["b64_json"])
    if first.get("url"):
        return _fetch_image_url(first["url"])
    raise RuntimeError("OpenAI-compat image returned no image payload")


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


_sleep = time.sleep  # patchable in tests


def _ag_image_retry(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    """Antigravity with backoff retries on SHORT-window quota rejections (the bucket
    refills in minutes — Dec 13 log: success landed between 429s) and one retry on an
    empty SSE stream. Long-window exhaustion (reset >60m or unparseable) never retries;
    it latches in _shot_image_named instead."""
    for attempt, delay in enumerate((0, 15, 45)):
        if delay:
            _sleep(delay)
        try:
            return _ag_image(cfg, prompt, reference)
        except Exception as e:  # noqa: BLE001 — re-raise unless short-window quota/empty stream
            low = str(e).lower()
            short = ("quota" in low or "exhausted your capacity" in low) \
                and (_reset_minutes(low) or 999) <= 60
            empty = "no usable parts" in low and attempt == 0
            if attempt == 2 or not (short or empty):
                raise


def _ag_image_chain(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    """Try every AG image model in order (primary, then all ag_image_models, then the legacy
    fallback): quota is per-model (429 says "on this model"), so each is its own bucket."""
    models: list[str] = []
    for m in (cfg.ag_image_model, *cfg.ag_image_models, cfg.ag_image_fallback_model):
        m = (m or "").strip()
        if m and m not in models:
            models.append(m)
    errors: list[Exception] = []
    for i, model in enumerate(models):
        try:
            return _ag_image_retry(replace(cfg, ag_image_model=model), prompt, reference)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            if i == len(models) - 1:
                # Latch the whole provider off only when every model hit quota; preserve a
                # non-quota primary error so make_images' bare-prompt retry can still reach it.
                if all(("quota" in str(err).lower() or "exhausted your capacity" in str(err).lower())
                       for err in errors):
                    raise
                raise next(err for err in errors
                           if "quota" not in str(err).lower()
                           and "exhausted your capacity" not in str(err).lower())
            log.warning("antigravity %s failed (%s); falling back to %s", model, e, models[i + 1])


def _reset_minutes(msg: str) -> int | None:
    """Parse 'reset after 69h15m40s' / '42m35s' from a quota error; None if unparseable."""
    m = re.search(r"reset after\s+(?:(\d+)h)?\s*(?:(\d+)m)?", msg or "")
    if not m or not (m.group(1) or m.group(2)):
        return None
    return int(m.group(1) or 0) * 60 + int(m.group(2) or 0)


_ag_quota_dead = False  # latched on first Antigravity 429-quota; reset per make_images run
_gemini_quota_dead = False  # same latch for the direct Gemini stage (zero-quota keys 429 per shot)


def _shot_image_named(cfg: Config, prompt: str, reference: bytes | None,
                      exclude: tuple = (), hero: bool = False) -> tuple[str, bytes]:
    """Antigravity -> Gemini -> Cloudflare -> OpenAI-compat (SiliconFlow) -> Agnes; first valid wins.
    Each stage is skipped when unkeyed or quota-latched. (OpenRouter removed from the image
    chain: it has no free image models, and the account carries no credits — every call 402'd.)"""
    global _ag_quota_dead, _gemini_quota_dead
    # AG-first for every panel (maximize AG output): its bucket refills, short-window 429s
    # retry with backoff (see _ag_image_retry), long-window exhaustion latches off.
    ag = ("antigravity", lambda: _ag_image_chain(cfg, prompt, reference)) if not _ag_quota_dead else None
    gem = ("gemini", lambda: _gemini_image(cfg, prompt, reference)) \
        if (cfg.gemini_key and not _gemini_quota_dead) else None
    cf = ("cloudflare", lambda: _cf_image(cfg, prompt, reference, hero=hero)) \
        if (cfg.cf_token and cfg.cf_account_id) else None
    oai = ("openai", lambda: _openai_image(cfg, prompt, reference)) if cfg.image_api_key else None
    ordered = [ag, gem, cf, oai]
    stages = [s for s in ordered if s] + [("agnes", lambda: _agnes_image(cfg, prompt, reference))]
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
            low = str(e).lower()
            hard = "quota" in low or "exhausted your capacity" in low
            if name == "antigravity" and hard:
                mins = _reset_minutes(low)
                if mins is None or mins > 60:  # long-window exhaustion: latch; short windows re-probe next shot
                    _ag_quota_dead = True
                    log.warning("antigravity image unavailable (reset ~%s min) — latching it off for this run", mins)
                else:
                    log.info("antigravity short-window limit (reset ~%s min) — will re-probe next shot", mins)
            elif name == "gemini" and (hard or "401" in str(e) or "403" in str(e)):
                _gemini_quota_dead = True
                log.warning("gemini image unavailable (quota/auth) — latching it off for this run")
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
    if not (cfg.ag_refresh_token or cfg.gemini_key or (cfg.cf_token and cfg.cf_account_id) or cfg.agnes_key):
        raise RuntimeError("no image provider credentials "
                           "(ANTIGRAVITY_REFRESH_TOKEN / GEMINI_API_KEY / CFAI_TOKEN+CF_ACCOUNT_ID / AGNES_API_KEY)")
    global _ag_quota_dead, _gemini_quota_dead
    _ag_quota_dead = _gemini_quota_dead = False  # fresh quota probe per run; first 429 re-latches off
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg.image_cache_dir) if cfg.image_cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    canon: bytes | None = None
    paths: list[Path] = []
    fingerprints: list[np.ndarray] = []
    for i, shot in enumerate(plan.shots):
        prompt = shot.image_prompt
        if shot.character and plan.character and plan.character not in prompt:
            prompt += f". Character: {plan.character}"
        # parse_plan already embeds the style block; appending it again doubles input tokens per call
        suffix = (", vertical 9:16 composition filling the frame edge to edge" if "G-pen" in prompt
                  else (HERO_PANEL_STYLE if shot.character else SYMBOLIC_PANEL_STYLE)
                  + ", vertical 9:16 composition filling the frame edge to edge")
        full = f"{prompt}. {suffix}"
        data, provider, last = None, "", None
        from_cache = False
        cache_key = hashlib.sha256(full.encode()).hexdigest() if cache_dir else ""
        if cache_dir and (hit := cache_dir / f"{cache_key}.png").exists():
            try:
                cached = hit.read_bytes()
                if _valid_image(cached):
                    data, provider, from_cache = cached, "cache", True
            except OSError:
                pass
        action = _is_action_beat(shot)
        # shortcut: retry the whole sequence once with the bare scene prompt —
        # safety filters false-positive on some suffix/character wording.
        for attempt_prompt in ([] if from_cache else dict.fromkeys([full, shot.image_prompt])):
            try:
                provider, data = _shot_image_named(cfg, attempt_prompt, canon if shot.character else None,
                                                   hero=shot.character)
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
                                                         canon if shot.character else None, exclude=exclude,
                                                         hero=shot.character)
                except RuntimeError as e2:
                    last = e2
                    continue
                if not _clone(_fingerprint(data2)):
                    recovered = (provider2, data2, _fingerprint(data2))
                    break
            if recovered:
                provider, data, fp = recovered
                from_cache = False
                cache_key = hashlib.sha256(distinct_prompt.encode()).hexdigest() if cache_dir else ""
            elif action:
                raise RuntimeError(f"shot {i + 1} is an action beat but every provider returned "
                                   f"a clone of an earlier frame (last error: {last})")
            else:
                log.warning("DEGRADED: shot %d still a near-clone after retry; accepting", i + 1)
        fingerprints.append(fp)
        if not from_cache:
            try:  # halftone ink pass before anything touches disk/canonical reference
                buf = io.BytesIO()
                _img = halftone_manga_filter(Image.open(io.BytesIO(data)).convert("RGB"))
                _img = _enforce_ink_coverage(_img, i + 1)
                _img.save(buf, "PNG")
                data = buf.getvalue()
            except Exception as e:  # noqa: BLE001 — a filter hiccup must not kill a paid generation
                log.warning("halftone filter failed on shot %d (%s); keeping raw frame", i + 1, e)
            if cache_dir and cache_key:
                try:
                    (cache_dir / f"{cache_key}.png").write_bytes(data)
                except OSError:
                    pass  # cache is an optimization; never fail a generation on it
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


BASE_PRONUNCIATION = {
    "Todo": "Toh-doh", "Shibuya": "Shee-boo-yah", "Shinjuku": "Sheen-joo-koo",
    "Gege": "Geh-geh", "Vibraslap": "Vy-bruh-slap",
    "Yuji": "Yoo-jee", "Ryomen": "Ree-oh-men", "Sukuna": "Soo-koo-nah",
    "Gojo": "Goh-joh", "Megumi": "Meh-goo-mee", "Nobara": "Noh-bah-rah", "Kenjaku": "Ken-jah-koo",
    "Mahito": "Mah-hee-toh", "Mechamaru": "Meh-kah-mah-roo", "Kokichi": "Koh-kee-chee",
    "Muta": "Moo-tah", "Mahoraga": "Mah-ho-rah-gah", "Geto": "Get-oh", "Toji": "Toh-jee",
    "Satoru": "Sah-toh-roo", "Jujutsu": "Joo-juht-soo", "Itadori": "Ih-tah-doh-ree",
    "Luffy": "Loo-fee", "Zoro": "Zoh-roh", "Nami": "Nah-mee", "Sanji": "Sahn-jee",
    "Naruto": "Nah-roo-toh", "Sasuke": "Sah-soo-keh", "Sakura": "Sah-koo-rah",
    "Asta": "Ah-stah", "Yuno": "Yoo-noh", "Denji": "Den-jee", "Makima": "Mah-kee-mah",
    "Eren": "Eh-ren", "Mikasa": "Mee-kah-sah", "Levi": "Leh-vee", "Senku": "Sen-koo",
    "Byakuya": "Byah-koo-yah",
}
PRONUNCIATION = BASE_PRONUNCIATION  # legacy alias


def _phonetic(text: str, pronunciation_map: dict | None = None) -> str:
    """TTS-only respelling: per-script map (from the plan LLM) overrides the base dictionary.
    Display captions/titles keep the original spelling — this sees only the TTS input string."""
    merged = {**BASE_PRONUNCIATION, **{str(k): str(v) for k, v in (pronunciation_map or {}).items() if str(k).strip()}}
    for name in sorted(merged, key=len, reverse=True):  # longest names first ("Monkey D. Luffy" safe)
        text = re.sub(rf"\b{re.escape(name)}\b", merged[name], text or "", flags=re.I)
    return text


EDGE_RATE_PCT = 10  # measured live: default ~112 WPM, +20% = ~135, +35% = ~157 (listener: too fast); +10% ≈ 124 WPM

EDGE_VOICE_MAP = {  # Kokoro voice -> Microsoft Edge neural voice (same character: locale + gender)
    "bm_george": "en-GB-RyanNeural", "am_michael": "en-US-AndrewNeural",
    "am_adam": "en-US-SteffanNeural", "am_fenrir": "en-US-GuyNeural",
    "af_bella": "en-US-AriaNeural", "af_sky": "en-US-JennyNeural",
    "af_nicole": "en-GB-SoniaNeural", "af_heart": "en-US-EmmaNeural",
}


def _edge_voice(voice: str) -> str:
    """Kokoro name -> Edge neural name; an explicit Edge name (en-GB-RyanNeural) passes through."""
    if re.match(r"[a-z]{2}-[A-Z]{2}-", voice or ""):
        return voice
    return EDGE_VOICE_MAP.get(voice, "en-US-ChristopherNeural")


def _trim_silence(clip: np.ndarray, margin_ms: int = 20) -> np.ndarray:
    """Strip encode padding silence at clip edges (Edge mp3s carry ~0.3-0.5s; stacked with
    PAUSE_S it reads as a hole between sentences). Keeps a small natural margin."""
    a = np.asarray(clip, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    thresh = max(0.01, 0.05 * float(np.abs(a).max()))
    idx = np.flatnonzero(np.abs(a) > thresh)
    if idx.size == 0:
        return a
    m = int(SAMPLE_RATE * margin_ms / 1000)
    return a[max(0, idx[0] - m):min(a.size, idx[-1] + 1 + m)]


def _narrate_edge(texts: list[str], voice: str, pronunciation_map: dict | None = None) -> list[np.ndarray]:
    """Edge TTS (free Microsoft neural voices via edge-tts; unofficial endpoint, may throttle).
    Same contract as Kokoro path: one waveform per line at SAMPLE_RATE, silence retries then raises."""
    import asyncio
    import edge_tts
    import soundfile as sf
    edge_voice = _edge_voice(voice)
    rate = f"+{EDGE_RATE_PCT}%"

    async def _synth(text: str, out: Path) -> None:
        await edge_tts.Communicate(text, edge_voice, rate=rate).save(str(out))

    clips: list[np.ndarray] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i, text in enumerate(texts):
            last = ""
            for _ in range(3):
                try:
                    mp3, wav = tmp / f"c{i}.mp3", tmp / f"c{i}.wav"
                    asyncio.run(_synth(_phonetic(text, pronunciation_map), mp3))
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3),
                                    "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav)],
                                   check=True, capture_output=True, timeout=60)
                    audio, sr = sf.read(str(wav), dtype="float32")
                    audio = _trim_silence(audio)
                    if sr == SAMPLE_RATE and audio.size > SAMPLE_RATE * 0.15 and float(np.abs(audio).max()) > 1e-3:
                        break
                    last = "empty/silent audio"
                except Exception as e:  # noqa: BLE001 — network/endpoint errors retry like Kokoro's
                    last = str(e)
            else:
                raise RuntimeError(f"edge narration failed for {text[:40]!r}: {last}")
            clips.append(audio)
    return clips


def narrate(texts: list[str], voice: str, pronunciation_map: dict | None = None) -> list[np.ndarray]:
    """TTS dispatch: TTS_BACKEND=edge uses Edge neural voices (automatic Kokoro fallback);
    default is local Kokoro. One waveform per line, retried; silence raises."""
    if os.environ.get("TTS_BACKEND", "").strip().lower() == "edge":
        try:
            return _narrate_edge(texts, voice, pronunciation_map)
        except Exception as e:  # noqa: BLE001 — unofficial endpoint throttling must not kill a render
            kokoro_voice = "bm_george" if "Neural" in voice else voice
            log.warning("edge-tts failed (%s); falling back to Kokoro (%s)", e, kokoro_voice)
            return _narrate_kokoro(texts, kokoro_voice, pronunciation_map)
    return _narrate_kokoro(texts, voice, pronunciation_map)


def _narrate_kokoro(texts: list[str], voice: str, pronunciation_map: dict | None = None) -> list[np.ndarray]:
    from kokoro_onnx import Kokoro
    model, voices = _ensure_kokoro(voice)
    k = Kokoro(str(model), str(voices))
    lang = "en-gb" if voice.startswith("b") else "en-us"
    clips: list[np.ndarray] = []
    for text in texts:
        last = ""
        for _ in range(3):
            try:
                audio, sr = k.create(_phonetic(text, pronunciation_map), voice=voice, speed=TTS_SPEED, lang=lang)
                audio = _trim_silence(audio)
                if sr == SAMPLE_RATE and audio.size > SAMPLE_RATE * 0.15 and float(np.abs(audio).max()) > 1e-3:
                    break
                last = "empty/silent audio"
            except Exception as e:  # noqa: BLE001 — kokoro raises varied errors
                last = str(e)
        else:
            raise RuntimeError(f"narration failed for {text[:40]!r}: {last}")
        clips.append(audio)
    return clips


def build_track(clips: list[np.ndarray], twist_silence_s: float = 0.0) -> tuple[np.ndarray, list[float]]:
    """Voice + PAUSE_S pause between lines. Returns (track, per-shot durations incl. pause).
    If twist_silence_s > 0, inserts an extra designed silence gap right before the last clip
    (the twist beat) so the drop lands cleanly."""
    silence = np.zeros(int(PAUSE_S * SAMPLE_RATE), dtype=np.float32)
    twist_sil = np.zeros(int(twist_silence_s * SAMPLE_RATE), dtype=np.float32)
    durations = [len(c) / SAMPLE_RATE + PAUSE_S for c in clips]
    paired: list[np.ndarray] = []
    n = len(clips)
    for i, c in enumerate(clips):
        paired.append(c)
        if i == n - 1:
            continue  # last clip: no trailing pause
        # Insert designed twist silence before the final (twist) clip
        extra = twist_sil if (twist_silence_s > 0 and i == n - 2) else silence
        paired.append(extra)
    track = np.concatenate(paired) if paired else np.zeros(0, dtype=np.float32)
    if track.size and (peak := float(np.abs(track).max())) > 0:
        track = track * (0.89 / peak)
    return track.astype(np.float32), durations


# ---------------------------------------------------------------- mandatory mix (music bed)
def _rhythm_layer(n: int, t: np.ndarray, seed: int = 7) -> np.ndarray:
    """124 BPM taiko/synth grid: thud on every beat, tick offbeat, 8th-note dark bassline.
    Beat = 60/124s; deterministic. Amplitude kept modest — build_mix sets the final level."""
    beat = 60.0 / BPM
    step = beat / 2
    layer = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bass = (73.4, 73.4, 110.0, 73.4, 98.0, 73.4, 130.8, 110.0)  # D-minor 8th pattern
    for k, start in enumerate(np.arange(0, n / SAMPLE_RATE, step)):
        s0 = int(start * SAMPLE_RATE)
        if s0 >= n:
            break
        seg_n = min(n - s0, int(0.24 * SAMPLE_RATE))
        seg_t = np.arange(seg_n) / SAMPLE_RATE
        f = bass[k % len(bass)]
        layer[s0:s0 + seg_n] += (np.sin(2 * np.pi * f * seg_t)
                                 + 0.35 * np.sin(2 * np.pi * f * 2 * seg_t)) * np.exp(-seg_t * 9) * 0.5
        if k % 2 == 0:  # taiko thud on the beat
            layer[s0:s0 + seg_n] += (np.sin(2 * np.pi * (52 + 90 * np.exp(-seg_t * 30)) * seg_t)
                                     * np.exp(-seg_t * 14) * 0.9)
        else:           # tick offbeat
            layer[s0:s0 + seg_n] += rng.standard_normal(seg_n) * np.exp(-seg_t * 120) * 0.12
    return layer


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
    if mood == "theory":  # mystery score: D-minor drone, dark pad, sparse celesta motif, soft heartbeat
        bed = (np.sin(2 * np.pi * 73.4 * t) * 0.30 + np.sin(2 * np.pi * 110.0 * t) * 0.18
               + np.sin(2 * np.pi * 146.8 * t) * 0.12) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.11 * t))
        bed += sum(np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 0.07 * t))
                   for f in (146.8, 174.6, 220.0, 261.6, 293.7, 349.2, 440.0)) * 0.14
        motif = (587.3, 698.5, 659.3, 880.0, 698.5, 587.3, 523.3, 659.3)
        step = 0.9
        for i, f in enumerate(motif * (int(duration_s / step) // len(motif) + 1)):
            s0 = int(i * step * SAMPLE_RATE)
            if s0 >= n:
                break
            seg = t[s0:s0 + int(1.6 * SAMPLE_RATE)] - t[s0]
            if seg.size:
                pluck = (np.sin(2 * np.pi * f * seg) + 0.3 * np.sin(2 * np.pi * f * 2.01 * seg)) \
                        * np.exp(-seg * 4) * 0.32
                bed[s0:s0 + seg.size] += pluck
                echo0 = s0 + int(0.27 * SAMPLE_RATE)
                if echo0 < n:
                    echo = pluck[:max(0, n - echo0)] * 0.35
                    bed[echo0:echo0 + echo.size] += echo
        for start in np.arange(0, duration_s, 1.03):  # slow heartbeat under the score
            s0 = int(start * SAMPLE_RATE)
            if s0 >= n:
                break
            seg = t[s0:s0 + int(0.22 * SAMPLE_RATE)] - t[s0]
            bed[s0:s0 + seg.size] += (np.sin(2 * np.pi * (48 + 60 * np.exp(-seg * 25)) * seg)
                                      * np.exp(-seg * 18) * 0.5)
        noise = np.convolve(rng.standard_normal(n), np.ones(31) / 31, mode="same")
        bed += noise * 0.08 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t))
        # --- Procedural tense percussive/shamisen-pulse layer (120-130 BPM) ---
        # 124 BPM percussive pulse (within 120-130 range): taiko thud + shamisen-like pluck
        pulse_bpm = 124.0
        pulse_beat = 60.0 / pulse_bpm  # ~0.484s per beat
        pulse_layer = np.zeros(n, dtype=np.float64)
        rng_pulse = np.random.default_rng(seed=11)
        for k, start in enumerate(np.arange(0, n / SAMPLE_RATE, pulse_beat / 2)):  # 8th notes
            s0 = int(start * SAMPLE_RATE)
            if s0 >= n:
                break
            seg_n = min(n - s0, int(0.18 * SAMPLE_RATE))
            seg_t = np.arange(seg_n) / SAMPLE_RATE
            # shamisen-like pluck on beats 0 and 3 of each 4/4 bar (i.e., every 4th 8th-note)
            if k % 4 in (0, 3):
                f = 196.0 * (2 ** ((k // 4) % 5) / 12)  # pentatonic-ish pitch variation
                pulse_layer[s0:s0 + seg_n] += (np.sin(2 * np.pi * f * seg_t)
                                                + 0.5 * np.sin(2 * np.pi * f * 2.01 * seg_t)) \
                                               * np.exp(-seg_t * 12) * 0.35
            # percussive tick on every 8th note
            if k % 2 == 1:
                pulse_layer[s0:s0 + seg_n] += rng_pulse.standard_normal(seg_n) \
                                               * np.exp(-seg_t * 90) * 0.05
            # low percussive thump on every 2nd beat
            if k % 4 == 0:
                pulse_layer[s0:s0 + seg_n] += np.sin(2 * np.pi * (42 + 80 * np.exp(-seg_t * 25)) * seg_t) \
                                               * np.exp(-seg_t * 10) * 0.25
        bed = bed + pulse_layer * 0.55  # layer at similar level as legacy rhythm layer
    else:                 # legacy moods keep their pad, now locked to the same 124 BPM grid
        bed = bed + _rhythm_layer(n, t) * 0.55
    if duration_s > 1:  # 0.5s fade in/out so the bed never clicks on/off
        bed = bed * np.minimum(1.0, np.minimum(t / 0.5, np.maximum(0.0, duration_s - t) / 0.5))
    peak = float(np.abs(bed).max()) if bed.size else 0.0
    return (bed * (0.5 / peak) if peak > 0 else bed).astype(np.float32)


def _duck_gain(voice: np.ndarray, bed: np.ndarray, drop_db: float = BED_DB) -> float:
    """Gain putting bed RMS `drop_db` dB under voice RMS (theory mix: -19.5 dB)."""
    vr = float(np.sqrt(np.mean(voice.astype(np.float64) ** 2))) if voice.size else 0.0
    br = float(np.sqrt(np.mean(bed.astype(np.float64) ** 2))) if bed.size else 0.0
    if vr == 0 or br == 0:
        return 0.0
    return vr * (10 ** (drop_db / 20)) / br


def _sidechain(bed: np.ndarray, voice: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Envelope-driven ducking: bed pulled down while voice speaks, recovering in pauses.
    Env = smoothed |voice| (2048-sample window), normalized by its 95th percentile."""
    bed = np.asarray(bed, dtype=np.float64)
    v = np.abs(np.asarray(voice, dtype=np.float64))
    if v.size == 0 or not float(v.max(initial=0)):
        return bed.copy()
    if v.size < bed.size:
        v = np.pad(v, (0, bed.size - v.size))
    v = v[:bed.size]
    win = 2048
    env = np.convolve(v, np.ones(win) / win, mode="same")
    ref = float(np.percentile(env, 95)) or 1.0
    gain = 1.0 - strength * np.clip(env / ref, 0.0, 1.0)
    gain = np.convolve(gain, np.ones(win // 4) / (win // 4), mode="same")  # smooth gain changes
    return bed * gain


def _koma_foley_track(durations: list[float], total_samples: int) -> np.ndarray:
    """KOMA ONE procedural foley (ported from mix.py): ink-brush wipe 0.08s before panel cuts,
    low impact thump on section cuts, AF-lock double ping on opener, mechanical shutter on climax."""
    out = np.zeros(total_samples, dtype=np.float64)
    sr = SAMPLE_RATE
    rng = np.random.default_rng(7)

    def _add(sig: np.ndarray, t_s: float, g: float) -> None:
        i0 = max(0, int(t_s * sr))
        i1 = min(total_samples, i0 + len(sig))
        if i1 > i0:
            out[i0:i1] += sig[:i1 - i0] * g

    def _brush(d: float = 0.18) -> np.ndarray:
        n = int(d * sr); tt = np.arange(n) / sr
        nz = rng.standard_normal(n)
        # simple 1-pole high-pass + envelope for crisp paper/ink brush
        hp = np.diff(nz, prepend=0.0)
        env = (np.sin(np.pi * tt / d) ** 1.5) * np.exp(-tt / 0.09)
        x = hp * env
        return x / (np.max(np.abs(x)) + 1e-9)

    def _impact(d: float = 0.55) -> np.ndarray:
        n = int(d * sr); tt = np.arange(n) / sr
        freq = 36.0 + 115.0 * np.exp(-tt / 0.045)
        body = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt / 0.18)
        hit = rng.standard_normal(n) * np.exp(-tt / 0.03) * 0.35
        x = np.tanh((body + hit) * 1.5)
        return x / (np.max(np.abs(x)) + 1e-9)

    def _shutter() -> np.ndarray:
        d = 0.12; n = int(d * sr); x = np.zeros(n)
        for dt, g in ((0.0, 1.0), (0.042, 0.72)):
            s = int(dt * sr); m = min(int(0.028 * sr), n - s)
            tt = np.arange(m) / sr
            k = (np.diff(rng.standard_normal(m), prepend=0.0) * np.exp(-tt / 0.004)
                 + np.sin(2 * np.pi * 2600 * tt) * np.exp(-tt / 0.003) * 0.35) * g
            x[s:s + m] += k
        return x / (np.max(np.abs(x)) + 1e-9)

    def _ping() -> np.ndarray:
        d = 0.065; n = int(d * sr); tt = np.arange(n) / sr
        env = np.minimum(1.0, tt / 0.002) * np.minimum(1.0, (d - tt) / 0.012)
        return np.sin(2 * np.pi * 3200 * tt) * env

    n_beats = len(durations)
    section_cuts = {0, n_beats // 2, max(0, n_beats - 2), max(0, n_beats - 1)}
    t_cur = 0.0
    _add(_shutter(), 0.02, 0.16)
    _add(_ping(), 0.24, 0.07)
    _add(_ping(), 0.33, 0.07)
    for idx, dur in enumerate(durations):
        if idx > 0:
            _add(_brush(), max(0.0, t_cur - 0.08), 0.11)
        if idx in section_cuts and idx > 0:
            _add(_impact(), t_cur, 0.22)
        if idx in (max(0, n_beats - 2), max(0, n_beats - 1)):
            _add(_shutter(), t_cur + 0.02, 0.16)
        t_cur += dur
    return out


def build_mix(clips: list[np.ndarray], mood: str, *, foley: bool = False) -> tuple[np.ndarray, list[float]]:
    """Mandatory mix: voice + ducked mood bed (-19.5dB). Optional KOMA ONE procedural cut foley."""
    voice, durations = build_track(clips, twist_silence_s=0.18)  # designed silence before twist drop
    n = int(sum(durations) * SAMPLE_RATE)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n].astype(np.float64)
    if not float(np.abs(voice).max(initial=0)):
        raise RuntimeError("build_mix: voice track is silent — refusing to ship bed only")
    bed = synth_bed(mood, n / SAMPLE_RATE)
    bed = np.pad(bed, (0, max(0, n - len(bed))))[:n].astype(np.float64)  # synth_bed(s) can be 1 sample short
    bed_sc = _sidechain(bed, voice)  # duck under speech, swell in the pauses - this Python-sidechain achieves the same result as FFmpeg sidechaincompress
    gain = _duck_gain(voice, bed_sc)
    if gain <= 0:
        raise RuntimeError("build_mix: ducking gain is zero (silent voice or bed)")
    mixed = voice + bed_sc * gain
    if foley:
        mixed = mixed + _koma_foley_track(durations, n) * float(np.sqrt(np.mean(voice ** 2)) + 1e-6) * 2.2
    _rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0  # noqa: E731
    measured_db = 20 * np.log10((_rms(bed_sc * gain) + 1e-12) / (_rms(voice) + 1e-12))
    log.info("mix measured: bed %.1fdB under speech (target %.1fdB, sidechained, foley=%s)", measured_db, BED_DB, foley)
    mixed = np.tanh(mixed * 1.15) * 0.89  # soft limiter: glue peaks, never clip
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


# Distinct crop regions cycled per tile so adjacent panels never share image+crop:
# (pan_x, pan_y, zoom) — pan_y -0.35 biases the window to the upper third (faces/eyes).
CROP_VARIANTS = [(0.0, -0.35, 1.12), (-0.3, -0.1, 1.28), (0.3, 0.08, 1.22),
                 (0.0, 0.22, 1.4), (-0.35, 0.3, 1.18), (0.35, -0.28, 1.3)]
# Character frame: much stronger top bias — landscape hero panels crop most of a portrait
# source's height, so -0.35 still slices hair; -0.85 keeps the full head + headroom inside.
CHARACTER_CROP = (0.0, -0.85, 1.05)


def crop_zoom(img: Image.Image, w: int, h: int, pan_x: float = 0.0, pan_y: float = -0.35,
              zoom: float = 1.0) -> Image.Image:
    """Cover-crop to w:h at `zoom` with the window offset by pan (-1..1 per axis);
    pan_y=-0.35 anchors on the upper third so heads/eyes keep headroom."""
    zoom = max(1.0, zoom)
    tw, th = int(w * zoom), int(h * zoom)
    scale = max(tw / img.width, th / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    fx = min(1.0, max(0.0, 0.5 + pan_x / 2))
    fy = min(1.0, max(0.0, 0.5 + pan_y / 2))
    x, y = int((img.width - tw) * fx), int((img.height - th) * fy)
    out = img.crop((x, y, x + tw, y + th))
    return out.resize((w, h), Image.LANCZOS) if (tw, th) != (w, h) else out


PAPER = (244, 240, 230)   # warm manga paper #F4F0E6
INK = (20, 20, 24)        # G-pen ink #141418


def _screen_mask(arr: np.ndarray) -> np.ndarray:
    """45° AM Ben-Day screen (upstream prep.py method): detail areas (high local
    gradient: lines/hatching) hard-thresholded; flat areas become dots (cell ~8px
    @1080, coverage capped 62%, >84% solid). True = ink."""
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
    flat_ink = (darkness > 0.84) | dots
    return np.where(detail, arr < 128, flat_ink)


def _ink_coverage(img: Image.Image) -> float:
    """Fraction of pixels that are ink/spot (not cream paper). Returns 0..1."""
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    paper = np.array(PAPER_CREAM, dtype=np.int16)
    dist = np.abs(arr - paper).sum(axis=2)
    return float((dist > 30).mean())


def _enforce_ink_coverage(img: Image.Image, shot_no: int) -> Image.Image:
    """Return a panel with >=75% active ink, recovering by centered scale/crop first."""
    cov = _ink_coverage(img)
    if cov >= 0.75:
        return img
    for scale in (1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        scaled = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        x = max(0, (scaled.width - img.width) // 2)
        y = max(0, (scaled.height - img.height) // 2)
        recovered = scaled.crop((x, y, x + img.width, y + img.height))
        if _ink_coverage(recovered) >= 0.75:
            return recovered
    raise RuntimeError(
        f"shot {shot_no} panel coverage {cov:.2f} < 0.75 — "
        "auto-scale/crop failed to reach required ink density")


def _ink_panel(img: Image.Image) -> Image.Image:
    """Legacy pure B&W screen output (tests/tools); the renderer uses halftone_manga_filter."""
    from PIL import ImageOps
    arr = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1)).astype(np.float32)
    out = np.where(_screen_mask(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")  # R==G==B by construction


def halftone_manga_filter(img: Image.Image) -> Image.Image:
    """Deterministic theory-pivot ink pass on every generated PNG before rendering:
    luminance snapped through the 45° Ben-Day screen into 1-bit ink #101012 on cream
    #F4F0E6 paper; saturated red pixels snapped flat to unshaded vermilion #DA291C.
    No continuous grey, no gradients, no airbrush colours survive."""
    from PIL import ImageOps
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    arr = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=1)).astype(np.float32)
    ink = _screen_mask(arr)
    red = ((rgb[:, :, 0] > 90) & (rgb[:, :, 0] - rgb[:, :, 1] > 45)
           & (rgb[:, :, 0] - rgb[:, :, 2] > 45))
    out = np.empty((*ink.shape, 3), dtype=np.uint8)
    out[:, :] = PAPER_CREAM
    out[ink] = INK_101012
    out[red] = VERMILION
    return Image.fromarray(out, mode="RGB")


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


SFX_WORDS = ["ドンッ", "ゴゴゴ", "ドクン", "バシッ", "ギロッ", "ピピッ"]
SFX_LATIN = ["DON!", "GOGO!", "DOKUN!", "BASHI!", "GIRO!", "PIPI!"]


def _sfx_for(i: int, n: int) -> str | None:
    """Katakana SFX stamps on cut timestamps: opener, group boundaries, climax, finale."""
    if n <= 2:
        return None
    hits = sorted({0, n // 2, max(0, n - 3), n - 2, n - 1})
    return SFX_WORDS[hits.index(i) % len(SFX_WORDS)] if i in hits else None


def _beat_weights(plan: Plan) -> list[int]:
    """Koma-wari: rank beats 1=dominant, 2=supporting, 3=filler from script cues.
    Manga encodes narrative weight as panel size/shape: one dominant row-filling panel, narrow
    strips for quick beats. Scores use punctuation, line length, hook and the pre-spread punch
    (SFX stamps are too common to split on); the top/bottom quartile become dominant/filler so
    even a neutral script gets contrast. Deterministic, tie-broken by beat order."""
    n = len(plan.shots)
    if not n:
        return []
    scores = []
    for i, shot in enumerate(plan.shots):
        words = len(shot.narration.split())
        score = 0
        if "!" in shot.narration:
            score += 2
        elif "?" in shot.narration:
            score += 1
        if words >= 12:
            score += 1
        elif words <= 4:
            score -= 2
        if i == 0:
            score += 1  # entry panel anchors the page
        if i == n - 2 and n > 2:
            score += 2  # climax before the book spread
        scores.append(score)
    # Hook/book-spread/burst/eyestrip pages keep authored geometry — rank only the middle beats.
    weights = [2] * n
    pool = [i for i in range(n) if i not in (0, n - 1, n - 2, n // 2)]
    if not pool:  # n<=3: no middle beats, leave every authored page neutral
        return weights
    rank = sorted(pool, key=lambda i: (-scores[i], i))
    k = max(1, len(pool) // 4)
    for i in rank[:k]:
        weights[i] = 1
    if len(pool) > 1:  # a lone middle beat is dominant, not both dominant and filler
        for i in rank[-k:]:
            weights[i] = 3
    return weights


def _draw_sfx(draw: ImageDraw.ImageDraw, word: str, rect: tuple, spot: tuple,
              scale: float = 1.0, boil_seed: int = 0) -> None:
    """Vertical katakana SFX at the panel's right edge: 3-layer ink/paper/spot stroke
    with 12fps boiling jitter (STYLE.md §4). `scale` animates the 1.6->1.0 slam-pop."""
    x0, y0, x1, y1 = rect
    font, kana = _font_jp(max(30, int((x1 - x0) // 7 * scale)))
    fs = font.size if hasattr(font, "size") else 40
    max_fs = max(16, (y1 - y0 - 24) // max(1, len(word)))
    if fs > max_fs:
        font, kana = _font_jp(max_fs)
        fs = font.size if hasattr(font, "size") else max_fs
    r = random.Random(boil_seed * 9973 + 17)
    o_ink = max(4, fs // 12)
    o_pap = max(2, fs // 20)

    def _stamp(px: float, py: float, ch: str) -> None:
        jx = r.uniform(-2.0, 2.0) if boil_seed else 0.0
        jy = r.uniform(-2.0, 2.0) if boil_seed else 0.0
        for dx, dy in ((o_ink, 0), (-o_ink, 0), (0, o_ink), (0, -o_ink),
                       (o_ink, o_ink), (-o_ink, -o_ink), (o_ink, -o_ink), (-o_ink, o_ink)):
            draw.text((px + jx + dx, py + jy + dy), ch, font=font, fill=INK)
        for dx, dy in ((o_pap, 0), (-o_pap, 0), (0, o_pap), (0, -o_pap)):
            draw.text((px + jx + dx, py + jy + dy), ch, font=font, fill=PAPER_CREAM)
        draw.text((px + jx, py + jy), ch, font=font, fill=spot)

    if not kana:
        word = SFX_LATIN[SFX_WORDS.index(word)] if word in SFX_WORDS else word
        tw = draw.textlength(word, font=font)
        _stamp(x1 - tw - 14, y0 + 14, word)
        return
    x = x1 - fs - 16
    y = y0 + 16
    for ch in word:
        _stamp(x, y, ch)
        y += int(fs * 1.12)


def _panel_layouts_raw(i: int, n: int, Wd: int, Hd: int, weight: int = 2) -> list[tuple[str, tuple, int]]:
    """KOMA ONE-style page choreography mapped onto the shot sequence (1080x1920-native,
    scaled). Returns [(kind, (x0,y0,x1,y1), frame_offset)]; offset 1 = next beat's image.
    Progress p=i/(n-1) selects the page: 0 opener · <0.31 progressive build (slam A, B1 +
    real third panel (no ... placeholder) -> slanted C) · <0.58 strip stack + spotlight ·
    <0.89 contact sheets + eye-strip slam · climax 3x3 burst · finale book spread. Weight 1/3
    reshapes middle beats (wide dominant vs narrow strips); hook, spread, burst and eyestrip
    pages are never overridden."""
    margin = max(6, int(Wd * 36 / 1080))
    top = int(Hd * 0.08)  # 8% headroom, not 12%: the hook card still fits above beat 1
    pw = Wd - 2 * margin
    gutter = max(4, int(Wd * 24 / 1080))
    card_h = int(Hd * 70 / 1920)
    top0 = top + card_h + gutter  # first page starts below the frame-1 flash card
    p = i / max(1, n - 1)
    if i == 0 and n > 1:  # Page 1: asymmetric right-leaning hero + vertical left-margin strip
        strip_w = int(pw * 0.16)
        hx0 = margin + strip_w + gutter // 2
        return [("hero", (hx0, top0, margin + pw, top0 + int(Hd * 0.42)), 0),
                ("margin_strip", (margin, top0, margin + strip_w, top0 + int(Hd * 0.42)), 1)]
    if i == n - 1 and n > 1:  # Pages 6-7: open two-page book spread (spine/page numbers in caller)
        mid = margin + pw // 2
        hgt = top + int(Hd * 0.38)
        return [("page_left", (margin, top, mid - gutter // 2, hgt), 0),
                ("page_right", (mid + gutter // 2, top, margin + pw, hgt), 1)]
    if i == n - 2 and n > 2:  # Page 5 climax: 3 rapid punchlines over a 3x3 contact-sheet burst
        cell_w, cell_h = (pw - 2 * gutter) // 3, (int(Hd * 0.51) - 2 * gutter) // 3
        out = []
        for r in range(3):
            for c in range(3):
                x0 = margin + c * (cell_w + gutter)
                y0 = top + r * (cell_h + gutter)
                out.append(("impact" if (r, c) == (0, 0) else "burst",
                            (x0, y0, min(margin + pw, x0 + cell_w), y0 + cell_h), r * 3 + c))
        return out
    # Weight modulates middle beats only; hook/book-spread/burst/eyestrip pages stay authored.
    authored = (i == 0 or i == n - 1 or i == n - 2 or i == n // 2)
    if weight == 1 and n > 2 and not authored:  # dominant: wide row-filling panel + two slivers
        hero_h = int(Hd * (0.52 if i % 2 == 0 else 0.46))
        sliver_h = int(Hd * 0.11)
        y = top + hero_h + gutter
        third = margin + pw // (3 if i % 2 == 0 else 2)
        return [("hero", (margin, top, margin + pw, top + hero_h), 0),
                ("margin_strip", (margin, y, third, y + sliver_h), 1),
                ("slanted", (third + gutter, y, margin + pw, y + sliver_h), 2)]
    if weight == 3 and n > 2 and not authored:  # filler: narrow staggered strips read fast
        sh = int(Hd * 0.14)
        return [("slanted" if (k + i) % 2 else "hero",
                 (margin + (gutter // 2 if (k + i) % 2 else 0), top + k * (sh + gutter),
                  margin + pw - (gutter // 2 if (k + i) % 2 else 0), top + (k + 1) * sh + k * gutter), k)
                for k in range(4)]
    if p < 0.31:  # Page 2 progressive build: beat index within the segment picks the sub-step
        seg_len = max(1, int(round(0.31 * (n - 1))))
        step = min(2, (3 * max(0, i - 1)) // seg_len)
        if step == 0:  # slam A (top) -> B1 (mid-left) + real 3rd panel (audit: no empty preview box)
            hA = int(Hd * 0.24)
            bw = int(pw * 0.48)
            by = top + hA + gutter
            return [("hero", (margin, top, margin + pw, top + hA), 0),
                    ("slanted", (margin, by, margin + bw, by + int(Hd * 0.20)), 1),
                    ("hero", (margin + bw + gutter, by, margin + pw, by + int(Hd * 0.20)), 2)]  # real 3rd panel, never an empty ... box
        if step == 1:  # mid pair
            bw = int(pw * 0.48)
            by = top + gutter
            return [("slanted", (margin, by, margin + bw, by + int(Hd * 0.24)), 0),
                    ("hero", (margin + bw + gutter, by, margin + pw, by + int(Hd * 0.24)), 1)]
        # slide in C with the diagonal slanted gutter (drawn by caller)
        return [("hero", (margin, top, margin + pw, top + int(Hd * 0.20)), 0),
                ("slanted", (margin, top + int(Hd * 0.20) + gutter, margin + pw, top + int(Hd * 0.44)), 1)]
    if i == n // 2 and n > 2:  # Page 4 slam (checked before strip stack): top pair + eye strip
        pair_h = int(Hd * 0.17)
        bw = int(pw * 0.55)
        y = int(Hd * 0.34)
        return [("hero", (margin, top, margin + bw, top + pair_h), 0),
                ("slanted", (margin + bw + gutter, top, margin + pw, top + pair_h + int(Hd * 0.04)), 1),
                ("eyestrip", (margin, y, margin + pw, y + int(Hd * 0.20)), 2)]
    if p < 0.58 and n > 3:  # Page 3 strip stack: strips accumulate, then a circular spotlight
        seg_i = i - int(0.31 * (n - 1))
        strips = min(3, 1 + max(0, seg_i))
        sh = int(Hd * 0.15)
        out = [("hero", (margin, top + k * (sh + gutter), margin + pw, top + (k + 1) * sh + k * gutter), k)
               for k in range(strips)]
        if seg_i >= 2:  # circular spotlight panel: swap the 3rd strip for a circle, stay above the divider
            out = out[:2]
            d = int(min(pw * 0.62, Hd * 0.20))
            cx = margin + pw // 2
            y0 = top + 2 * (sh + gutter) + gutter
            out.append(("spotlight", (cx - d // 2, y0, cx + d // 2, y0 + d), 2))
        return out
    # Page 4 contact sheet: pre-climax beats build a 2x2 grid tile by tile (same image cropped per tile)
    cw, ch = pw // 2 - gutter // 2, int(Hd * 0.24)
    tiles = [("hero", (margin, top, margin + cw, top + ch), 0),
             ("slanted", (margin + cw + gutter, top, margin + pw, top + ch), 1),
             ("hero", (margin, top + ch + gutter, margin + cw, top + 2 * ch + gutter), 2),
             ("slanted", (margin + cw + gutter, top + ch + gutter, margin + pw, top + 2 * ch + gutter), 3)]
    shown = 2 + (i % 2)  # alternate 2-tile / 4-tile builds so successive beats differ
    if shown == 2:  # stretch the pair to fill the page instead of leaving a blank lower half
        tall = int(Hd * 0.40)
        return [(k, (r[0], r[1], r[2], r[1] + tall), o) for k, r, o in tiles[:2]]
    return tiles[:shown]


def _panel_layouts(i: int, n: int, Wd: int, Hd: int, weight: int = 2) -> list[tuple[str, tuple, int]]:
    """Full-bleed pages: stretch each raw page so its panels run from the 8% headroom (~154, a
    little lower on the opener for the hook card) to 0.92*Hd (~1766 at 1080x1920), leaving only
    ~8% paper margins instead of the old ~40% dead canvas. The finale book spread stretches too;
    its end card still sits below the panel floor."""
    out = _panel_layouts_raw(i, n, Wd, Hd, weight)
    if not out or n <= 1:
        return out
    floor_y = int(Hd * 0.92)
    top_ref = min(r[1] for _k, r, _o in out)
    bot_ref = max(r[3] for _k, r, _o in out)
    if bot_ref <= top_ref:
        return out
    scale = (floor_y - top_ref) / (bot_ref - top_ref)
    if scale <= 1.0:
        return out
    return [(kind, (x0, int(top_ref + (y0 - top_ref) * scale), x1,
                    max(int(top_ref + (y0 - top_ref) * scale) + 1,
                        int(top_ref + (y1 - top_ref) * scale))), off)
            for kind, (x0, y0, x1, y1), off in out]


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


def _corner_tag_text(i: int, n: int) -> str:
    """Short diegetic top-corner tag per beat group (2-3 words max)."""
    if i == 0:
        return "r/JUJUTSUSHI"
    p = i / max(1, n - 1)
    return "CLUE // 01" if p < 0.31 else "THEORY // 02" if p < 0.58 else "TWIST // 03" if p < 0.89 else "DEBATE // 04"


def _corner_tag(draw: ImageDraw.ImageDraw, text: str, rect: tuple) -> None:
    """Small ink pill inside the panel's top-left corner — the ONLY in-panel label.
    Kept inside the panel rect which is drawn inside Shorts safe zones."""
    x0, y0, x1, _y1 = rect
    size = max(12, (x1 - x0) // 30)
    font = _font(size)
    while size > 9 and draw.textlength(text, font=font) > (x1 - x0) * 0.38:
        size -= 2; font = _font(size)
    tw = draw.textlength(text, font=font)
    pad = size // 2
    lh = (font.size if hasattr(font, "size") else size) + pad
    draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + tw + pad * 2, y0 + 6 + lh], fill=INK)
    draw.text((x0 + 6 + pad, y0 + 6 + pad // 2), text, font=font, fill=(255, 255, 255))


def _af_brackets(draw: ImageDraw.ImageDraw, rect: tuple, spot: tuple) -> None:
    """Red AF-lock corner brackets on a panel (KOMA ONE camera grammar)."""
    x0, y0, x1, y1 = rect
    arm = max(14, (x1 - x0) // 9)
    col = VERMILION if spot != VERMILION else spot
    for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        draw.line([(cx, cy), (cx + sx * arm, cy)], fill=col, width=4)
        draw.line([(cx, cy), (cx, cy + sy * arm)], fill=col, width=4)


_CAPTION_LOCKED_PHRASES = (
    "aoi todo", "boogie woogie", "binding vow", "domain expansion",
    "cursed energy", "cursed technique", "shinjuku showdown",
)
_CAPTION_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "by",
    "for", "from", "with", "as", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "should", "may", "might", "must", "not", "no", "never", "why", "what", "how",
    "when", "where", "who", "which", "this", "that", "these", "those", "it", "its",
    "he", "she", "they", "we", "you", "you've", "i", "his", "her", "their", "our",
    "your", "my", "so", "if", "then", "than", "before", "after", "about", "into",
    "over", "under", "again", "just", "only", "also", "too", "very", "one", "two",
    "three", "first", "last", "new", "real", "true", "chapter", "chapters",
    "episode", "episodes", "vol", "volume", "part", "times", "time", "second",
    "seconds", "swap", "swaps", "break", "breaks", "actually", "really",
}


def _caption_token_word(word: str) -> str:
    return word.strip(".,!?;:\"'")


def _is_caption_name(word: str) -> bool:
    clean = _caption_token_word(word)
    return bool(re.fullmatch(r"[A-Z](?:[a-z]+)?(?:['’][A-Za-z]+)*", clean)) and clean.lower() not in _CAPTION_STOPWORDS


def _phrase_groups(text: str) -> list[list[str]]:
    """Group words into indivisible phrase units: Chapter/Episode + number, locked
    multi-word character/technique names, and Title Case name runs stay together."""
    raw = _sanitize_script_text(text).split()
    groups: list[list[str]] = []
    i, n = 0, len(raw)
    while i < n:
        clean = _caption_token_word(raw[i])
        if (re.fullmatch(r"(?i)chapter|episode|ep\.?|vol\.?|volume", clean)
                and i + 1 < n and re.fullmatch(r"\d+", _caption_token_word(raw[i + 1]))):
            groups.append([raw[i].upper(), raw[i + 1].upper()])
            i += 2
            continue
        phrase = next((p.split() for p in _CAPTION_LOCKED_PHRASES
                       if i + len(p.split()) <= n and all(
                           _caption_token_word(raw[i + k]).lower() == part
                           for k, part in enumerate(p.split()))), None)
        if phrase:
            end = i + len(phrase)
            while end < n and _is_caption_name(raw[end]):
                end += 1
            groups.append([raw[k].upper() for k in range(i, end)])
            i = end
            continue
        if _is_caption_name(raw[i]):
            j = i + 1
            while j < n and _is_caption_name(raw[j]):
                j += 1
            groups.append([raw[k].upper() for k in range(i, j)])
            i = j
            continue
        groups.append([raw[i].upper()])
        i += 1
    return groups


def _caption_chunks(text: str, chunk_size: int = 4) -> list[list[str]]:
    """Split a spoken beat into balanced 3-4 word chunks so the entire line is captioned
    without ever splitting locked names, techniques, or chapter numbers across flashes."""
    groups = _phrase_groups(text)
    if not groups:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    for group in groups:
        if cur and len(cur) + len(group) > chunk_size:
            chunks.append(cur)
            cur = []
        cur.extend(group)
    if cur:
        chunks.append(cur)
    return chunks


def _impact_caption(draw: ImageDraw.ImageDraw, text: str, y: int, Wd: int, Hd: int,
                    progress: float = 0.0, spot: tuple = VERMILION) -> None:
    """Progressive 3-4 word caption chunks on a crisp ink box with offset spot shadow
    (audit safe zone y1150-1380 at 1080x1920); punch word in vermilion."""
    chunks = _caption_chunks(text, chunk_size=4)
    if not chunks:
        return
    ci = min(len(chunks) - 1, max(0, int(progress * len(chunks))))
    words = chunks[ci]
    # Shorts safe zone: y = 14%..74%, x = 8%..82%
    safe_y0 = int(Hd * 0.14)
    safe_y1 = int(Hd * 0.74)
    safe_x0 = int(Wd * 0.08)
    safe_x1 = int(Wd * 0.82)
    safe_w = safe_x1 - safe_x0
    size = max(18, int(Hd * 0.032))
    while True:
        font = _font(size)
        pad_x, pad_y = max(10, size // 2), max(6, size // 4)
        space_w = draw.textlength(" ", font=font)
        word_ws = [draw.textlength(w, font=font) for w in words]
        tw = sum(word_ws) + space_w * max(0, len(words) - 1)
        if size <= 12 or tw + 2 * pad_x <= safe_w:
            break
        size -= 3
    font_h = font.size if hasattr(font, "size") else size
    box_w = tw + 2 * pad_x
    box_h = font_h + 2 * pad_y
    x_box = int(max(safe_x0, min((Wd - box_w) / 2, safe_x1 - box_w)))
    x = x_box + pad_x
    y_box = int(max(safe_y0, min(y - pad_y, safe_y1 - box_h)))
    y_text = y_box + pad_y
    sh = max(3, int(Wd * 5 / 1080))
    # offset spot shadow + crisp ink box (STYLE.md narration box feel); box includes full
    # rendered line width (including the final highlighted word) plus horizontal padding.
    sh_x = max(safe_x0, min(x_box + sh, safe_x1 - box_w))
    sh_y = max(safe_y0, min(y_box + sh, safe_y1 - box_h))
    draw.rectangle([sh_x, sh_y, sh_x + box_w, sh_y + box_h], fill=spot)
    draw.rectangle([x_box, y_box, x_box + box_w, y_box + box_h],
                   fill=INK, outline=PAPER_CREAM, width=max(1, sh // 2))
    punch_i = next((j for j in range(len(words) - 1, -1, -1)
                    if words[j] not in {"THE", "A", "AN", "OF", "TO", "IN", "ON", "FOR", "AND", "OR", "IT", "IS"}), len(words) - 1)
    px = float(x)
    for j, word in enumerate(words):
        draw.text((px, y_text), word, font=font, fill=spot if j == punch_i else (255, 255, 255))
        px += word_ws[j] + (space_w if j < len(words) - 1 else 0.0)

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



_GRAIN_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _paper_grain(Wd: int, Hd: int) -> np.ndarray:
    """Subtle 2.5% warm paper grain (STYLE.md §2, stays within ±5 RGB of PAPER)."""
    key = (Wd, Hd)
    if key not in _GRAIN_CACHE:
        rng = np.random.default_rng(57)
        tile = rng.integers(-5, 6, size=(min(256, Hd), min(256, Wd), 1), dtype=np.int16)
        rep_y = (Hd + tile.shape[0] - 1) // tile.shape[0]
        rep_x = (Wd + tile.shape[1] - 1) // tile.shape[1]
        _GRAIN_CACHE[key] = np.tile(tile, (rep_y, rep_x, 3))[:Hd, :Wd, :]
    return _GRAIN_CACHE[key]


def _panel_polygon(rect: tuple[int, int, int, int], kind: str, i: int) -> list[tuple[int, int]]:
    """True 1-4 degree slanted manga panel polygon for slanted panels (STYLE.md §2)."""
    x0, y0, x1, y1 = rect
    if kind != "slanted":
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    slant = max(4, min(28, int((y1 - y0) * 0.045)))
    if i % 2 == 0:
        return [(x0, y0 + slant), (x1, y0), (x1, y1 - slant), (x0, y1)]
    return [(x0, y0), (x1, y0 + slant), (x1, y1), (x0, y1 - slant)]


def _draw_shutter_iris(frame: Image.Image, rect: tuple[int, int, int, int],
                       prog: float, spot: tuple, bw: int) -> None:
    """7-blade animated dark shutter iris clipped inside rect (KOMA ONE S_intro)."""
    x0, y0, x1, y1 = rect
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = rw / 2, rh / 2
    max_r = float(np.hypot(rw, rh)) * 0.65
    # ease-out overshoot open
    k = min(1.0, max(0.0, prog))
    r = max_r * (1.0 - (1.0 - k) ** 3)
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle([0, 0, rw, rh], fill=(INK_101012[0], INK_101012[1], INK_101012[2], 235))
    n_blades = 7
    rot = 0.4 + (1.0 - k) * 0.9
    pts = [(cx + r * np.cos(rot + j * 2 * np.pi / n_blades),
            cy + r * np.sin(rot + j * 2 * np.pi / n_blades)) for j in range(n_blades)]
    if r > 4:
        od.polygon(pts, fill=(0, 0, 0, 0))
        od.polygon(pts, outline=(PAPER_CREAM[0], PAPER_CREAM[1], PAPER_CREAM[2], 140), width=max(2, bw // 2))
    frame.paste(overlay, (x0, y0), overlay)
    draw = ImageDraw.Draw(frame)
    _af_brackets(draw, rect, spot)


def _invert_impact_frame(frame: Image.Image, spot: tuple) -> Image.Image:
    """2-frame KOMA ONE impact flash: invert paper & ink while preserving spot color."""
    arr = np.asarray(frame).astype(np.int16)
    is_spot = (np.abs(arr[:, :, 0] - spot[0]) + np.abs(arr[:, :, 1] - spot[1]) + np.abs(arr[:, :, 2] - spot[2])) < 90
    inv = np.clip(255 - arr, 0, 255).astype(np.uint8)
    inv[is_spot] = np.asarray(spot, dtype=np.uint8)
    return Image.fromarray(inv, mode="RGB")


def _shake_offset(bt: float, amp: float, seed: int) -> tuple[int, int]:
    """Exponentially decaying camera beat-shake (tau=0.07s, STYLE.md §5)."""
    if bt <= 0.0 or bt > 0.24 or amp <= 0:
        return (0, 0)
    decay = float(np.exp(-bt / 0.07))
    r = random.Random(seed * 31337 + int(bt * 60))
    return (int(round(r.uniform(-1, 1) * amp * decay)),
            int(round(r.uniform(-1, 1) * amp * decay)))


def _loudnorm_wav(wav_path: Path, out_path: Path,
                  target_i=-14.0, target_tp=-2.0, target_lra=7.0) -> None:
    """Two-pass loudness normalization + limiter for WAV files.
    Pass 1: measure input_i/input_tp/input_lra/input_thresh/target_offset.
    Pass 2: apply loudnorm with measured values (linear=true) and a -2 dBFS limiter so AAC
    inter-sample overshoot still lands at or below -1.0 dBTP in the final MP4.
    Silent input is copied untouched."""
    import subprocess, json, shutil
    stderr = subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-af",
         f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
         "-f", "null", "pipe:1"],
        capture_output=True, text=True).stderr
    m = None
    buf, collecting = [], False
    for line in stderr.splitlines():
        s = line.strip()
        if s.startswith("{") and not collecting:
            collecting, buf = True, [s]
        elif collecting:
            buf.append(s)
            if s.endswith("}"):
                try:
                    m = json.loads("\n".join(buf))
                except json.JSONDecodeError:
                    m = None
                break
    if not m or not float(m.get("input_i", -999)) > -99:
        # Silent or unmeasurable input: copy untouched rather than crash FFmpeg.
        shutil.copyfile(str(wav_path), str(out_path))
        return
    subprocess.run([
        "ffmpeg", "-y", "-i", str(wav_path), "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
        f"offset={m['target_offset']}:linear=true,"
        "alimiter=limit=0.794:attack=5:release=50:level=disabled",
        "-c:a", "pcm_s16le", str(out_path)
    ], check=True)


def _ease_in_out_cubic(p: float) -> float:
    """Eased S-curve: slow start, fast middle, slow end (cubic, no linear slides)."""
    p = max(0.0, min(1.0, p))
    if p < 0.5:
        return 4.0 * p * p * p
    return 1.0 - pow(-2.0 * p + 2.0, 3) / 2.0


def _direction_plan(plan: Plan, total_duration: float) -> list[dict]:
    """4-pillar direction plan: movement, light, camera, sound.
    Returns list of dicts (one per shot), each carrying an eased camera move
    every 1.5-2.2s (punch-in 1.0->1.12x, pan, or 3-frame anticipation pullback;
    never a linear slide longer than 2.2s)."""
    plan_entries = []
    seg_len = 1.8  # 1.5-2.2s windows that cycle through the 4 pillars
    n_windows = max(1, int(total_duration / seg_len))
    for w in range(n_windows):
        start = w * seg_len
        end = min((w + 1) * seg_len, total_duration)
        if end <= start:
            break
        seg_dur = max(0.1, end - start)
        pillar = ["movement", "light", "camera", "sound"][w % 4]
        moves = max(1, int(seg_dur / 0.9))
        plan_entries.append({
            "segment_start": start,
            "segment_end": end,
            "segment_dur": seg_dur,
            "pillar": pillar,
            "direction": ("punch_in", "pan", "pullback")[w % 3],
            "moves": moves,
        })
    return plan_entries

def render_video(plan: Plan, frames: list[Path], track: np.ndarray, durations: list[float],
                 out: Path, size: tuple[int, int] = (W, H), fps: int = FPS) -> Path:
    """KOMA ONE-style multi-panel renderer: halftone ink panels (#101012 on #F4F0E6,
    saturated red snapped to #DA291C) choreographed as manga pages synced to the
    voiceover beats, diegetic corner narration boxes, katakana SFX stamps, heavy
    impact captions, frame-1 flash hook card (0-1.8s), book-spread finale.
    Raw frames piped to ffmpeg, audio muxed in pass 2."""
    if not (len(frames) == len(plan.shots) == len(durations)):
        raise RuntimeError(f"frames/shots/durations mismatch ({len(frames)}/{len(plan.shots)}/{len(durations)})"
                           " — refusing to render a truncated video")
    import soundfile as sf
    wav = out.with_suffix(".wav")
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), track, SAMPLE_RATE, subtype="PCM_16")
    # Two-pass loudness normalization (-14 LUFS target): measure then apply
    wav_norm = out.with_suffix(".norm.wav")
    _loudnorm_wav(wav, wav_norm)

    # Manga Panels is the only renderer (no slideshow fallback): warm paper page,
    # PURE B&W ink panels. Spot color is UI/FX only (hook card, divider bars,
    # particles, katakana SFX, end bar) — never a tint over the artwork.
    Wd, Hd = size
    preset = genre_preset(plan.genre, plan.title)
    spot = tuple(int(preset["spot"][i:i + 2], 16) for i in (1, 3, 5))
    weights = _beat_weights(plan)
    safe_top = int(Hd * 0.08)
    right_clear = int(Wd * 230 / 1080)
    margin = max(6, int(Wd * 36 / 1080))      # 32-40px outer paper margins at 1080p
    card_h = int(Hd * 70 / 1920)  # flash card sits ABOVE the panel, inside the 0.08*Hd headroom
    hook_rect = (margin, safe_top, Wd - right_clear, safe_top + card_h)
    divider_y = int(Hd * 0.925)  # gutter just below the full-bleed panel floor (0.92*Hd)
    bw = max(2, int(Wd * 6 / 1080))           # 6px mitred ink border at 1080p (STYLE.md §2)
    hook_text = (plan.hook_card or _derive_hook_card(plan.shots)).upper()
    # Two passes, not one muxed pipe: ffmpeg -shortest with a stdin video input exits as soon as
    # the short WAV ends, racing the frame writer into a BrokenPipe on fast runners.
    silent = out.with_suffix(".silent.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", str(silent)]
    err_file = tempfile.TemporaryFile()  # stderr to file: no pipe deadlock, tail survives exceptions
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err_file)
    elapsed = 0.0
    # Build 4-pillar direction plan: movement/light/camera/sound segments every 1.8s
    direction_plan = _direction_plan(plan, sum(durations))
    # Map global time -> active direction-plan segment index
    def active_segment(global_t: float) -> dict | None:
        for seg in direction_plan:
            if seg["segment_start"] <= global_t < seg["segment_end"]:
                return seg
        return None
    try:
        for i, (shot, img_path, dur) in enumerate(zip(plan.shots, frames, durations)):
            prepared = []
            for pi_, (kind, rect, off) in enumerate(_panel_layouts(i, len(plan.shots), Wd, Hd, weights[i])):
                src_idx = (i + off) % len(frames)
                src = frames[src_idx]  # layout offset cycles to a DIFFERENT generated image per tile
                rw, rh = rect[2] - rect[0], rect[3] - rect[1]
                zwc, zhc = int(rw * 1.08), int(rh * 1.08)
                # character frame (shot 1) always gets the upper-third variant; the dominant
                # panel of a heavy beat holds on the face, filler tiles take wider quick cuts
                px, py, zm = (CHARACTER_CROP if (src_idx == 0 or (weights[i] == 1 and pi_ == 0))
                              else CROP_VARIANTS[(pi_ + i) % len(CROP_VARIANTS)])
                ink = halftone_manga_filter(crop_zoom(Image.open(src).convert("RGB"), zwc, zhc, px, py, zm))
                prepared.append((kind, rect, ink, zwc, zhc))
            n = max(1, round(dur * fps))
            for f in range(n):  # eased camera from the direction plan (replaces the linear drift)
                t = f / max(1, n - 1)
                # Eased virtual camera from the 4-pillar direction plan: each <=2.2s segment
                # eases 0->1->0 (no linear slides, no jumps at segment boundaries). Moves
                # cycle punch-in 1.0->1.12x, pullback 1.12x->1.0, and pan across the
                # 1.08x headroom, alternating pan direction per segment.
                g = elapsed + f / fps
                seg = active_segment(g)
                cam_zoom, cam_pan = 1.0, 0.0
                if seg:
                    sp = (g - seg["segment_start"]) / max(0.1, seg["segment_dur"])
                    ease = _ease_in_out_cubic(2 * sp if sp < 0.5 else 2 - 2 * sp)
                    if seg["direction"] == "punch_in":
                        cam_zoom = 1.0 + 0.12 * ease   # punch-in 1.0 -> 1.12x and back
                    elif seg["direction"] == "pullback":
                        cam_zoom = 1.12 - 0.12 * ease  # pullback 1.12x -> 1.0 and back
                    else:
                        cam_pan = (1.0 if direction_plan.index(seg) % 2 == 0 else -1.0) * ease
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
                    elif kind == "impact" and rect[2] - rect[0] > Hd * 0.2:  # beams only on full-width tiles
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
                    stagger = 0.05 if len(prepared) <= 4 else 0.015  # burst grids build in <0.2s
                    # start partly revealed so shot cuts never flash a blank beige frame
                    reveal = max(0.45, min(1.0, (f / fps - pi_ * stagger) / 0.12))
                    draw = ImageDraw.Draw(frame)
                    vw = max(1, int(rw * reveal))
                    # Crop a smaller source window for a real punch-in, then resize to
                    # panel dimensions. Pan uses the remaining 1.08x source headroom.
                    cw, ch = max(1, int(rw / cam_zoom)), max(1, int(rh / cam_zoom))
                    cx_off = int((zwc - cw) * (0.5 + cam_pan * 0.5))
                    cy_off = (zhc - ch) // 2
                    camera = ink.crop((cx_off, cy_off, cx_off + cw, cy_off + ch)).resize(
                        (rw, rh), Image.LANCZOS)
                    patch = camera.crop((rw - vw, 0, rw, rh))
                    if kind == "slanted" and reveal >= 0.99:
                        poly = _panel_polygon(rect, kind, i + pi_)
                        mask = Image.new("L", (rw, rh), 0)
                        ImageDraw.Draw(mask).polygon([(px - x0, py - y0) for px, py in poly], fill=255)
                        frame.paste(patch, (x0, y0), mask)
                        draw = ImageDraw.Draw(frame)
                        draw.polygon(poly, outline=INK, width=bw)
                    else:
                        frame.paste(patch, (x1 - vw, y0))
                        draw = ImageDraw.Draw(frame)
                        draw.rectangle([x1 - vw - bw, y0 - bw, x1 + bw, y1 + bw], outline=INK, width=bw)
                    if kind == "spotlight":  # circular spotlight panel
                        draw.ellipse(rect, outline=VERMILION, width=max(4, bw * 2))
                    if pi_ == 0 and kind in ("hero", "eyestrip", "page_right") and reveal >= 1.0:
                        _af_brackets(draw, rect, spot)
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
                if sfx:  # slam-pop: 1.6x -> 1.0x overshoot + 12fps boil (STYLE.md §4)
                    bt = f / fps
                    pop = 1.6 - 0.6 * min(1.0, bt / 0.12) if bt < 0.12 else \
                        (1.08 - 0.08 * (bt - 0.12) / 0.12 if bt < 0.24 else 1.0)
                    _draw_sfx(draw, sfx, main_rect, spot, scale=pop, boil_seed=1 + int(bt * 12) + i * 31)
                draw.rectangle([margin, divider_y, Wd - margin, divider_y + max(3, int(Hd * 0.008))],
                               fill=spot)  # spot divider bar (UI only)

                if i == len(plan.shots) - 1 and f / fps < 0.3:  # book card-flip cheat (vermilion sweep)
                    fx = int(Wd * (0.15 + 0.7 * (f / fps) / 0.3))
                    draw.line([(fx, int(Hd * 0.12)), (fx, int(Hd * 0.50))], fill=VERMILION, width=max(4, bw * 2))
                if prepared[0][0] == "page_left":  # book spread: spine shading, page numbers
                    pr = prepared[1][1] if len(prepared) > 1 else main_rect
                    spine_x = (main_rect[2] + pr[0]) // 2
                    for k in range(5):
                        shade = 200 - k * 18
                        draw.line([(spine_x - 6 + k * 3, main_rect[1]), (spine_x - 6 + k * 3, main_rect[3])],
                                  fill=(shade, shade, shade), width=3)
                    pfont = _font(max(14, int(Hd * 0.018)))
                    draw.text((main_rect[0] + 8, main_rect[3] - int(Hd * 0.028)), "12", font=pfont, fill=INK)
                    draw.text((pr[2] - 30, pr[3] - int(Hd * 0.028)), "13", font=pfont, fill=INK)
                    pass  # no speech bubble (audit: finale bubble duplicated the caption)
                if prepared[0][0] == "page_left" and f / fps >= max(0.0, dur - 0.8):  # end card AFTER the VO line
                    ex0 = main_rect[0]
                    ex1 = prepared[1][1][2] if len(prepared) > 1 else main_rect[2]
                    ey0 = int(Hd * 0.68)
                    ey1 = min(int(Hd * 0.74), ey0 + int(Hd * 0.055))
                    draw.rectangle([ex0, ey0, ex1, ey1], fill=spot, outline=INK, width=bw)
                    font_jp, kana = _font_jp(max(18, int((ey1 - ey0) * 0.58)))
                    label = "つづく TO BE CONTINUED" if kana else "TO BE CONTINUED"
                    tw = draw.textlength(label, font=font_jp)
                    bbox = draw.textbbox((0, 0), label, font=font_jp)
                    th = bbox[3] - bbox[1]
                    draw.text(((ex0 + ex1 - tw) / 2, ey0 + max(0, ((ey1 - ey0) - th) // 2 - bbox[1])),
                              label, font=font_jp, fill=(255, 255, 255))
                # progressive synced captions (every word of every beat, never clipped to 4 words)
                # Caption safe zone clamp: y within 14%..74% of Hd
                cap_y = (main_rect[3] - int(Hd * 0.055)) if i == 0 else int(Hd * 0.62)
                cap_y = max(int(Hd * 0.14), min(cap_y, int(Hd * 0.74) - int(Hd * 0.032)))
                _impact_caption(draw, shot.narration, cap_y, Wd, Hd, progress=t, spot=spot)
                _corner_tag(draw, _corner_tag_text(i, len(plan.shots)), main_rect)
                # Frame 1: zero spoiler banner / no hook card flash
                # KOMA ONE impact flash (2f inverted on midpoint/climax cuts) + beat shake + paper grain
                if fps >= 12 and i in (len(plan.shots) // 2, len(plan.shots) - 2) and i > 0 and f < 2:
                    frame = _invert_impact_frame(frame, spot)
                elif Wd >= 400 and (sfx or i in (len(plan.shots) // 2, len(plan.shots) - 2)):
                    sx, sy = _shake_offset(f / fps, amp=max(4.0, Wd * 0.014), seed=i + 1)
                    if sx or sy:
                        shifted = Image.new("RGB", size, PAPER)
                        shifted.paste(frame, (sx, sy))
                        frame = shifted
                if Wd >= 400:
                    arr = np.clip(np.asarray(frame, dtype=np.int16) + _paper_grain(Wd, Hd), 0, 255).astype(np.uint8)
                    frame = Image.fromarray(arr, mode="RGB")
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
    mux = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(wav_norm),
                          "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                          "-c:a", "aac", "-shortest", str(out)], capture_output=True, text=True)
    silent.unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    wav_norm.unlink(missing_ok=True)
    if mux.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {mux.stderr[-500:]}")
    return out


# ---------------------------------------------------------------- upload (YouTube, resumable; no resume-on-308)
def upload_video(cfg: Config, mp4: Path, title: str, description: str,
                 tags: list[str] | tuple = ("anime", "shorts")) -> str:
    r = requests.post("https://oauth2.googleapis.com/token", timeout=30, data={
        "client_id": cfg.yt_client_id, "client_secret": cfg.yt_client_secret,
        "refresh_token": cfg.yt_refresh_token, "grant_type": "refresh_token"})
    token = (r.json() or {}).get("access_token") if r.status_code == 200 else None
    if not token:
        raise RuntimeError(f"YouTube token exchange failed: {r.text[:300]}")
    meta = {"snippet": {"title": title[:100], "description": description[:5000], "categoryId": "24",
                        "tags": list(tags)[:15]},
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
        watch = {m.strip() for m in cfg.ag_text_model.split(",") if m.strip()}
        watch |= {cfg.ag_image_model, cfg.ag_image_fallback_model, *cfg.ag_image_models}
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
    texts = [s.narration for s in plan.shots]
    # default path forwards the per-script map; injected 2-arg test doubles keep working
    clips = tts_fn(texts, voice) if tts_fn else narrate(texts, voice, plan.tts_pronunciation_map)
    preset = genre_preset(plan.genre, plan.title)
    try:
        save_plan(plan, frames_dir.parent / "plan.json")
    except Exception as e:  # noqa: BLE001
        log.warning("could not save plan.json: %s", e)
    track, durations = build_mix(clips, preset["mood"], foley=True)  # ducked mood bed + KOMA ONE foley
    log.info("mix: genre=%s spot=%s particles=%s mood=%s",
             preset["genre"], preset["spot"], preset["particles"], preset["mood"])
    render_video(plan, frames, track, durations, out)
    log.info("rendered %s (%.1fs)", out, sum(durations))
    if plan.source_id:  # burn the theory only once a render exists (plan-only/gate failures stay reusable)
        try:
            from reddit_theories import mark_used
            mark_used({"id": plan.source_id, "title": plan.title, "subreddit": "youtube-short"},
                      Path(cfg.used_theories_path))
        except Exception as e:  # noqa: BLE001 — dedupe log must never fail a good render
            log.warning("used-theories log update failed: %s", e)
    if render_only:
        return out
    desc, tags = build_upload_text(plan)  # yt-seo: snippet-first description + disambiguation tags
    vid = upload_video(cfg, out, plan.title, desc, tags)
    try:
        record(state, state_path, plan.title, vid, today=today)
    except Exception as e:  # noqa: BLE001 — uploaded but unrecorded: scream the id, then fail loud
        log.error("CRITICAL uploaded-but-unrecorded video %s (title %r): state write failed: %s",
                  vid, plan.title, e)
        raise
    log.info("uploaded https://youtu.be/%s", vid)
    return out


# ---------------------------------------------------------------- render-only (offline / cached plan)
def save_plan(plan: Plan, path: Path) -> Path:
    """Serialize a Plan to JSON so it can be re-rendered locally with --from-plan."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": plan.title,
        "character": plan.character,
        "genre": plan.genre,
        "hook_card": plan.hook_card,
        "protagonist_gender": plan.protagonist_gender,
        "source_id": plan.source_id,
        "visual_subject": plan.visual_subject,
        "tts_pronunciation_map": plan.tts_pronunciation_map,
        "shots": [
            {"narration": s.narration, "image_prompt": s.image_prompt, "character": s.character}
            for s in plan.shots
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_plan(path: Path) -> Plan:
    """Load a validated Plan previously written by save_plan() or hand-authored JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"plan {path} must contain a JSON object")

    title = data.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"plan {path} must have a non-empty string title")

    raw_shots = data.get("shots")
    if not isinstance(raw_shots, list) or not 3 <= len(raw_shots) <= 20:
        raise ValueError(f"plan {path} must contain between 3 and 20 shots")

    shots = []
    for i, shot in enumerate(raw_shots):
        if not isinstance(shot, dict):
            raise ValueError(f"plan {path} shot {i + 1} must be a JSON object")
        narration = shot.get("narration")
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError(f"plan {path} shot {i + 1} must have non-empty string narration")
        narration = _sanitize_script_text(narration)
        image_prompt = shot.get("image_prompt", "manga panel")
        character = shot.get("character", i == 0)
        if not isinstance(image_prompt, str) or not isinstance(character, bool):
            raise ValueError(f"plan {path} shot {i + 1} has invalid image_prompt or character type")
        shots.append(Shot(narration, image_prompt.strip(), character))

    optional_text = {
        "character": "",
        "genre": "Mystery",
        "hook_card": "",
        "protagonist_gender": "neutral",
        "source_id": "",
    }
    for field in optional_text:
        if field in data and not isinstance(data[field], str):
            raise ValueError(f"plan {path} field {field!r} must be a string")
    visual_subject = data.get("visual_subject")
    pronunciation_map = data.get("tts_pronunciation_map")
    if visual_subject is not None and not isinstance(visual_subject, dict):
        raise ValueError(f"plan {path} field 'visual_subject' must be an object")
    if pronunciation_map is not None and not isinstance(pronunciation_map, dict):
        raise ValueError(f"plan {path} field 'tts_pronunciation_map' must be an object")

    return Plan(
        title=title.strip(),
        character=data.get("character", "").strip(),
        shots=shots,
        genre=data.get("genre", "Mystery").strip() or "Mystery",
        hook_card=data.get("hook_card", "").strip() or _derive_hook_card(shots),
        protagonist_gender=data.get("protagonist_gender", "neutral").strip() or "neutral",
        source_id=data.get("source_id", "").strip(),
        visual_subject=visual_subject,
        tts_pronunciation_map=pronunciation_map,
    )


def _split_voice_wav(wav_path: Path, beats: list[str]) -> list[np.ndarray]:
    """Load a mono/stereo WAV, resample to SAMPLE_RATE, and split into per-beat clips.
    Snaps beat boundaries to real silence gaps closest to cumulative word-length targets
    so sentences never get cut mid-word and captions stay locked to narration."""
    import soundfile as sf
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        new_len = int(round(len(data) * SAMPLE_RATE / sr))
        x_old = np.linspace(0.0, 1.0, len(data))
        x_new = np.linspace(0.0, 1.0, new_len)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    trimmed = _trim_silence(data, margin_ms=50)
    n_beats = len(beats)
    if n_beats <= 1:
        return [trimmed]
    # Detect silence gaps >= 0.18s inside trimmed audio
    win = int(SAMPLE_RATE * 0.02)
    n_win = len(trimmed) // win
    gap_mids: list[int] = []
    if n_win > 0:
        rms = np.sqrt(np.mean(trimmed[:n_win * win].reshape(n_win, win) ** 2, axis=1))
        thresh = max(0.008, float(np.percentile(rms, 90)) * 0.08)
        silent = rms <= thresh
        in_gap, start = False, 0
        for idx, s in enumerate(silent):
            if s and not in_gap:
                in_gap, start = True, idx
            elif not s and in_gap:
                in_gap = False
                if (idx - start) >= 9 and start > 0:  # >= 180ms internal pause
                    gap_mids.append(((start + idx) // 2) * win)
    # Target cumulative proportions by spoken character length (more accurate than word count)
    weights = [max(4, len(b.strip())) for b in beats]
    total_w = float(sum(weights))
    targets = []
    acc = 0.0
    for w in weights[:-1]:
        acc += w
        targets.append(int(round(len(trimmed) * (acc / total_w))))
    # Snap each boundary to the best strictly-increasing silence gap via DP if enough gaps exist
    if len(gap_mids) >= n_beats - 1:
        k = n_beats - 1
        m = len(gap_mids)
        INF = 10**18
        dp = [[INF] * m for _ in range(k)]
        prev = [[-1] * m for _ in range(k)]
        for j in range(m):
            dp[0][j] = abs(gap_mids[j] - targets[0])
        for i in range(1, k):
            for j in range(i, m):
                cost = abs(gap_mids[j] - targets[i])
                best_p, best_v = -1, INF
                for p in range(i - 1, j):
                    if dp[i - 1][p] < best_v:
                        best_v, best_p = dp[i - 1][p], p
                dp[i][j] = best_v + cost
                prev[i][j] = best_p
        last_j = min(range(k - 1, m), key=lambda j: dp[k - 1][j])
        cuts = [0] * k
        cur = last_j
        for i in range(k - 1, -1, -1):
            cuts[i] = gap_mids[cur]
            cur = prev[i][cur]
    else:
        cuts = targets
    bounds = [0] + cuts + [len(trimmed)]
    clips = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = _trim_silence(trimmed[a:b], margin_ms=40) if b > a else np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        clips.append(seg)
    return clips


def _synthetic_voice_clips(beats: list[str]) -> list[np.ndarray]:
    """Offline fallback cadence clips when no voice WAV or TTS engine is available."""
    clips = []
    for i, b in enumerate(beats):
        dur = max(0.7, len(b.split()) / 2.65)
        n = int(dur * SAMPLE_RATE)
        t = np.arange(n) / SAMPLE_RATE
        car = np.sin(2 * np.pi * (145 + i * 8) * t) + 0.35 * np.sin(2 * np.pi * 290 * t)
        env = (np.abs(np.sin(2 * np.pi * 4.2 * t)) ** 1.4) * np.minimum(1.0, np.minimum(t / 0.04, np.maximum(0.0, dur - t) / 0.04))
        clips.append((car * env * 0.32).astype(np.float32))
    return clips


def _procedural_fallback_frames(n: int, out_dir: Path) -> list[Path]:
    """Generate simple halftone manga panels locally when --frames-dir has no PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = out_dir / f"shot_{i:02d}.png"
        base = np.tile(np.linspace(55, 235, 720).astype(np.uint8), (1280, 1))
        img = Image.fromarray(np.stack([base] * 3, 2)).convert("RGB")
        d = ImageDraw.Draw(img)
        d.ellipse([260, 420, 520, 680], fill=(255, 0, 0))
        for k in range(8):
            y = 140 + k * 110
            d.line([(60, y), (660, y + 100)], fill=(15, 15, 15), width=6)
        halftone_manga_filter(img).save(p)
        paths.append(p)
    return paths


def render_from_plan(plan_path: Path, *, frames_dir: Path = Path("build/frames"),
                     out: Path = Path("output_short.mp4"), voice_wav: Path | None = None,
                     tts_backend: str = "auto", voice: str | None = None, size: tuple[int, int] = (W, H),
                     fps: int = FPS, foley: bool = True) -> Path:
    """Pure render-only pipeline: loads a plan JSON, reuses local PNG frames (no LLM/image API
    calls, no YouTube upload, no state.json write), synthesizes or loads narration, and renders MP4."""
    plan = load_plan(plan_path)
    score = score_script(plan)
    beats = [s.narration for s in plan.shots]
    log.info("render-only plan %r (%d beats) — score %.1f/100 [%s]",
             plan.title, len(beats), score["overall"], score["verdict"])
    # Gather existing PNG/JPG frames in frames_dir (or synthesize fallbacks if empty)
    existing = sorted([x for x in Path(frames_dir).glob("*") if x.suffix.lower() in (".png", ".jpg", ".jpeg")]) if Path(frames_dir).exists() else []
    if existing:
        frames = [existing[i % len(existing)] for i in range(len(beats))]
    else:
        log.warning("no frames in %s — generating procedural fallback panels", frames_dir)
        frames = _procedural_fallback_frames(len(beats), Path(frames_dir))
    # Voiceover: an explicitly requested WAV is required; otherwise use the selected TTS backend.
    if voice_wav is not None:
        wav_path = Path(voice_wav)
        if not wav_path.is_file():
            raise FileNotFoundError(f"voice WAV not found: {wav_path}")
        clips = _split_voice_wav(wav_path, beats)
    elif tts_backend == "synthetic":
        clips = _synthetic_voice_clips(beats)
    else:
        cfg = load_config()
        voice = voice or voice_for_plan(plan, cfg)
        old_env = os.environ.get("TTS_BACKEND")
        if tts_backend in ("edge", "kokoro"):
            os.environ["TTS_BACKEND"] = tts_backend
        try:
            clips = narrate(beats, voice, plan.tts_pronunciation_map)
        except Exception as e:  # noqa: BLE001
            log.warning("TTS backend %r unavailable (%s); falling back to synthetic cadence clips", tts_backend, e)
            clips = _synthetic_voice_clips(beats)
        finally:
            if tts_backend in ("edge", "kokoro"):
                if old_env is None:
                    os.environ.pop("TTS_BACKEND", None)
                else:
                    os.environ["TTS_BACKEND"] = old_env
    preset = genre_preset(plan.genre, plan.title)
    track, durations = build_mix(clips, preset["mood"], foley=foley)
    render_video(plan, frames, track, durations, out, size=size, fps=fps)
    log.info("render-only complete: %s (%.1fs, %dx%d @ %dfps)", out, sum(durations), size[0], size[1], fps)
    return out
