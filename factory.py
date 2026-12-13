"""Cloud Anime Shorts Factory — rewrite.

One story per run: providers in sequence Antigravity -> OpenRouter -> Agnes
for both text and images (one stage built per shot/plan, next on failure).
Kokoro reads, Pillow+ffmpeg render a 1080x1920 Short, YouTube uploads it.
Everything else the original had (multi-part arcs, provider fallback chains,
repair loops, music/foley/CTA/thumbnail, word-synced captions) is deleted;
see README "Deleted on purpose".
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import random
import subprocess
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
STYLE_SUFFIX = ("anime film still, vertical 9:16 composition, cinematic light, "
                "no text, no watermark, no logo")


# ---------------------------------------------------------------- config
def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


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
    openrouter_models: tuple = ("nvidia/nemotron-3-ultra-550b-a55b:free",
                                "cohere/north-mini-code:free",
                                "google/gemma-4-26b-a4b-it:free", "openrouter/free")
    openrouter_image_model: str = "google/gemini-3.1-flash-image-preview"
    agnes_key: str = ""
    agnes_text_model: str = "agnes-2.5-flash"
    agnes_image_model: str = "agnes-image-2.5-flash"
    voice: str = "af_heart"
    shots: int = 10
    plan_candidates: int = 3
    privacy: str = "public"
    yt_client_id: str = ""
    yt_client_secret: str = ""
    yt_refresh_token: str = ""


def load_config() -> Config:
    load_dotenv()
    g = lambda k, d="": os.environ.get(k, d).strip()  # noqa: E731
    models = tuple(m.strip() for m in g("OPENROUTER_MODELS").split(",") if m.strip())
    return Config(
        openrouter_key=g("OPENROUTER_API_KEY"),
        openrouter_models=models or ("nvidia/nemotron-3-ultra-550b-a55b:free",
                                     "cohere/north-mini-code:free",
                                     "google/gemma-4-26b-a4b-it:free", "openrouter/free"),
        ag_refresh_token=g("ANTIGRAVITY_REFRESH_TOKEN"),
        ag_client_id=g("ANTIGRAVITY_OAUTH_CLIENT_ID"),
        ag_client_secret=g("ANTIGRAVITY_OAUTH_CLIENT_SECRET"),
        ag_project_id=g("ANTIGRAVITY_PROJECT_ID"),
        ag_text_model=g("ANTIGRAVITY_TEXT_MODEL", "gemini-3-flash") or "gemini-3-flash",
        ag_image_model=g("ANTIGRAVITY_IMAGE_MODEL", "gemini-3.1-flash-image") or "gemini-3.1-flash-image",
        openrouter_image_model=g("OPENROUTER_IMAGE_MODEL", "google/gemini-3.1-flash-image-preview")
        or "google/gemini-3.1-flash-image-preview",
        agnes_key=g("AGNES_API_KEY"),
        agnes_text_model=g("AGNES_TEXT_MODEL", "agnes-2.5-flash") or "agnes-2.5-flash",
        agnes_image_model=g("AGNES_IMAGE_MODEL", "agnes-image-2.5-flash") or "agnes-image-2.5-flash",
        voice=g("KOKORO_VOICE", "af_heart") or "af_heart",
        shots=max(3, int(g("SHOTS_PER_SHORT") or 10)),
        plan_candidates=max(1, int(g("PLAN_CANDIDATES") or 3)),
        privacy=g("PUBLISH_PRIVACY", "public").lower(),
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


def parse_plan(text: str) -> Plan:
    """JSON reply -> Plan. Raises ValueError on anything unusable; caller aborts the run."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    shots = [Shot(str(s.get("narration", "")).strip(), str(s.get("image_prompt", "")).strip(),
                  bool(s.get("character")))
             for s in data.get("shots") or [] if isinstance(s, dict)]
    shots = [s for s in shots if s.narration and s.image_prompt]
    if len(shots) < 3:
        raise ValueError(f"plan has only {len(shots)} usable shot(s), need >= 3")
    title = str(data.get("title", "")).strip()[:100] or "Untitled"
    return Plan(title, str(data.get("character", "")).strip(), shots)


PROMPT = """\
Write one ~50-second vertical anime Short as JSON only, no prose outside the JSON:
{{"title": "...", "character": "<one-line appearance: age, hair, clothes>",
  "shots": [{{"narration": "<1-2 short spoken sentences, 3-13 words per beat; vary lengths: some 3-6 word punches, some 10-13 word beats>",
               "image_prompt": "<concrete scene, place, action, objects>",
               "character": true/false}}]}}
Exactly {n} shots (~110 words total). Shot 1 narration must open on the stake — a person against one broken rule
or price — never weather, scenery or "once upon a time". End on a resolution.
Most shots character=false (places, objects, inserts); character shots share the character above."""


# ------------------------------------------------- Antigravity OAuth (stage 1)
# shortcut: fixed IDE user-agent; upgrade to the release-feed lookup if Google rejects it.
_AG_UA = "antigravity/ide/2.5.5 darwin/arm64"
_AG_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
_token_cache: dict = {}


def _ag_token(cfg: Config) -> str:
    if _token_cache.get("refresh") == cfg.ag_refresh_token and _token_cache.get("token"):
        return _token_cache["token"]
    if not cfg.ag_refresh_token or not cfg.ag_client_id:
        raise RuntimeError("ANTIGRAVITY_REFRESH_TOKEN / ANTIGRAVITY_OAUTH_CLIENT_ID not set")
    data = {"grant_type": "refresh_token", "refresh_token": cfg.ag_refresh_token,
            "client_id": cfg.ag_client_id}
    if cfg.ag_client_secret:
        data["client_secret"] = cfg.ag_client_secret
    r = requests.post("https://oauth2.googleapis.com/token", data=data, timeout=30)
    token = (r.json() or {}).get("access_token") if r.status_code == 200 else None
    if not token:
        raise RuntimeError(f"Antigravity token refresh -> {r.status_code}: {r.text[:300]}")
    _token_cache.update(refresh=cfg.ag_refresh_token, token=token)
    return token


def _ag_stream(cfg: Config, model: str, request: dict, request_type: str, timeout: float) -> dict:
    """One streamGenerateContent call; returns merged candidates body. Raises on non-200."""
    if not cfg.ag_project_id:
        raise RuntimeError("ANTIGRAVITY_PROJECT_ID not set")
    r = requests.post(_AG_URL, stream=True, timeout=timeout, headers={
        "Authorization": f"Bearer {_ag_token(cfg)}", "Content-Type": "application/json",
        "Accept": "text/event-stream", "User-Agent": _AG_UA}, json={
        "project": cfg.ag_project_id, "requestId": str(uuid.uuid4()), "request": request,
        "model": model, "userAgent": "antigravity", "requestType": request_type})
    if r.status_code != 200:
        raise RuntimeError(f"Antigravity {model} -> {r.status_code}: {r.text[:300]}")
    parts: list[dict] = []
    for raw in r.iter_lines():
        line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw or "").strip()
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        try:
            body = json.loads(line[5:])
        except ValueError:
            continue
        body = body.get("response", body) if isinstance(body, dict) else {}
        for cand in body.get("candidates") or []:
            parts += [p for p in (cand.get("content") or {}).get("parts") or [] if isinstance(p, dict)]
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
        content = (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        if len(content.split()) < 40:  # reasoning model spent the reply thinking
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


def plan_story(cfg: Config, prompt: str | None = None, temperature: float = 0.9) -> Plan:
    """Provider sequence Antigravity -> OpenRouter -> Agnes; first usable plan wins."""
    prompt = prompt or PROMPT.format(n=cfg.shots)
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


REPAIR_ROUNDS = 2
_CANDIDATE_TEMPS = (0.9, 1.15, 0.7)


def improve_plan(cfg: Config, gen_fn=None) -> tuple[Plan, dict]:
    """Best-of-N candidates scored locally, then score-guided repair rounds.

    gen_fn(prompt|None, temperature) -> Plan; defaults to the real provider chain.
    Returns (best_plan, best_score). Repair triggers while overall < 75 or any
    dimension < 60, injecting the weakest dimension's detail + fix_hint.
    """
    gen_fn = gen_fn or (lambda prompt, temp: plan_story(cfg, prompt, temp))
    best_plan, best_score = None, None
    def consider(plan: Plan) -> dict:
        nonlocal best_plan, best_score
        s = score_script(plan)
        if best_score is None or s["overall"] > best_score["overall"]:
            best_plan, best_score = plan, s
        return s
    for i in range(max(1, cfg.plan_candidates)):
        consider(gen_fn(None, _CANDIDATE_TEMPS[i % len(_CANDIDATE_TEMPS)]))
    log.info("best-of-%d: %s %.1f (%s)", cfg.plan_candidates, best_plan.title,
             best_score["overall"], best_score["verdict"])
    repairs = 0
    while repairs < REPAIR_ROUNDS and (best_score["overall"] < 75
                                       or min(d["score"] for d in best_score["dimensions"].values()) < 60):
        weak = best_score["weakest"]
        wd = best_score["dimensions"][weak]
        repair_prompt = (
            PROMPT.format(n=cfg.shots)
            + f"\nPrevious draft scored {best_score['overall']:.1f} ({best_score['verdict']}). "
              f"WEAKEST: {weak} ({wd['score']}/100) — {wd['detail']}. Fix: {wd['fix_hint']}. "
              "Rewrite the whole script applying this fix; keep the JSON shape exactly.")
        repairs += 1
        s = consider(gen_fn(repair_prompt, _CANDIDATE_TEMPS[(cfg.plan_candidates + repairs) % len(_CANDIDATE_TEMPS)]))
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


# ---------------------------------------------------------------- images (Antigravity -> OpenRouter -> Agnes)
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


def _or_image(cfg: Config, prompt: str) -> bytes:
    # shortcut: fresh render only (no reference edit in this OpenAI-style shape)
    if not cfg.openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    r = requests.post("https://openrouter.ai/api/v1/images/generations", timeout=300,
                      headers={"Authorization": f"Bearer {cfg.openrouter_key}",
                               "Content-Type": "application/json"},
                      json={"model": cfg.openrouter_image_model, "prompt": prompt,
                            "response_format": "b64_json"})
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter image -> {r.status_code}: {r.text[:300]}")
    first = (r.json().get("data") or [{}])[0]
    if first.get("b64_json"):
        return base64.b64decode(first["b64_json"])
    if first.get("url"):
        return requests.get(first["url"], timeout=120).content
    raise RuntimeError("OpenRouter image returned no image")


def _agnes_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    if not cfg.agnes_key:
        raise RuntimeError("AGNES_API_KEY not set")
    payload: dict = {"model": cfg.agnes_image_model, "prompt": prompt, "size": "2K", "ratio": "9:16",
                     "return_base64": True, "extra_body": {"response_format": "b64_json"}}
    if reference:
        payload["extra_body"]["image"] = [f"data:image/png;base64,{base64.b64encode(reference).decode()}"]
    r = requests.post("https://apihub.agnes-ai.com/v1/images/generations", timeout=300,
                      headers={"Authorization": f"Bearer {cfg.agnes_key}",
                               "Content-Type": "application/json"}, json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"Agnes image -> {r.status_code}: {r.text[:300]}")
    first = (r.json().get("data") or [{}])[0]
    if first.get("b64_json"):
        return base64.b64decode(first["b64_json"])
    if first.get("url"):
        return requests.get(first["url"], timeout=120).content
    raise RuntimeError("Agnes image returned no image")


def _shot_image(cfg: Config, prompt: str, reference: bytes | None) -> bytes:
    """Antigravity -> OpenRouter -> Agnes for one shot; first success wins."""
    errors = []
    for name, fn in (("antigravity", lambda: _ag_image(cfg, prompt, reference)),
                     ("openrouter", lambda: _or_image(cfg, prompt)),
                     ("agnes", lambda: _agnes_image(cfg, prompt, reference))):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — fall through the provider sequence
            errors.append(f"{name}: {e}")
            log.warning("image via %s failed (%s); trying next provider", name, e)
    raise RuntimeError("; ".join(errors))


def make_images(plan: Plan, cfg: Config, out_dir: Path) -> list[Path]:
    """First character shot becomes the reference; later character shots edit it where supported."""
    if not (cfg.ag_refresh_token or cfg.openrouter_key or cfg.agnes_key):
        raise RuntimeError("no image provider credentials (ANTIGRAVITY_REFRESH_TOKEN / OPENROUTER_API_KEY / AGNES_API_KEY)")
    out_dir.mkdir(parents=True, exist_ok=True)
    canon: bytes | None = None
    paths: list[Path] = []
    for i, shot in enumerate(plan.shots):
        prompt = shot.image_prompt
        if shot.character and plan.character:
            prompt += f". Character: {plan.character}"
        full = f"{prompt}. {STYLE_SUFFIX}"
        data, last = None, None
        # shortcut: retry the whole sequence once with the bare scene prompt —
        # safety filters false-positive on some suffix/character wording.
        for attempt_prompt in dict.fromkeys([full, shot.image_prompt]):
            try:
                data = _shot_image(cfg, attempt_prompt, canon if shot.character else None)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                log.warning("image %d failed (%s); retrying bare prompt", i + 1, e)
        if data is None:
            raise RuntimeError(f"shot {i + 1} image failed: {last}")
        if shot.character and canon is None:
            canon = data
        p = out_dir / f"shot_{i:02d}.png"
        p.write_bytes(data)
        paths.append(p)
        log.info("image %d/%d %s", i + 1, len(plan.shots), p.name)
    return paths


# ---------------------------------------------------------------- narration (Kokoro, local)
MODEL_DIR = Path("models/kokoro")
_KOKORO_URL = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
               "model-files-v1.0/kokoro-v1.0.onnx")
_VOICE_URL = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/{name}.bin"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest.with_suffix(".part"), "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            dest.with_suffix(".part").replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            log.warning("download %s attempt %d: %s", dest.name, attempt, e)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def _ensure_kokoro(voice: str) -> tuple[Path, Path]:
    model, voices = MODEL_DIR / "kokoro-v1.0.onnx", MODEL_DIR / "voices-v1.0.bin"
    if not model.exists():
        _download(_KOKORO_URL, model)
    if not voices.exists():
        single = MODEL_DIR / f"{voice}.bin"
        if not single.exists():
            _download(_VOICE_URL.format(name=voice), single)
        packed = np.fromfile(single, dtype=np.float32).reshape(510, 1, 256)
        with open(voices, "wb") as fh:  # file object: np.savez must not append .npz
            np.savez(fh, **{voice: packed})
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


# ---------------------------------------------------------------- render (Pillow -> ffmpeg)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _cover(img: Image.Image, w: int, h: int) -> Image.Image:
    """Scale+center-crop to exactly w:h (the 1.08x Ken Burns headroom lives in the caller)."""
    scale = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def _caption(draw: ImageDraw.ImageDraw, text: str, size: tuple[int, int]) -> None:
    w, h = size
    font = _font(max(28, w // 24))
    lines, cur = [], ""
    for word in text.split():
        if draw.textlength(f"{cur} {word}".strip(), font=font) > w * 0.86 and cur:
            lines.append(cur); cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    lh = font.size + 12 if hasattr(font, "size") else 40
    box_h = lh * len(lines) + 36
    draw.rectangle([w * 0.06, h - box_h - h * 0.04, w * 0.94, h - h * 0.04], fill=(0, 0, 0, 170))
    y = h - box_h - h * 0.04 + 18
    for line in lines:
        x = (w - draw.textlength(line, font=font)) / 2
        draw.text((x, y), line, font=font, fill=(255, 255, 255))
        y += lh


def render_video(plan: Plan, frames: list[Path], track: np.ndarray, durations: list[float],
                 out: Path, size: tuple[int, int] = (W, H), fps: int = FPS) -> Path:
    """Ken Burns per shot, caption burned in, raw frames piped to ffmpeg with the wav."""
    if len(frames) != len(plan.shots):
        raise RuntimeError(f"{len(frames)} images for {len(plan.shots)} shots — refusing to render blank panels")
    import soundfile as sf
    wav = out.with_suffix(".wav")
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), track, SAMPLE_RATE, subtype="PCM_16")

    zw, zh = int(size[0] * 1.08), int(size[1] * 1.08)
    # Two passes, not one muxed pipe: ffmpeg -shortest with a stdin video input exits as soon as
    # the short WAV ends, racing the frame writer into a BrokenPipe on fast runners.
    silent = out.with_suffix(".silent.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i, (shot, img_path, dur) in enumerate(zip(plan.shots, frames, durations)):
            base = _cover(Image.open(img_path).convert("RGB"), zw, zh)
            n = max(1, round(dur * fps))
            for f in range(n):  # slow drift across the headroom, direction alternates per shot
                t = f / max(1, n - 1)
                x = int((zw - size[0]) * (t if i % 2 == 0 else 1 - t))
                frame = base.crop((x, (zh - size[1]) // 2, x + size[0], (zh - size[1]) // 2 + size[1])).copy()
                _caption(ImageDraw.Draw(frame, "RGBA"), shot.narration, size)
                proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace")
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
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"published": []}


def already_today(state: dict, today: str | None = None) -> bool:
    return any(p.get("date") == (today or date.today().isoformat()) for p in state.get("published", []))


def record(state: dict, path: Path, title: str, video_id: str) -> None:
    state.setdefault("published", []).append(
        {"date": date.today().isoformat(), "title": title, "video_id": video_id})
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- pipeline
def run(*, render_only: bool = False, plan_only: bool = False, cfg: Config | None = None,
        plan_fn=plan_story, image_fn=make_images, tts_fn=None,
        out: Path = Path("output_short.mp4"), frames_dir: Path = Path("build/frames"),
        state_path: Path = Path("state.json")) -> Path:
    cfg = cfg or load_config()
    state = load_state(state_path)
    if not render_only and not plan_only and already_today(state):
        log.info("already published today — stopping (duplicate triggers cost nothing)")
        return out
    def _gen(prompt, temperature):
        try:
            return plan_fn(cfg, prompt, temperature)
        except TypeError:  # legacy one-arg plan_fn (tests/fakes)
            return plan_fn(cfg)
    plan, score = improve_plan(cfg, gen_fn=_gen)
    beats = [s.narration for s in plan.shots]
    if plan_only:  # scorecard preview: no gate, no images/TTS/upload
        print(format_scorecard(score, beats))
        return out
    enforce_gate(plan, score)  # before any image/TTS spend
    frames = image_fn(plan, cfg, frames_dir)
    clips = (tts_fn or (lambda texts, voice: narrate(texts, voice)))(
        [s.narration for s in plan.shots], cfg.voice)
    track, durations = build_track(clips)
    render_video(plan, frames, track, durations, out)
    log.info("rendered %s (%.1fs)", out, sum(durations))
    if render_only:
        return out
    desc = "\n\n".join(s.narration for s in plan.shots)
    vid = upload_video(cfg, out, plan.title, desc)
    record(state, state_path, plan.title, vid)
    log.info("uploaded https://youtu.be/%s", vid)
    return out
