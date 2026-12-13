"""Cloud Anime Shorts Factory — rewrite.

One story per run: OpenRouter (free models) plans the shots, Workers AI
(FLUX) draws them, Kokoro reads them, Pillow+ffmpeg render a 1080x1920
Short, YouTube uploads it. These are the providers whose secrets this repo
already has — Antigravity OAuth needs a client_secret that was never stored,
which is why the original pipeline's GH runs fell back to exactly these.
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
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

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
    # Existing repo secrets: OpenRouter (text) + Workers AI (images)
    openrouter_key: str = ""
    openrouter_models: tuple = ("nvidia/nemotron-3-ultra-550b-a55b:free",
                                "cohere/north-mini-code:free",
                                "google/gemma-4-26b-a4b-it:free", "openrouter/free")
    cf_token: str = ""
    cf_account_id: str = ""
    voice: str = "af_heart"
    shots: int = 8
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
        cf_token=g("CFAI_TOKEN"),
        cf_account_id=g("CF_ACCOUNT_ID") or g("R2_ACCOUNT_ID"),
        voice=g("KOKORO_VOICE", "af_heart") or "af_heart",
        shots=max(3, int(g("SHOTS_PER_SHORT") or 8)),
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
  "shots": [{{"narration": "<2-3 spoken sentences>", "image_prompt": "<concrete scene, place, action, objects>",
               "character": true/false}}]}}
Exactly {n} shots. Shot 1 narration must open on the stake — a person against one broken rule
or price — never weather, scenery or "once upon a time". End on a resolution.
Most shots character=false (places, objects, inserts); character shots share the character above."""


# ---------------------------------------------------------------- planning (OpenRouter, text)
def plan_story(cfg: Config) -> Plan:
    # shortcut: free upstreams 429 when busy, so walk the model list; no per-model retry.
    if not cfg.openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    last = "no models"
    for model in cfg.openrouter_models:
        payload = {"model": model, "temperature": 0.9,
                   "messages": [{"role": "user", "content": PROMPT.format(n=cfg.shots)}]}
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


# ---------------------------------------------------------------- images (Workers AI / FLUX)
_SCHNELL = "@cf/black-forest-labs/flux-1-schnell"      # fixed 1024x1024, prompt only
_KLEIN = "@cf/black-forest-labs/flux-2-klein-4b"       # identity edit: multipart input_image


def _cf_decode(resp: requests.Response, model: str) -> bytes:
    if resp.headers.get("content-type", "").startswith("image/"):
        return resp.content
    result = (resp.json() or {}).get("result") or {}
    if isinstance(result, dict):
        if isinstance(result.get("image"), str) and result["image"]:
            return base64.b64decode(result["image"])
        data = result.get("data")
        if isinstance(data, list) and data and data[0]:
            return base64.b64decode(data[0])
    raise RuntimeError(f"Workers AI {model} returned no image")


def _cf_url(cfg: Config, model: str) -> str:
    return f"https://api.cloudflare.com/client/v4/accounts/{cfg.cf_account_id}/ai/run/{model}"


def _cf_fresh(cfg: Config, prompt: str) -> bytes:
    r = requests.post(_cf_url(cfg, _SCHNELL), timeout=180,
                      headers={"Authorization": f"Bearer {cfg.cf_token}",
                               "Content-Type": "application/json"}, json={"prompt": prompt})
    if r.status_code != 200:
        raise RuntimeError(f"Workers AI {_SCHNELL} -> {r.status_code}: {r.text[:300]}")
    return _cf_decode(r, _SCHNELL)


def _cf_edit(cfg: Config, reference: bytes, prompt: str) -> bytes:
    r = requests.post(_cf_url(cfg, _KLEIN), timeout=240,
                      headers={"Authorization": f"Bearer {cfg.cf_token}"},
                      data={"prompt": prompt},
                      files={"input_image": ("canonical.jpg", reference, "image/jpeg")})
    if r.status_code != 200:
        raise RuntimeError(f"Workers AI {_KLEIN} -> {r.status_code}: {r.text[:300]}")
    return _cf_decode(r, _KLEIN)


def make_images(plan: Plan, cfg: Config, out_dir: Path) -> list[Path]:
    """First character shot becomes the reference; later character shots edit it (fresh on failure)."""
    if not cfg.cf_token or not cfg.cf_account_id:
        raise RuntimeError("CFAI_TOKEN / CF_ACCOUNT_ID not set")
    out_dir.mkdir(parents=True, exist_ok=True)
    canon: bytes | None = None
    paths: list[Path] = []
    for i, shot in enumerate(plan.shots):
        prompt = shot.image_prompt
        if shot.character and plan.character:
            prompt += f". Character: {plan.character}"
        full = f"{prompt}. {STYLE_SUFFIX}"
        data, last = None, None
        # shortcut: retry once with the bare scene prompt — FLUX's NSFW filter
        # false-positives on some suffix/character wording.
        for attempt_prompt in dict.fromkeys([full, shot.image_prompt]):
            try:
                if shot.character and canon:
                    try:
                        data = _cf_edit(cfg, canon, attempt_prompt)
                    except Exception as e:  # noqa: BLE001 — edit is best-effort
                        log.warning("image edit failed (%s); rendering fresh", e)
                        data = _cf_fresh(cfg, attempt_prompt)
                else:
                    data = _cf_fresh(cfg, attempt_prompt)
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
def run(*, render_only: bool = False, cfg: Config | None = None,
        plan_fn=plan_story, image_fn=make_images, tts_fn=None,
        out: Path = Path("output_short.mp4"), frames_dir: Path = Path("build/frames"),
        state_path: Path = Path("state.json")) -> Path:
    cfg = cfg or load_config()
    state = load_state(state_path)
    if not render_only and already_today(state):
        log.info("already published today — stopping (duplicate triggers cost nothing)")
        return out
    plan = plan_fn(cfg)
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
