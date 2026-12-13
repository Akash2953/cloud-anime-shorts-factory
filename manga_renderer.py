"""Manga-panels compositor for 9:16 vertical shorts (STYLE.md rebuild).

The panel is the cut: every panel is a DISTINCT clean-ink generated image
(composited unchanged by `manga_prep` — no halftone, no red-key filter), laid out
as a vertical manga page (hero + stacked support/insert panels, 4px borders, paper
gutters), revealed in reading order on the beat. Lettering is drawn, not typed:
a chapter header on beat 1, margin-anchored caption bars, oval speech balloons
with speaker pills, and small corner Katakana SFX on impact beats only.
`TO BE CONTINUED` + page numbers appear only on the final story beat.

Frame count rule (A/V sync contract): every beat emits exactly
ceil(beat_duration * fps) frames. Never round down, never use planned seconds.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_prep import clean_panel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Single-source style constants (STYLE.md §2/§3). Change the accent/paper HERE.
# ---------------------------------------------------------------------------

PAPER_COLOR = (244, 240, 230)   # #F4F0E6 — warm cream manga paper (canvas + gutters)
INK_COLOR = (20, 20, 24)        # #141418
ACCENT_COLOR = "#F03C1E"        # fallback default; per-story spot is picked at random
                                # (scenes.pick_spot_color) and threaded in by the caller.
SHADOW_OFFSET = 8               # px; kept for compat, no longer drawn on panels
BORDER_WIDTH = 4                # px; clean panel border
PANEL_GUTTER = 18               # px; paper gutter between panels
SFX_PAD = 40                    # px; lettering stays this far from every frame edge
# Bottom caption zone starts here; SFX/hard-cut art must stay above it.
CAPTION_ZONE_Y = 1500
GRAIN_AMPLITUDE = 6.4           # ~2.5% of 255 (brief: 2-3% procedural paper grain)
CAPTION_BORDER_WIDTH = 3        # px (brief 2.5px; PIL widths are ints)
CAPTION_SHADOW_OFFSET = 3       # px solid accent offset shadow behind narration boxes
NARRATION_FILL = (255, 255, 255)  # white narration boxes (brief §1)
DIVIDER_WIDTH = 4               # px spot-colour divider bars
END_CARD_BAR_WIDTH = 8          # px spot-colour left border on end card
SFX_OVERSHOOT = (1.15, 1.25)    # 120ms scale-bounce (brief §3)
SFX_SETTLE_S = 0.12
PARTICLE_DEFAULT_DENSITY = 36

WIDTH, HEIGHT = 1080, 1920
FPS_DEFAULT = 24

# Shorts safe zone for text / UI (legacy bounds kept for caption clamping)
SAFE_X = 1000
SAFE_Y = 1500

# Preview keyframe names, in canonical order.
PREVIEW_KEYS = ("hook", "multi_panel", "quiet_beat", "climax_burst", "finale")

# Map layout names to PREVIEW_KEYS slots (9 dynamic layouts + legacy aliases).
_LAYOUT_TO_PREVIEW_SLOT = {
    "intro_montage": 0, "title_hero_split": 0, "hero_stack": 0, "cold_open": 0,
    "sequential_triptych": 1, "asymmetric_split": 1, "pip_inset": 1,
    "triptych": 1, "split_slant": 1,
    "silent_beat": 2, "quiet_ma": 2,
    "impact_beam_cut": 3, "speedline_eye_strip": 3,
    "climax_burst": 3, "eye_push": 3, "eye_insert": 3,
    "book_spread_finale": 4, "finale_spread": 4, "finale": 4,
}


# ---------------------------------------------------------------------------
# ease_out_back / paper_canvas / cover_crop
# ---------------------------------------------------------------------------

def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    """Standard back-ease-out: starts fast, overshoots, then settles."""
    c1 = overshoot
    c3 = c1 + 1.0
    s = t - 1.0
    return 1.0 + c3 * (s ** 3) + c1 * (s ** 2)


_PAPER_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def paper_canvas(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Return a uint8 (h, w, 3) array: paper #F4F0E6 + seeded ~2.5% grain.

    Cached per (w, h, seed); a copy is returned so callers may mutate safely.
    """
    key = (w, h, seed)
    cached = _PAPER_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    rng = np.random.default_rng(seed)
    base = np.array(PAPER_COLOR, dtype=np.float32)
    canvas = np.full((h, w, 3), base, dtype=np.float32)
    noise = rng.uniform(-GRAIN_AMPLITUDE, GRAIN_AMPLITUDE, (h, w, 3)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    if len(_PAPER_CACHE) < 8:
        _PAPER_CACHE[key] = canvas
    return canvas.copy()


def cover_crop(
    img: Image.Image,
    w: int,
    h: int,
    focus: tuple[float, float] = (0.5, 0.5),
) -> Image.Image:
    """Scale-to-cover then crop around *focus* (0-1 normalized x, y). Never distorts."""
    src_w, src_h = img.size
    scale = max(w / src_w, h / src_h)
    new_w = math.ceil(src_w * scale)
    new_h = math.ceil(src_h * scale)
    scaled = img.resize((new_w, new_h), Image.LANCZOS)
    max_x = new_w - w
    max_y = new_h - h
    left = int(round(focus[0] * max_x))
    top = int(round(focus[1] * max_y))
    left = max(0, min(left, max_x))
    top = max(0, min(top, max_y))
    return scaled.crop((left, top, left + w, top + h))


# ---------------------------------------------------------------------------
# Panel paste: true crop inside a mitred 7px border (no shadow, no squash).
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = (hex_color or "#F03C1E").lstrip("#")
    if len(h) == 3:
        h = h[0] * 2 + h[1] * 2 + h[2] * 2
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return (240, 60, 30)


def _paste_binding(canvas: Image.Image, img: Image.Image,
                   x0: int, y0: int, x1: int, y1: int,
                   border: int = BORDER_WIDTH) -> None:
    """Paste *img* cover-cropped into the rect, then stroke a mitred ink border."""
    w, h = max(x1 - x0 - 2 * border, 1), max(y1 - y0 - 2 * border, 1)
    inner = cover_crop(img, w, h) if img.size != (w, h) else img
    canvas.paste(inner, (x0 + border, y0 + border))
    draw = ImageDraw.Draw(canvas)
    for b in range(border):
        draw.rectangle([x0 + b, y0 + b, x1 - 1 - b, y1 - 1 - b], outline=INK_COLOR)


def _slot_images(imgs: list, n: int) -> list:
    """One image per panel slot, never a repeat: a short list collapses to one full frame."""
    if not imgs:
        return []
    if len(imgs) < n:
        logger.warning("%d image(s) for %d panel slots: collapsing to a single frame "
                       "instead of repeating one image", len(imgs), n)
        return [imgs[0]]
    return list(imgs[:n])


def _paste_dashed_empty(canvas: Image.Image, x0: int, y0: int, x1: int, y1: int) -> None:
    """Dashed-border empty panel (STYLE §8): still to be filled, by design."""
    draw = ImageDraw.Draw(canvas)
    dash, gap = 28, 16
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=INK_COLOR, width=4)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=INK_COLOR, width=4)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=INK_COLOR, width=4)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=INK_COLOR, width=4)


def paste_polygon_panel(
    canvas: Image.Image,
    img: Image.Image,
    quad: list[tuple[int, int]],
    border: int = BORDER_WIDTH,
) -> None:
    """Paste *img* into rect *quad* (bbox) with a mitred ink border. No shadow, no warp:
    the image is cover-cropped, never squashed (`paste_polygon_panel` name kept for
    call-site compatibility)."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    _paste_binding(canvas, img, min(xs), min(ys), max(xs), max(ys), border=border)


# ---------------------------------------------------------------------------
# Fonts (bundled first, then system probes; kana never falls back to Arial)
# ---------------------------------------------------------------------------

_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"


def _truetype_or_none(path, size):
    try:
        return ImageFont.truetype(str(path), size)
    except (IOError, OSError):
        return None


def _probe_font(size: int, *, serif: bool = False):
    """Heavy serif for captions (DejaVu Serif / Liberation Serif / Times), else bold sans."""
    names = (
        ["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", "timesbd.ttf", "Georgia.ttf"]
        if serif else
        ["ariblk.ttf", "Arial Black.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
    )
    for name in names:
        for base in (_FONT_DIR, Path(".")):
            f = _truetype_or_none(base / name, size)
            if f is not None:
                return f
        f = _truetype_or_none(name, size)
        if f is not None:
            return f
    return ImageFont.load_default()


def _probe_sfx_font(size: int):
    """Heavy CJK-capable font for katakana SFX (STYLE §4 Dela Gothic One first)."""
    candidates = [
        _FONT_DIR / "DelaGothicOne-Regular.ttf",
        _FONT_DIR / "dela-gothic-one.ttf",
        "DelaGothicOne-Regular.ttf",
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
        "YuGothB.ttc",
        "msgothic.ttc",
        "NotoSansCJKjp-Bold.ttc",
        "NotoSansJP-Bold.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKjp-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Bold.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]
    for name in candidates:
        f = _truetype_or_none(name, size)
        if f is not None:
            return f
    return _probe_font(size)


def _text_width(text: str, font) -> int:
    try:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0]
    except AttributeError:
        try:
            return int(font.getlength(text))
        except AttributeError:
            return len(text) * 8


def _line_height(font) -> int:
    try:
        bbox = font.getbbox("Ag")
        return bbox[3] - bbox[1]
    except AttributeError:
        return 16


def _wrap(text: str, font, max_w: int) -> list[str]:
    words = (text or "").split()
    if not words:
        return [""]
    lines, cur = [], []
    for word in words:
        test = " ".join(cur + [word])
        if _text_width(test, font) <= max_w or not cur:
            cur.append(word)
        else:
            lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    return lines


# ---------------------------------------------------------------------------
# Lettering: captions, balloons+pills, SFX slam (STYLE §4)
# ---------------------------------------------------------------------------

def draw_caption(draw, text: str, zone: str = "bottom",
                 canvas_w: int = WIDTH, canvas_h: int = HEIGHT, *,
                 accent: str = ACCENT_COLOR, max_w: int | None = None):
    """Editorial narration box: white fill, 3px ink border, 3px solid ACCENT offset
    shadow, heavy serif. Anchored top (<=12%) or bottom (>=85%) — never mid-frame,
    never over faces. Returns (x, y, w, h)."""
    if not (text or "").strip():
        return (0, 0, 0, 0)
    font = _probe_font(40, serif=True)
    pad, border = 18, CAPTION_BORDER_WIDTH
    x = 32
    is_top = (zone or "bottom").lower().startswith("top")
    # Reserve bottom-right margin for the page number so wide captions never collide with it.
    right_reserve = 32 if (is_top or max_w is not None or canvas_w < 400) else 104
    if max_w is None:
        max_w = max(120, canvas_w - x - right_reserve - 2 * (pad + border))
    size = 40
    while size > 24:
        words = text.split()
        longest = max(words, key=lambda wd: _text_width(wd, font)) if words else ""
        if _text_width(longest, font) <= max_w:
            break
        size -= 2
        font = _probe_font(size, serif=True)
    lines = _wrap(text, font, max_w)
    lh = _line_height(font) + 8
    text_w = min(max_w, max((_text_width(ln, font) for ln in lines), default=0))
    box_w = text_w + 2 * pad + 2 * border
    box_h = len(lines) * lh + 2 * pad - 8 + 2 * border
    box_w = min(box_w, canvas_w - x - right_reserve)
    if is_top:
        y = 48
    else:
        y = canvas_h - 48 - box_h
        if y < int(canvas_h * 0.80):   # degenerate tiny canvas: keep in bottom band
            y = max(48, canvas_h - 48 - box_h)
    # 3px solid accent offset shadow, white fill, 3px ink border (brief §1)
    sh = CAPTION_SHADOW_OFFSET
    draw.rectangle([x + sh, y + sh, x + box_w + sh, y + box_h + sh],
                   fill=_hex_to_rgb(accent))
    draw.rectangle([x, y, x + box_w, y + box_h], fill=NARRATION_FILL)
    draw.rectangle([x, y, x + box_w, y + box_h], outline=INK_COLOR, width=border)
    ty = y + border + pad
    for ln in lines:
        draw.text((x + border + pad, ty), ln, font=font, fill=INK_COLOR)
        ty += lh
    return (x, y, box_w, box_h)


def draw_balloon(draw, text: str, anchor: str = "top_right",
                 canvas_w: int = WIDTH, canvas_h: int = HEIGHT):
    """Oval speech balloon with a tail toward *anchor* quadrant. Heavy serif, vertical
    reading implied (horizontal for row scripts, STYLE §4). Returns (x, y, w, h)."""
    if not (text or "").strip():
        return (0, 0, 0, 0)
    font = _probe_font(44, serif=True)
    max_w = int(canvas_w * 0.62)
    lines = _wrap(text, font, max_w)
    lh = _line_height(font) + 8
    text_w = max((_text_width(ln, font) for ln in lines), default=0)
    pad = 30
    bw = text_w + 2 * pad
    bh = len(lines) * lh + 2 * pad - 8
    anchors = {
        "top_right": (canvas_w - bw - 40, 90),
        "top_left": (40, 90),
        "bottom_right": (canvas_w - bw - 40, canvas_h - bh - 90),
        "bottom_left": (40, canvas_h - bh - 90),
    }
    x, y = anchors.get((anchor or "top_right").lower(), anchors["top_right"])
    x = max(0, min(x, canvas_w - bw))
    y = max(0, min(y, canvas_h - bh))
    # Tail toward the anchor corner's speaker quadrant (mouth side).
    cx = x + bw // 2
    cy = y + bh // 2
    tx = canvas_w - 60 if "right" in (anchor or "") else 60
    ty = 60 if "top" in (anchor or "") else canvas_h - 60
    draw.polygon([(cx - 26, cy), (cx + 26, cy), (tx, ty)], fill=PAPER_COLOR, outline=INK_COLOR)
    draw.ellipse([x, y, x + bw, y + bh], fill=PAPER_COLOR, outline=INK_COLOR, width=5)
    ty2 = y + pad
    for ln in lines:
        lw = _text_width(ln, font)
        draw.text((x + (bw - lw) // 2, ty2), ln, font=font, fill=INK_COLOR)
        ty2 += lh
    return (x, y, bw, bh)


def draw_speaker_pill(draw, name: str, balloon_rect, accent_subject: bool = False,
                      accent: str = ACCENT_COLOR):
    """Colored speaker-name pill above the balloon (accent underline only when the
    speaker is the accent subject). Returns (x, y, w, h) or None."""
    name = (name or "").strip()
    if not name:
        return None
    font = _probe_font(30)
    tw = _text_width(name.upper(), font)
    pad, ph = 18, 46
    pw = tw + 2 * pad
    bx, by, bw, _bh = balloon_rect
    x = max(8, min(bx + 12, WIDTH - pw - 8))
    y = max(8, by - ph - 14)
    draw.rounded_rectangle([x, y, x + pw, y + ph], radius=18,
                           fill=PAPER_COLOR, outline=INK_COLOR, width=4)
    if accent_subject:
        draw.line([(x + 10, y + ph - 8), (x + pw - 10, y + ph - 8)],
                  fill=_hex_to_rgb(accent), width=6)
    draw.text((x + pad, y + 7), name.upper(), font=font, fill=INK_COLOR)
    return (x, y, pw, ph)


_SMALL_KANA = set("ァィゥェォッャュョヵヶヮ")


def _clamp_sfx_pos(x, y, w, h, tw, th):
    """Clamp an SFX origin so the whole text box stays >= SFX_PAD inside frame."""
    x = max(SFX_PAD, min(int(x), max(SFX_PAD, w - tw - SFX_PAD)))
    y = max(SFX_PAD, min(int(y), max(SFX_PAD, h - th - SFX_PAD)))
    return x, y


def draw_sfx_slam(canvas: Image.Image, text: str, t_local: float = 0.0, *,
                  pos: tuple[float, float] | None = None,
                  base_size: int | None = None,
                  accent: str = ACCENT_COLOR,
                  t_sec: float | None = None,
                  vertical: bool = False,
                  seed: str = "",
                  max_w: int | None = None):
    """Katakana SFX pop (brief §3): bold glyphs, 3px WHITE outline, spot-accent fill,
    120ms scale-bounce 1.25x -> 1.0x on the exact cue — no cloud blobs, no face stamp.

    ``t_sec`` (seconds since the cue) drives the bounce when given; otherwise the
    legacy normalized ``t_local`` math in this beat's frame applies (0.22s settle,
    1.35-1.5x — kept for pre-existing direct callers/tests). ``vertical=True`` stacks
    glyphs top-to-bottom (silent beat シーン in the margin). Default placement is the
    bottom-right corner ABOVE the caption zone, clamped >= SFX_PAD inside every
    edge; callers gate this to impact beats only.
    """
    import random as _random
    text = (text or "").strip()
    if not text:
        return canvas
    w, h = canvas.size
    rng = _random.Random(f"{text}|{seed}")
    if base_size is None:
        base_size = max(40, int(min(w, h) * 0.16))
    accent_rgb = _hex_to_rgb(accent)
    use_sec = t_sec is not None
    overshoot_start = rng.uniform(*SFX_OVERSHOOT) if use_sec else rng.uniform(1.35, 1.5)

    letters: list[Image.Image] = []
    for i, ch in enumerate(text):
        if use_sec:
            lt = i * 0.03
            prog = min(max((float(t_sec) - lt) / SFX_SETTLE_S, 0.0), 1.0)
        else:
            lt = i * 0.05
            prog = min(max((t_local - lt) / 0.22, 0.0), 1.0)
        scale = overshoot_start + (1.0 - overshoot_start) * ease_out_back(prog)
        scale = max(0.6, scale)
        fscale = 0.62 if ch in _SMALL_KANA else 1.0
        font_size = max(16, int(base_size * scale * fscale))
        font = _probe_sfx_font(font_size)
        try:
            bbox = font.getbbox(ch, stroke_width=3)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ox_g, oy_g = -bbox[0], -bbox[1]
        except (AttributeError, TypeError):
            tw, th = font_size, font_size
            ox_g, oy_g = 0, 0
        pad = 6
        layer = Image.new("RGBA", (max(tw, 1) + pad * 2, max(th, 1) + pad * 2), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.text((pad + ox_g, pad + oy_g), ch, font=font, fill=accent_rgb,
                stroke_width=3, stroke_fill=(255, 255, 255))
        if vertical:
            # Vertical Japanese SFX keeps katakana upright; only prolonged marks rotate 90 deg.
            angle = (90.0 if ch in ("ー", "…", "―", "〜") else 0.0) + rng.uniform(-4.0, 4.0)
        else:
            angle = rng.uniform(-6.0, 6.0)
        letters.append(layer.rotate(angle, expand=True, resample=Image.BICUBIC))

    if vertical:
        total_h = sum(l.height for l in letters)
        total_w = max(l.width for l in letters) if letters else 0
        strip = Image.new("RGBA", (max(total_w, 1), max(total_h, 1)), (0, 0, 0, 0))
        oy = 0
        for l in letters:
            strip.alpha_composite(l, dest=((total_w - l.width) // 2, oy))
            oy += l.height - 2
        max_h = max(1, h - 2 * SFX_PAD)
        if strip.height > max_h:
            new_w = max(1, int(round(strip.width * max_h / strip.height)))
            strip = strip.resize((new_w, max_h), Image.LANCZOS)
    else:
        total_w = sum(l.width for l in letters)
        total_h = max(l.height for l in letters) if letters else 0
        strip = Image.new("RGBA", (max(total_w, 1), max(total_h, 1)), (0, 0, 0, 0))
        ox = 0
        for l in letters:
            strip.alpha_composite(l, dest=(ox, (total_h - l.height) // 2))
            ox += l.width - 2
        fit_w = max(1, min(w - 2 * SFX_PAD, max_w) if max_w is not None else (w - 2 * SFX_PAD))
        if strip.width > fit_w:
            new_h = max(1, int(round(strip.height * fit_w / strip.width)))
            strip = strip.resize((fit_w, new_h), Image.LANCZOS)

    if pos is None:
        # Bottom-right, above the caption zone (default caption top ~1680).
        px = w - strip.width - SFX_PAD
        py = min(CAPTION_ZONE_Y - strip.height - 24, h - strip.height - SFX_PAD)
    else:
        px, py = int(pos[0]), int(pos[1])
    now = float(t_sec) if use_sec else float(t_local)
    boil_q = int(max(now, 0.0) * 12)
    jr = _random.Random(boil_q)
    px += int(jr.uniform(-1.5, 1.5))
    py += int(jr.uniform(-1.5, 1.5))
    px, py = _clamp_sfx_pos(px, py, w, h, strip.width, strip.height)
    out = canvas.convert("RGBA")
    out.alpha_composite(strip, dest=(px, py))
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# focus lines (kept: seeded radial 集中線, 12fps boil) + camera moves + flash
# ---------------------------------------------------------------------------

def focus_lines(
    overlay: Image.Image,
    center: tuple[int, int] = (WIDTH // 2, HEIGHT // 2),
    seed: int = 0,
    *,
    rotation: float = 0.0,
) -> Image.Image:
    """Draw radial speed lines on *overlay* and return it. Seeded/deterministic.

    ``rotation`` (radians) slowly spins the whole fan — used by the eye-strip
    layout so the lines pulse/rotate instead of only boiling."""
    rng = np.random.default_rng(seed)
    out = overlay.copy().convert("RGBA")
    draw = ImageDraw.Draw(out)
    cx, cy = center
    ow, oh = out.size
    n_lines = int(rng.integers(48, 81))
    gap_r = int(rng.integers(30, 80))
    angles = rng.uniform(0, 2 * math.pi, n_lines) + float(rotation)
    widths = rng.integers(1, 4, n_lines)
    alphas = rng.integers(140, 220, n_lines)
    for i in range(n_lines):
        a = angles[i]
        cos_a, sin_a = math.cos(a), math.sin(a)
        x0, y0 = int(cx + gap_r * cos_a), int(cy + gap_r * sin_a)
        reach = max(ow, oh) * 1.5
        x1, y1 = int(cx + reach * cos_a), int(cy + reach * sin_a)
        draw.line([(x0, y0), (x1, y1)], fill=(*INK_COLOR, int(alphas[i])),
                  width=int(widths[i]))
    return out


def _cam_transform(img: Image.Image, t01: float, camera: str,
                   focus: tuple[float, float] = (0.5, 0.5), *, seed: int = 0) -> Image.Image:
    """Apply one camera move to an already-cleaned panel image (closed-form in t01).

    slow_push: 1.00 -> 1.12 zoom. hero_push: gentle 1.00 -> 1.06 (title hero).
    push_point: stronger push toward *focus*. pull_back: 1.12 -> 1.00.
    gutter_pan: lateral drift. slow_pan: fixed 1.12 zoom + horizontal crop drift.
    ken_burns: zoom 1.03 -> 1.10 with a seeded diagonal drift (asymmetric split).
    static: image still — boiling lines/lettering carry the life.
    """
    cam = (camera or "static").lower()
    if cam == "static" or t01 <= 0.0:
        return img
    src_w, src_h = img.size
    if cam == "gutter_pan":
        shift = int(src_w * 0.06 * t01)
        out = Image.new("RGB", (src_w, src_h), PAPER_COLOR)
        out.paste(img, (-shift, 0))
        return out
    if cam == "hero_push":
        zoom = 1.0 + 0.06 * t01
        fx, fy = 0.5, 0.5
    elif cam == "slow_pan":
        zoom = 1.12
        fx = 0.15 + 0.70 * t01   # crop window travels left -> right
        fy = 0.5
    elif cam == "ken_burns":
        zoom = 1.03 + 0.07 * t01
        rng = np.random.default_rng(int(seed) * 7919 + 17)
        fx = float(rng.uniform(0.2, 0.8))
        fy = float(rng.uniform(0.2, 0.8))
    elif cam == "slow_push":
        zoom = 1.0 + 0.12 * t01
        fx, fy = focus
    elif cam == "push_point":
        zoom = 1.0 + 0.45 * t01
        fx, fy = focus
    elif cam == "pull_back":
        zoom = 1.12 - 0.12 * t01
        fx, fy = focus
    else:
        return img
    cw, ch = max(int(src_w / zoom), 1), max(int(src_h / zoom), 1)
    left = int(fx * (src_w - cw))
    top = int(fy * (src_h - ch))
    left = max(0, min(left, src_w - cw))
    top = max(0, min(top, src_h - ch))
    return img.crop((left, top, left + cw, top + ch)).resize((src_w, src_h), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Vector FX + particles (closed-form in (seed, t_sec); pool-safe)
# ---------------------------------------------------------------------------

def _sprite_atlas(kind: str, color: tuple[int, int, int], size: int = 22) -> list[Image.Image]:
    """Pre-rendered particle sprites: 8 quantized rotation variants, cached per
    (kind, colour) so per-frame cost is a paste, never a rotate. Petals are
    ellipses, embers are glowing dots, snow/ash are soft discs, debris angular."""
    import functools

    @functools.lru_cache(maxsize=32)
    def _build(k: str, c: tuple, s: int):
        variants = []
        for vi in range(8):
            img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            if k == "petals":
                d.ellipse([s * 0.25, s * 0.1, s * 0.75, s * 0.9], fill=(*c, 235))
            elif k == "embers":
                d.ellipse([s * 0.35, s * 0.35, s * 0.65, s * 0.65], fill=(*c, 255))
                d.ellipse([s * 0.45, s * 0.45, s * 0.55, s * 0.55], fill=(255, 255, 255, 255))
            elif k == "debris":
                cx, cy = s / 2, s / 2
                pts = [(cx + s * 0.4 * math.cos(a), cy + s * 0.4 * math.sin(a))
                       for a in (0.3, 2.1, 3.9, 5.8)]
                d.polygon(pts, fill=(*c, 240))
            else:  # snow / ash / dust
                d.ellipse([s * 0.3, s * 0.3, s * 0.7, s * 0.7], fill=(*c, 220))
            variants.append(img.rotate(vi * 45, expand=False, resample=Image.BICUBIC))
        return variants

    return _build(kind, tuple(color), int(size))


_PARTICLE_KINDS = ("petals", "embers", "snow", "ash", "debris")


def draw_particles(canvas: Image.Image, t_sec: float, *, seed: str = "",
                   kind: str = "petals", accent: str = ACCENT_COLOR,
                   density: int = PARTICLE_DEFAULT_DENSITY,
                   clip_rect: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Drifting foreground particles (petals/embers/snow/ash/debris) in spot color
    + white ink. Every particle's position is a closed-form function of
    ``(seed, t_sec)`` — sinusoidal drift + rotation variant — so chunked and
    pooled renders are byte-identical. ``clip_rect`` confines the field (hero)."""
    kind = (kind or "petals").lower()
    if kind not in _PARTICLE_KINDS or density <= 0:
        return canvas
    w, h = canvas.size
    x_lo, y_lo, x_hi, y_hi = clip_rect or (0, 0, w, h)
    fw, fh = max(x_hi - x_lo, 1), max(y_hi - y_lo, 1)
    rng = np.random.default_rng(abs(hash((seed, kind))) % (2 ** 32))
    accent_rgb = _hex_to_rgb(accent)
    white = (255, 255, 255)
    out = canvas.convert("RGBA")
    n = int(density)
    t = float(t_sec)
    for i in range(n):
        u = float(rng.random())
        speed = float(rng.uniform(18.0, 55.0))          # px/s fall/rise speed
        phase = float(rng.uniform(0.0, 2 * math.pi))
        amp = float(rng.uniform(10.0, 34.0))            # sinusoidal sway amplitude
        period = float(rng.uniform(5.0, 11.0))          # sway period (s)
        var = int(rng.integers(0, 8))
        color = accent_rgb if (i % 10) < 7 else white   # 70% spot, 30% white ink
        sprite = _sprite_atlas(kind, color)[var]
        if kind == "debris":
            # Ballistic from a burst point near the clip centre.
            ox, oy = x_lo + fw * 0.5, y_lo + fh * 0.42
            vx = float(rng.uniform(-260.0, 260.0))
            vy = float(rng.uniform(-420.0, -60.0))
            px = ox + vx * t
            py = oy + vy * t + 0.5 * 620.0 * t * t
        elif kind == "embers":
            px = x_lo + u * fw + amp * math.sin(2 * math.pi * t / period + phase)
            travelled = (speed * t + u * fh) % fh
            py = y_lo + fh - travelled
        else:  # petals / snow / ash fall gently
            px = x_lo + u * fw + amp * math.sin(2 * math.pi * t / period + phase)
            travelled = (speed * t + u * fh) % fh
            py = y_lo + travelled
        if not (x_lo <= px < x_hi and y_lo <= py < y_hi):
            continue
        out.alpha_composite(sprite, dest=(int(px - sprite.width / 2),
                                          int(py - sprite.height / 2)))
    return out.convert("RGB")


def draw_magic_circle(canvas: Image.Image, t_sec: float, *,
                      centre: tuple[int, int] | None = None,
                      accent: str = ACCENT_COLOR, radius: int = 270) -> Image.Image:
    """Rotating targeting reticle in the spot color: concentric dashed rings whose
    dash phase rotates with t, plus a rotating hexagon. Overlay in screen space."""
    w, h = canvas.size
    cx, cy = centre or (w // 2, h // 2)
    acc = _hex_to_rgb(accent)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    t = float(t_sec)
    ramp = min(max(t / 0.2, 0.0), 1.0)
    alpha = int(235 * ramp)
    for r_i, (r, width, spin) in enumerate(((radius, 7, 1.0), (int(radius * 0.72), 5, -1.6),
                                           (int(radius * 0.45), 4, 0.7))):
        phase = (t * spin * 1.4 + r_i * 0.9) % (2 * math.pi)
        segs = 36
        for s in range(segs):
            if s % 2 == 1:
                continue
            a0 = phase + 2 * math.pi * s / segs
            a1 = phase + 2 * math.pi * (s + 1) / segs
            d.arc([cx - r, cy - r, cx + r, cy + r], start=math.degrees(a0),
                  end=math.degrees(a1), fill=(*acc, alpha), width=width)
    # Rotating hexagon + ticks
    rot = t * 0.9
    pts = [(cx + radius * 0.85 * math.cos(rot + k * math.pi / 3),
            cy + radius * 0.85 * math.sin(rot + k * math.pi / 3)) for k in range(6)]
    d.line(pts + [pts[0]], fill=(*acc, alpha), width=6)
    for k in range(12):
        a = rot * 0.5 + k * math.pi / 6
        x0, y0 = cx + radius * 1.08 * math.cos(a), cy + radius * 1.08 * math.sin(a)
        x1, y1 = cx + radius * 1.18 * math.cos(a), cy + radius * 1.18 * math.sin(a)
        d.line([(x0, y0), (x1, y1)], fill=(*acc, alpha), width=5)
    out = canvas.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def draw_energy_beam(canvas: Image.Image, t_sec: float, *,
                     accent: str = ACCENT_COLOR, seed: str = "") -> Image.Image:
    """Spot-color slash/beam arc sweeping across the frame over 0.35s, then gone.
    Direction is seeded per beat so consecutive climaxes don't repeat."""
    import hashlib as _hl
    w, h = canvas.size
    p = float(t_sec) / 0.35
    if p <= 0.0 or p > 1.0:
        return canvas
    acc = _hex_to_rgb(accent)
    rng = np.random.default_rng(int(_hl.md5(seed.encode()).hexdigest()[:8], 16))
    angle = float(rng.uniform(-35.0, 35.0)) * math.pi / 180.0
    cx, cy = w * 0.5, h * 0.46
    length = max(w, h) * 1.1
    half = length * (0.25 + 0.75 * p) / 2.0
    dx, dy = math.cos(angle) * half, math.sin(angle) * half
    thick = int(30 * (1.0 - p) + 4)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    glow_a = int(130 * (1.0 - p))
    d.ellipse([cx - 260, cy - 150, cx + 260, cy + 150], fill=(*acc, glow_a))
    d.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(*acc, 255), width=thick)
    d.line([(cx, cy - dy * 0.4), (cx + dx * 0.7, cy + dy * 0.7)],
           fill=(255, 255, 255, int(220 * (1 - p))), width=max(2, thick // 3))
    out = canvas.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def apply_shake(canvas: Image.Image, t_sec: float, *, seed: str = "") -> Image.Image:
    """Decaying impact shake: 6px * exp(-t/0.07) sinusoidal jitter (STYLE §5)."""
    import hashlib as _hl
    if t_sec > 0.4:
        return canvas
    phase = int(_hl.md5(seed.encode()).hexdigest()[:6], 16) % 628 / 100.0
    amp = 6.0 * math.exp(-float(t_sec) / 0.07)
    dx = int(round(amp * math.sin(47.0 * t_sec + phase)))
    dy = int(round(amp * math.cos(39.0 * t_sec + phase)))
    if dx == 0 and dy == 0:
        return canvas
    w, h = canvas.size
    out = Image.fromarray(paper_canvas(w, h, seed=0))
    out.paste(canvas, (dx, dy))
    return out


def apply_freeze(canvas: Image.Image, t_sec: float, *,
                 freeze_start: float = 0.35, max_alpha: float = 0.35,
                 hold_s: float = 0.5, release_s: float = 0.6) -> Image.Image:
    """White-hot impact freeze (ピタッ): blends toward white from freeze_start, holds
    for ``hold_s``, then releases back to clean ink over ``release_s``. Callers clamp
    their boil time at freeze_start so the frame locks during the hold."""
    if t_sec < freeze_start:
        return canvas
    a = min(max_alpha, 0.35 * min((float(t_sec) - freeze_start) / 0.12 + 0.4, 1.0))
    release_t = freeze_start + hold_s
    if t_sec > release_t:
        a *= max(0.0, 1.0 - (float(t_sec) - release_t) / release_s)
        if a <= 0.0:
            return canvas
    arr = np.array(canvas.convert("RGB")).astype(np.float32)
    out = np.clip(arr * (1.0 - a) + 255.0 * a, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


_SPINE_CACHE: dict[int, np.ndarray] = {}


def draw_book_spine(canvas: Image.Image) -> Image.Image:
    """Subtle vertical book-spine shadow at x=50% (the one permitted gradient):
    a cached Gaussian alpha strip multiplied into the art columns."""
    w, h = canvas.size
    strip = _SPINE_CACHE.get(w)
    if strip is None:
        xs = np.arange(w, dtype=np.float32)
        strip = (0.18 * np.exp(-(((xs - w / 2.0) / 38.0) ** 2))).astype(np.float32)
        if len(_SPINE_CACHE) < 4:
            _SPINE_CACHE[w] = strip
    arr = np.array(canvas.convert("RGB")).astype(np.float32)
    arr *= (1.0 - strip)[None, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def draw_timestamp_pill(canvas: Image.Image, text: str, *,
                        anchor_rect: tuple[int, int, int, int] | None = None,
                        top_offset: int = 0) -> Image.Image:
    """Solid ink corner pill, white uppercase text (YEAR 0 / +50 YEARS) on time-jump
    beats. Anchored top-left inside ``anchor_rect`` (or the frame margin)."""
    label = (text or "").strip().upper()
    if not label:
        return canvas
    font = _probe_font(34)
    tw = _text_width(label, font)
    th = _line_height(font)
    pad_x, pad_y = 20, 10
    pw, ph = tw + 2 * pad_x, th + 2 * pad_y
    if anchor_rect is not None:
        x, y = anchor_rect[0] + 16, anchor_rect[1] + 16 + int(top_offset)
    else:
        x, y = SFX_PAD, SFX_PAD + int(top_offset)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x, y, x + pw, y + ph], radius=10, fill=INK_COLOR)
    draw.text((x + pad_x, y + pad_y - 3), label, font=font, fill=(255, 255, 255))
    return canvas


def invert_flash(img: Image.Image, accent: str = ACCENT_COLOR) -> Image.Image:
    """1-frame negative impact flash: paper<->ink inverted, accent preserved.

    The accent mask must compare against the STORY's picked spot colour (threaded
    in by the caller), not the module default — otherwise a non-vermilion story's
    accent inverts to its complement on the flash frame.
    """
    arr = np.array(img.convert("RGB")).astype(np.int16)
    acc = np.array(_hex_to_rgb(accent), dtype=np.int16)
    is_acc = (np.abs(arr - acc).sum(axis=2) < 90)
    lum = arr.mean(axis=2, keepdims=True)
    inv = np.clip(255 - lum, 0, 255)
    out = np.array(img.convert("RGB"))
    inv_rgb = np.repeat(inv, 3, axis=2).astype(np.uint8)
    out[~is_acc] = inv_rgb[~is_acc]
    return Image.fromarray(out, "RGB")


# ---------------------------------------------------------------------------
# Page composition
# ---------------------------------------------------------------------------

def _layout_rects(layout: str, n_panels: int, w: int, h: int):
    """Panel rects for the dynamic layouts, in READING/REVEAL order (not spatial).

    9:16 vertical transpositions of the brief's horizontal recipes. Legacy layouts
    (hero_stack/triptych/split_slant/climax_burst/eye_push...) keep today's rects so
    direct legacy callers and their tests keep working.
    """
    g = PANEL_GUTTER
    m = 14
    n = max(1, n_panels)
    if layout == "intro_montage":
        mx, my = w // 2, h // 2
        hg = g // 2
        grid = [  # [TR, TL, BL, BR] manga reading order
            (mx + hg, m, w - m, my - hg),
            (m, m, mx - hg, my - hg),
            (m, my + hg, mx - hg, h - m),
            (mx + hg, my + hg, w - m, h - m),
        ]
        return grid[:n]
    if layout == "title_hero_split":
        hero_h = int(h * 0.60)
        return [(m, m, w - m, hero_h)]
    if layout == "pip_inset":
        main_r = (m, m, w - m, h - m)
        if n < 2:
            return [main_r]
        iw, ih = 430, 560
        ix1 = w - m - 36
        iy1 = h - m - (h - CAPTION_ZONE_Y) - 24
        return [main_r, (ix1 - iw, iy1 - ih, ix1, iy1)]
    if layout == "sequential_triptych":
        ph = (h - 2 * m - g * (n - 1)) // n
        return [(m, m + i * (ph + g), w - m, m + (i + 1) * ph) for i in range(n)]
    if layout == "asymmetric_split":
        if n < 3:
            ph = (h - 2 * m - g * (n - 1)) // max(n, 1)
            return [(m, m + i * (ph + g), w - m, m + (i + 1) * ph) for i in range(n)]
        hero_h = int(h * 0.62)
        bot_y = m + hero_h + g
        bot_h = h - m - bot_y
        half_w = (w - 2 * m - g) // 2
        return [
            (m, m, w - m, m + hero_h),
            (m, bot_y, m + half_w, bot_y + bot_h),
            (m + half_w + g, bot_y, w - m, bot_y + bot_h),
        ]
    if layout == "speedline_eye_strip":
        sh = int(h * 0.28)
        y0 = (h - sh) // 2
        return [(0, y0, w, y0 + sh)]
    if layout == "impact_beam_cut":
        if n == 1:
            return [(m, m, w - m, h - m)]
        mx, my = w // 2, h // 2
        hg = g // 2
        if n == 2:
            return [(m, m, w - m, my - hg), (m, my + hg, w - m, h - m)]
        return [
            (m, m, mx - hg, my - hg),  # TL
            (mx + hg, m, w - m, my - hg),  # TR
            (m, my + hg, mx - hg, h - m),  # BL
            (mx + hg, my + hg, w - m, h - m),  # BR
        ][:n]
    if layout == "silent_beat":
        return [(m, m, w - m, h - m)]
    if layout == "book_spread_finale":
        return [(0, 0, w, h)]
    # Legacy rects (kept for direct legacy callers/tests).
    if layout in ("hero_stack", "cold_open", "triptych") and n >= 3:
        ph = (h - 2 * m - g * (n - 1)) // n
        return [(m, m + i * (ph + g), w - m, m + (i + 1) * ph) for i in range(n)]
    if layout == "split_slant" and n >= 2:
        slant = int(math.tan(math.radians(5)) * h) // 2
        mid = h // 2
        return [(m, m, w - m, mid - slant), (m, mid + slant, w - m, h - m)][:n]
    if layout == "climax_burst" and n >= 4:
        mx, my = w // 2, h // 2
        hg = g // 2
        return [(m, m, mx - hg, my - hg), (mx + hg, m, w - m, my - hg),
                (m, my + hg, mx - hg, h - m), (mx + hg, my + hg, w - m, h - m)][:n]
    if n == 2:
        ph = (h - 2 * m - g) // 2
        return [(m, m, w - m, m + ph), (m, m + ph + g, w - m, h - m)]
    return [(m, m, w - m, h - m)]


def _page_rects(layout: str, n_panels: int, w: int, h: int):
    """Compat wrapper: plain rects for existing callers/tests."""
    return [tuple(r) for r in _layout_rects(layout, n_panels, w, h)]


def _draw_chapter_header(canvas: Image.Image, chapter: int, title: str,
                         accent: str = ACCENT_COLOR) -> tuple[int, int, int, int]:
    """CH. 01 · TITLE header on the opening beat only: white box, 3px ink border,
    accent bar. Returns its rect so a timestamp pill can stack below it."""
    w, _h = canvas.size
    font = _probe_font(40)
    label = f"CH. {int(chapter):02d} · {(title or '').strip().upper()}"
    draw = ImageDraw.Draw(canvas)
    tw = _text_width(label, font)
    th = _line_height(font)
    pad, border = 18, CAPTION_BORDER_WIDTH
    box_w = min(tw + 2 * pad + 2 * border, w - 2 * SFX_PAD)
    box_h = th + 2 * pad + 2 * border
    x, y = SFX_PAD, SFX_PAD
    draw.rectangle([x, y, x + box_w, y + box_h], fill=NARRATION_FILL, outline=INK_COLOR, width=border)
    draw.rectangle([x + border, y + border * 2, x + border + 10, y + box_h - border * 2],
                   fill=_hex_to_rgb(accent))
    draw.text((x + border + 22, y + border + pad - 4), label, font=font, fill=INK_COLOR)
    return (x, y, box_w, box_h)


# Layouts that may carry a Katakana SFX pop (impact beats only), plus any panel that
# explicitly sets sfx_text on any layout.
SFX_LAYOUTS = frozenset({"intro_montage", "pip_inset", "speedline_eye_strip",
                         "impact_beam_cut", "silent_beat"})
_SFX_LAYOUTS = SFX_LAYOUTS | {"climax_burst", "eye_push"}  # legacy spellings
_QUIET_LAYOUTS = frozenset({"silent_beat", "quiet_ma"})

# Layouts whose panels arrive as one grouped Beat (one TTS clip, intra-beat reveals).
_GROUPED_LAYOUTS = frozenset({
    "intro_montage", "title_hero_split", "pip_inset", "sequential_triptych",
    "asymmetric_split", "speedline_eye_strip", "impact_beam_cut", "silent_beat",
    "book_spread_finale",
})

# Default camera per layout when neither Panel.camera nor Shot.motion_type says so.
_LAYOUT_MOTION = {
    "title_hero_split": "hero_push", "pip_inset": "slow_pan",
    "asymmetric_split": "ken_burns", "sequential_triptych": "static",
    "speedline_eye_strip": "push_point", "book_spread_finale": "pull_back",
    "impact_beam_cut": "static", "silent_beat": "static", "intro_montage": "static",
}


def _reveal_times(layout: str, panels: list, span_s: float, clip_s: float,
                  shot) -> list[float]:
    """Per-panel reveal time (seconds from beat start); negative = already up.

    - explicit ``Panel.reveal_at01`` wins;
    - intro_montage: cumulative ``hold_s`` (default 0.45s each);
    - pip_inset: second panel at ``sfx_cue01`` (default 0.50);
    - sequential_triptych: word-share boundaries inside the spoken clip window;
    - everything else: visible from the start.
    """
    n = max(len(panels), 1)
    if layout == "intro_montage":
        out, acc = [], 0.0
        for p in panels:
            hold = float(getattr(p, "hold_s", 0.0) or 0.45)
            out.append(acc)
            acc += hold
        return out
    if layout == "pip_inset":
        cue = float(getattr(shot, "sfx_cue01", -1.0) if shot else -1.0)
        at = (cue if cue >= 0 else 0.50) * span_s
        return [0.0] + [at] * (n - 1)
    if layout == "sequential_triptych" and n > 1:
        frags = [getattr(p, "narration", "") or "" for p in panels]
        words = [max(len(f.split()), 1) for f in frags]
        total = sum(words) or 1
        # Word-share reveals land inside the spoken clip; with no measured clip
        # (silent/direct calls) spread them over the first 40% of the span so the
        # whole page is up by mid-beat.
        clip_end = min(clip_s, span_s) if clip_s > 0 else span_s * 0.4
        start = 0.04 * span_s
        out, acc = [], 0.0
        for wd in words:
            out.append(start if acc == 0 else start + (acc / total) * max(clip_end - start, 0.0))
            acc += wd
        return out
    out = []
    for p in panels:
        at = getattr(p, "reveal_at01", -1.0)
        out.append(float(at) * span_s if at is not None and at >= 0 else 0.0)
    return out


def _draw_title_column(canvas: Image.Image, *, chapter_number: int, title: str,
                       series_tag: str, jp_title: str, narration: str,
                       accent: str, hero_rect) -> None:
    """Bottom column for title_hero_split: CH pill, display title, series tag,
    vertical JP title in the right margin, narration box below the title."""
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    acc = _hex_to_rgb(accent)
    y0 = hero_rect[3] + 26
    # CH pill (solid accent, white text)
    pill_font = _probe_font(36)
    label = f"CH. {int(chapter_number):02d} · {(title or '').strip().upper()}"
    tw = _text_width(label, pill_font)
    th = _line_height(pill_font)
    pad_x, pad_y = 22, 12
    pw, ph = tw + 2 * pad_x, th + 2 * pad_y
    draw.rounded_rectangle([48, y0, 48 + pw, y0 + ph], radius=12, fill=acc)
    draw.text((48 + pad_x, y0 + pad_y - 3), label, font=pill_font, fill=(255, 255, 255))
    # Display title (serif, wrapped to 2 lines)
    title_font = _probe_font(72, serif=True)
    max_w = w - 170
    lines = _wrap((title or "").strip().upper(), title_font, max_w)[:2]
    ty = y0 + ph + 26
    for ln in lines:
        draw.text((48, ty), ln, font=title_font, fill=INK_COLOR)
        ty += _line_height(title_font) + 8
    # Series tag
    if series_tag:
        tag_font = _probe_font(34)
        draw.text((50, ty + 6), series_tag.upper(), font=tag_font, fill=INK_COLOR)
        ty += _line_height(tag_font) + 20
    # Vertical Japanese title stacked in the right margin of the bottom zone
    jp = (jp_title or "").strip()
    if jp:
        jp_font = _probe_sfx_font(52)
        jx = w - 96
        jy = y0 + 8
        for ch in jp:
            draw.text((jx, jy), ch, font=jp_font, fill=INK_COLOR)
            jy += _line_height(jp_font) + 10
    # Narration box under the title block (bottom-left, never over the hero)
    if narration:
        draw_caption(draw, narration, zone="bottom", canvas_w=w, canvas_h=h, accent=accent)


def render_beat(
    beat,
    shot,
    img_path: Path | str | None,
    t_local: float,
    *,
    fps: int = FPS_DEFAULT,
    accent: str = ACCENT_COLOR,
    canvas_w: int = WIDTH,
    canvas_h: int = HEIGHT,
    src_img: Image.Image | None = None,
    panel_imgs: list | None = None,
    is_final: bool = False,
    hard_cut: bool = False,
    chapter_title: str | None = None,
    chapter_number: int = 1,
    frame_index: int = 0,
    beat_span_s: float | None = None,
    series_tag: str = "",
    jp_title: str = "",
    spot_name: str = "",
    genre: str = "",
) -> np.ndarray:
    """Render one frame at beat-local *t_local* in [0,1] (normalized) or seconds.

    Panels come from `panel_imgs` (distinct images, one per Panel); grouped beats
    render their whole page intra-beat with per-panel reveals. Clean ink art is
    composited unchanged. Quiet/silent beats carry NO caption. `TO BE CONTINUED`
    renders only when `is_final`. ``frame_index`` is the absolute frame within the
    beat (for pool determinism); ``beat_span_s`` converts normalized t to seconds.
    """
    t01 = float(t_local)
    if t01 > 1.0:  # caller passed seconds for a ~1s beat at 24fps scale; normalize
        t01 = min(t01 / max(fps, 1), 1.0)
    t01 = max(0.0, min(t01, 1.0))
    span_s = float(beat_span_s) if beat_span_s else \
        float(getattr(beat, "end_s", 0) or 0) - float(getattr(beat, "start_s", 0) or 0) \
        if beat is not None and getattr(beat, "end_s", None) else 3.0
    if span_s <= 0:
        span_s = 3.0
    t_sec = t01 * span_s
    clip_s = float(getattr(beat, "clip_s", 0.0) or 0.0) if beat is not None else 0.0

    raw_layout = ((getattr(shot, "layout", "panel") if shot else "panel") or "panel").strip().lower()
    try:
        from scenes import _migrate_layout as _mig
        layout = _mig(raw_layout)
    except Exception:
        layout = raw_layout
    panels = []
    if shot is not None and hasattr(shot, "panels_list"):
        try:
            panels = shot.panels_list()
        except Exception:
            panels = []
    sfx_shot = (getattr(shot, "sfx_text", "") or "") if shot else ""
    shot_index = int(getattr(beat, "shot_index", 0) or 0) if beat is not None else 0
    beat_seed = f"{shot_index}:{int(getattr(beat, 'global_index', 0) or 0)}"

    if panel_imgs:
        imgs = list(panel_imgs)
    elif src_img is not None:
        imgs = [src_img]
    elif img_path and Path(img_path).exists():
        imgs = [Image.open(img_path).convert("RGB")]
    else:
        imgs = [Image.fromarray(paper_canvas(canvas_w, canvas_h, seed=0))]

    # Grouped beats arrive with every panel's image (frame_indices); legacy beats
    # carry one image and panels derive from layout implications (never clone).
    frame_indices = getattr(beat, "frame_indices", ()) if beat is not None else ()
    implied = {"hero_stack": 4, "cold_open": 4, "triptych": 3, "split_slant": 2,
               "climax_burst": 4, "eye_push": 2, "finale_spread": 1, "panel": 1,
               "quiet_ma": 1, "intro_montage": 4, "title_hero_split": 1,
               "pip_inset": 2, "sequential_triptych": 3, "asymmetric_split": 3,
               "speedline_eye_strip": 1, "impact_beam_cut": 1, "silent_beat": 1,
               "book_spread_finale": 1}.get(layout, 1)
    if frame_indices:
        n = len(frame_indices)
    elif len(panels) >= 2:
        n = len(panels)
    elif len(imgs) > 1:
        n = len(imgs)
    else:
        n = implied
    if len(imgs) == 1 and not frame_indices and not (panels and len(panels) >= 2):
        n = 1
    n = max(1, min(n, 4))

    # Never one image repeated across slots: a short image list collapses the
    # page to a single full frame instead of cloning the last image (the Beat 12
    # triple bare-feet bug).
    slot_imgs = _slot_images(imgs, n)
    if len(slot_imgs) < n:
        rects = _layout_rects(layout, 1, canvas_w, canvas_h)[:1]
        n = len(rects)
    else:
        rects = _layout_rects(layout, n, canvas_w, canvas_h)[:n]

    # Reveal gating (intra-beat pages): unrevealed panels stay on paper.
    reveals = _reveal_times(layout, panels[:n] if panels else [None] * n,
                            span_s, clip_s, shot)

    canvas = Image.fromarray(paper_canvas(canvas_w, canvas_h, seed=0))

    # Eye-strip background: rotating/pulsing speedlines behind the strip.
    if layout == "speedline_eye_strip":
        overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        boil = int(t_sec * 12)
        lined = focus_lines(overlay, center=(canvas_w // 2, canvas_h // 2),
                            seed=boil % 1000, rotation=2 * math.pi * t_sec / 8.0)
        la = np.array(lined)
        la[:, :, 3] = (la[:, :, 3].astype(np.float32) * 0.55).astype(np.uint8)
        canvas = Image.alpha_composite(canvas.convert("RGBA"),
                                       Image.fromarray(la, "RGBA")).convert("RGB")

    motion_default = _LAYOUT_MOTION.get(layout, "static")
    shot_motion = (getattr(shot, "motion_type", "") or "") if shot else ""

    for i, (x0, y0, x1, y1) in enumerate(rects):
        if i < len(reveals) and t_sec < reveals[i]:
            continue  # not yet revealed: paper stays
        panel = panels[i] if i < len(panels) else None
        role = getattr(panel, "role", "hero") if panel else "hero"
        if role == "empty":
            # Production path never draws a dashed-empty panel: a missing image is a
            # gate failure upstream, not a layout choice. `_paste_dashed_empty` stays
            # for the preview/readcheck path only.
            continue
        src = slot_imgs[i] if i < len(slot_imgs) else slot_imgs[0]
        pw, ph = max(x1 - x0 - 2 * BORDER_WIDTH, 1), max(y1 - y0 - 2 * BORDER_WIDTH, 1)
        import hashlib
        digest = hashlib.md5(
            np.asarray(src.resize((32, 32))).tobytes()).hexdigest()[:12]
        cleaned = clean_panel(src, pw, ph, cache_key=(digest, src.size, pw, ph))
        cam = (getattr(panel, "camera", "") if panel else "") or ""
        if (not cam or cam == "static") and shot_motion:
            cam = shot_motion
        if (not cam or cam == "static") and motion_default != "static":
            cam = motion_default
        if cam and cam != "static":
            local_t = t01
            if layout == "pip_inset" and i == 1:
                local_t = min(max((t_sec - reveals[i]) / 0.12, 0.0), 1.0) if i < len(reveals) else t01
            cleaned = _cam_transform(cleaned, local_t, cam, seed=shot_index * 31 + i)
        if layout == "pip_inset" and i == 1:
            # Slide/pop inset: 12px white outer frame + ink inner frame.
            ix0, iy0, ix1, iy1 = x0 - 12, y0 - 12, x1 + 12, y1 + 12
            _paste_binding(canvas, cleaned, ix0, iy0, ix1, iy1, border=BORDER_WIDTH)
            d = ImageDraw.Draw(canvas)
            for b in range(12):
                d.rectangle([x0 - 12 + b, y0 - 12 + b, x1 + 12 - 1 - b, y1 + 12 - 1 - b],
                            outline=(255, 255, 255))
            d.rectangle([x0 - 1, y0 - 1, x1, y1], outline=INK_COLOR, width=BORDER_WIDTH)
        elif layout == "book_spread_finale":
            canvas.paste(cleaned, (x0, y0))
        else:
            _paste_binding(canvas, cleaned, x0, y0, x1, y1)

    # Intro montage centre divider (spot colour, brief §2.1) once panels start landing.
    if layout == "intro_montage" and n >= 2:
        d = ImageDraw.Draw(canvas)
        acc = _hex_to_rgb(accent)
        mx, my = canvas_w // 2, canvas_h // 2
        d.rectangle([mx - 2, 14, mx + 2, canvas_h - 14], fill=acc)
        d.rectangle([14, my - 2, canvas_w - 14, my + 2], fill=acc)

    # Spine shadow (finale only, before FX/lettering).
    if layout == "book_spread_finale":
        canvas = draw_book_spine(canvas)

    # Beam beat post-passes (before lettering so text stays readable).
    if layout == "impact_beam_cut":
        # One-frame negative flash on the actual impact frame only: the beat's first
        # frame at the cut. A direct render of a later moment must not invert.
        if int(frame_index) == 0 and t_sec < 0.04:
            canvas = invert_flash(canvas, accent=accent)
        if t_sec < 0.4:
            canvas = apply_shake(canvas, t_sec, seed=beat_seed)
        canvas = draw_energy_beam(canvas, t_sec, accent=accent, seed=beat_seed)
        canvas = apply_freeze(canvas, t_sec)
    elif hard_cut and t01 < 0.04:
        canvas = invert_flash(canvas, accent=accent)

    # Foreground particles (mood/kind from the shot; hero-clipped on title split).
    p_kind = ((getattr(shot, "particles_kind", "") or "") if shot else "") or \
        {"emotional": "petals", "action": "embers", "tense": "ash",
         "quiet": "snow", "resolved": "petals"}.get(
            (getattr(shot, "mood", "") or "") if shot else "", "")
    p_density = int(getattr(shot, "particles_density", 0) or 0) if shot else 0
    if layout == "impact_beam_cut":
        p_kind, p_density = "debris", max(p_density, 40)
    if p_kind and p_kind != "none":
        clip = rects[0] if layout == "title_hero_split" and rects else None
        canvas = draw_particles(canvas, t_sec, seed=beat_seed, kind=p_kind,
                                accent=accent,
                                density=p_density or PARTICLE_DEFAULT_DENSITY,
                                clip_rect=clip)

    # Magic circle over the eye strip.
    if layout == "speedline_eye_strip":
        strip_rect = rects[0] if rects else (0, canvas_h // 3, canvas_w, 2 * canvas_h // 3)
        centre = ((strip_rect[0] + strip_rect[2]) // 2, (strip_rect[1] + strip_rect[3]) // 2)
        canvas = draw_magic_circle(canvas, t_sec, centre=centre, accent=accent,
                                   radius=min(270, (strip_rect[3] - strip_rect[1]) // 2 - 30))

    # Timestamp pills (panel-level, then shot-level for panel 0).
    for i, rect in enumerate(rects[:len(panels)]):
        tag = (getattr(panels[i], "timestamp_tag", "") or "") if i < len(panels) else ""
        if i == 0 and not tag and shot is not None:
            tag = getattr(shot, "timestamp_tag", "") or ""
        if tag:
            canvas = draw_timestamp_pill(canvas, tag, anchor_rect=rect)

    is_quiet = layout in _QUIET_LAYOUTS
    raw_cue = getattr(shot, "sfx_cue01", None) if shot is not None else None
    cue01 = float(raw_cue) if raw_cue is not None else -1.0
    cue_t = cue01 * span_s if cue01 >= 0 else 0.0
    if not is_quiet:
        draw = ImageDraw.Draw(canvas)
        is_grouped = layout in _GROUPED_LAYOUTS
        p_idx = 0 if is_grouped or beat is None else int(getattr(beat, "panel_index", 0) or 0)
        active = panels[p_idx] if 0 <= p_idx < len(panels) else (panels[0] if panels else None)
        speaker = (getattr(active, "speaker", "") or "").strip() if active else ""
        if is_grouped:
            frag = (getattr(shot, "speech", "") if shot else "") or \
                   (getattr(shot, "narration", "") if shot else "") or \
                   (getattr(active, "narration", "") if active else "")
        else:
            frag = (getattr(active, "narration", "") if active else "") or \
                   (getattr(shot, "speech", "") if shot else "") or \
                   (getattr(shot, "narration", "") if shot else "")
        frag = " ".join((frag or "").split()).strip()
        has_frag = bool(frag) and frag.lower().strip(" .\"'") not in {"none", "silent", "n/a", "-", "—"}
        if layout == "title_hero_split":
            _draw_title_column(canvas, chapter_number=chapter_number,
                               title=chapter_title or (getattr(shot, "end_card_text", "") or ""),
                               series_tag=series_tag,
                               jp_title=jp_title or (getattr(shot, "title_jp", "") or ""),
                               narration=frag if has_frag else "",
                               accent=accent, hero_rect=rects[0] if rects else (14, 14, canvas_w - 14, int(canvas_h * 0.6)))
        elif has_frag:
            if speaker and speaker.upper() != "NARRATOR":
                anchor = getattr(active, "speaker_anchor", "top_right") or "top_right"
                rect = draw_balloon(draw, frag, anchor=anchor,
                                    canvas_w=canvas_w, canvas_h=canvas_h)
                acc_subj = bool(getattr(active, "accent_subject", False))
                draw_speaker_pill(draw, speaker, rect, accent_subject=acc_subj, accent=accent)
            else:
                cap_w = int(canvas_w * 0.58) if layout == "pip_inset" else None
                draw_caption(draw, frag, zone="bottom",
                             canvas_w=canvas_w, canvas_h=canvas_h, accent=accent,
                             max_w=cap_w)
        # SFX: impact layouts, or any panel that explicitly sets sfx_text.
        sfx_text = ""
        sfx_from_panel = False
        for p in panels:
            if (getattr(p, "sfx_text", "") or "").strip():
                sfx_text = p.sfx_text
                sfx_from_panel = True
                break
        if not sfx_text:
            sfx_text = sfx_shot
        if (sfx_text or "").strip() and (sfx_from_panel or layout in _SFX_LAYOUTS):
            if t_sec + 1e-9 >= cue_t:
                sfx_pos = None
                sfx_base = None
                sfx_max_w = None
                if layout == "pip_inset" and len(rects) >= 2:
                    ix0, _iy0, _ix1, iy1 = rects[1]
                    sfx_pos = (SFX_PAD + 8, iy1 - 150)
                    sfx_base = 110
                    sfx_max_w = max(120, ix0 - 24 - (SFX_PAD + 8))
                canvas = draw_sfx_slam(canvas, sfx_text, t_local=t01,
                                       pos=sfx_pos, base_size=sfx_base,
                                       t_sec=max(t_sec - cue_t, 0.0), accent=accent,
                                       seed=beat_seed, max_w=sfx_max_w)
    else:
        # Quiet beat (brief §2.8): no caption, no narration box. The vertical
        # シーン margin mark is drawn ONLY from an explicit panel-level sfx_text
        # (the silent_beat layout derives one) — a quiet beat never picks up a
        # shot-level SFX, and never invents one.
        sfx_text = ""
        for p in panels:
            if (getattr(p, "sfx_text", "") or "").strip():
                sfx_text = p.sfx_text
                break
        # A panel-less silent_beat shot states its mark explicitly on the shot
        # itself (e.g. シーン); legacy quiet_ma ignores shot-level SFX so old
        # English SFX strings never draw tofu boxes. Never invented when empty.
        if not sfx_text.strip() and raw_layout != "quiet_ma":
            sfx_text = sfx_shot
        if sfx_text.strip() and t_sec + 1e-9 >= cue_t:
            mx = canvas_w - SFX_PAD - 90
            canvas = draw_sfx_slam(canvas, sfx_text, t_local=t01,
                                   t_sec=max(t_sec - cue_t, 0.0),
                                   accent=accent, vertical=True,
                                   pos=(mx, int(canvas_h * 0.30)), seed=beat_seed)

    if chapter_title and layout not in ("title_hero_split", "book_spread_finale"):
        _draw_chapter_header(canvas, chapter_number, chapter_title, accent=accent)

    if is_final:
        if layout == "book_spread_finale":
            # Bottom-left end card (brief §2.8) above the full-width paper TBC band.
            canvas = _draw_end_card(canvas, shot, accent=accent, spot_name=spot_name,
                                    chapter_number=chapter_number,
                                    chapter_title=chapter_title, genre=genre)
        canvas = _draw_tbc_band(canvas, "TO BE CONTINUED")
    elif beat is not None and getattr(beat, "shot_index", None) is not None and not is_quiet:
        _draw_page_number(canvas, int(beat.shot_index) + 1)

    return np.array(canvas.convert("RGB"), dtype=np.uint8)


def _draw_page_number(canvas: Image.Image, page: int) -> None:
    """Small manga page number, bottom margin only (never on quiet panels' centre)."""
    font = _probe_font(30, serif=True)
    draw = ImageDraw.Draw(canvas)
    text = str(page)
    tw = _text_width(text, font)
    x, y = canvas.width - tw - 36, canvas.height - 52
    draw.text((x, y), text, font=font, fill=INK_COLOR,
              stroke_width=3, stroke_fill=PAPER_COLOR)


def _draw_tbc_band(canvas: Image.Image, text: str) -> Image.Image:
    """Cliffhanger band in the bottom margin, final beat only."""
    w, h = canvas.size
    font = _probe_font(54)
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = SFX_PAD, h - 190, w - SFX_PAD, h - SFX_PAD
    draw.rectangle([x0, y0, x1, y1], fill=PAPER_COLOR, outline=INK_COLOR, width=6)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((x0 + x1 - tw) // 2, (y0 + y1 - th) // 2 - bbox[1]), text,
              font=font, fill=INK_COLOR)
    return canvas


def _draw_end_card(canvas: Image.Image, shot=None, *, accent: str = ACCENT_COLOR,
                   spot_name: str = "", chapter_number: int = 1,
                   chapter_title: str | None = None, genre: str = "",
                   text: str = "") -> Image.Image:
    """Bottom-left end card (brief §2.8): white box, 8px accent left bar, display
    title, style-spec line, black つづく / TO BE CONTINUED pill. Called with the
    legacy ``text`` positional by old callers too."""
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    acc = _hex_to_rgb(accent)
    title = (getattr(shot, "end_card_text", "") or "").strip() if shot is not None else ""
    title = title or (text or "").strip() or (chapter_title or "").strip() or "TO BE CONTINUED"
    if title.upper().startswith("TO BE CONTINUED"):
        title = "TO BE CONTINUED"
    specs = " · ".join(p for p in (genre, "9:16", f"spot: {spot_name}" if spot_name else "") if p)
    title_font = _probe_font(56, serif=True)
    spec_font = _probe_font(30)
    pill_font = _probe_font(36)
    box_w = min(620, w - 2 * SFX_PAD)
    # The card sits above the bottom-margin TBC band (h-190..h-40) so the band's
    # paper fill stays measurable beneath it.
    box_y = h - 520
    box_h = (h - 210) - box_y
    box_x = SFX_PAD + 8
    # 3px accent offset shadow, paper fill, ink border, 8px accent left bar
    draw.rectangle([box_x + 3, box_y + 3, box_x + box_w + 3, box_y + box_h + 3], fill=acc)
    draw.rectangle([box_x, box_y, box_x + box_w, box_y + box_h],
                   fill=PAPER_COLOR, outline=INK_COLOR, width=CAPTION_BORDER_WIDTH)
    draw.rectangle([box_x + CAPTION_BORDER_WIDTH, box_y + CAPTION_BORDER_WIDTH,
                    box_x + CAPTION_BORDER_WIDTH + END_CARD_BAR_WIDTH,
                    box_y + box_h - CAPTION_BORDER_WIDTH], fill=acc)
    tx = box_x + CAPTION_BORDER_WIDTH + END_CARD_BAR_WIDTH + 28
    ty = box_y + 34
    for ln in _wrap(title.upper(), title_font, box_w - (tx - box_x) - 24)[:3]:
        draw.text((tx, ty), ln, font=title_font, fill=INK_COLOR)
        ty += _line_height(title_font) + 8
    if specs:
        draw.text((tx, ty + 6), specs, font=spec_font, fill=INK_COLOR)
        ty += _line_height(spec_font) + 20
    # Black つづく / TO BE CONTINUED pill
    pill_label = "つづく  TO BE CONTINUED"
    try:
        pill_font_cjk = _probe_sfx_font(36)
    except Exception:
        pill_font_cjk = pill_font
    pw = _text_width(pill_label, pill_font_cjk) + 44
    ph = _line_height(pill_font_cjk) + 26
    py = box_y + box_h - ph - 30
    draw.rounded_rectangle([tx, py, tx + pw, py + ph], radius=12, fill=INK_COLOR)
    draw.text((tx + 22, py + 10), pill_label, font=pill_font_cjk, fill=(255, 255, 255))
    return canvas


def _end_card_text(shot):
    explicit = (getattr(shot, "end_card_text", "") or "").strip() if shot else ""
    if explicit:
        return explicit
    part = getattr(shot, "part_number", None) if shot else None
    total = getattr(shot, "total_parts", None) if shot else None
    if part and total and int(part) < int(total):
        return f"TO BE CONTINUED — PART {int(part) + 1}"
    return "TO BE CONTINUED"


# ---------------------------------------------------------------------------
# ffmpeg plumbing (moved from the deleted render.py; pipe path uses probe only)
# ---------------------------------------------------------------------------

def _probe_seconds(path: Path) -> float | None:
    """Container duration in seconds, or None when ffprobe cannot read the file."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=False).stdout.strip()
        return float(out) if out else None
    except (OSError, ValueError):
        return None


def _build_ffmpeg_cmd(
    output_path: Path,
    audio_path: Path,
    total_s: float,
    audio_filter_graph: str,
    *,
    fps: int = FPS_DEFAULT,
    width: int = WIDTH,
    height: int = HEIGHT,
    music_path: Path | None = None,
) -> list[str]:
    """ffmpeg cmd for the manga pipe render.

    Input 0: rawvideo rgb24 pipe. Input 1: audio WAV. Input 2 (only when a music
    bed is mixed): the music file the graph's [2:a] leg consumes.
    """
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(audio_path),
    ]
    if music_path is not None:
        cmd += ["-i", str(music_path)]
    if audio_filter_graph:
        cmd += ["-filter_complex", audio_filter_graph]
        cmd += ["-map", "0:v", "-map", "[aout]"]
    else:
        cmd += ["-map", "0:v", "-map", "1:a"]
    cmd += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-t", f"{total_s:.3f}",
        str(output_path),
    ]
    return cmd


# ---------------------------------------------------------------------------
# render_manga
# ---------------------------------------------------------------------------

def render_manga(
    shots: list,
    frames: list[Path],
    timeline,
    audio_path: Path,
    output_path: Path,
    *,
    fps: int = FPS_DEFAULT,
    accent: str = ACCENT_COLOR,
    workers: int = 4,
    preview_dir: Path | None = None,
    music_path: Path | None = None,
    foley_track=None,
    chapter_title: str | None = None,
    chapter_number: int = 1,
    series_tag: str = "",
    jp_title: str = "",
    spot_name: str = "",
    genre: str = "",
) -> bool:
    """Full manga-panels render: frame generation + ffmpeg pipe.

    `frames` holds one DISTINCT image per panel beat (timeline expanded by
    audio_mixer.build_timeline); beat.shot_index/panel_index address into it.
    Music + foley are actually mixed here (they were dead-wired before): the
    caller passes the resolved `music_path` and a rendered foley track.

    When *preview_dir* is set, writes exactly 5 PNGs named by PREVIEW_KEYS.
    Returns True on success (mirrors the old encode contract).
    """
    output_path = Path(output_path)
    audio_path = Path(audio_path)

    if not timeline.beats:
        logger.error("render_manga: timeline has no beats")
        return False

    has_music = music_path is not None and Path(music_path).exists()
    try:
        from audio_mixer import mix_final
        audio_graph = mix_final(
            voice=timeline.track,
            foley_track=foley_track if foley_track is not None
            else np.zeros_like(timeline.track),
            music_path=Path(music_path) if has_music else None,
            total_s=timeline.total_s,
        )
    except (ImportError, ModuleNotFoundError):
        audio_graph = ""

    cmd = _build_ffmpeg_cmd(
        output_path, audio_path, timeline.total_s, audio_graph, fps=fps,
        music_path=Path(music_path) if has_music else None,
    )

    preview_slot_beat: dict[int, int] = {}
    if preview_dir is not None:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)
        try:
            from scenes import _migrate_layout as _mig
        except Exception:
            _mig = lambda x: x
        for beat_index, beat in enumerate(timeline.beats):
            shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
            raw_lay = getattr(shot, "layout", "panel") if shot else "panel"
            slot = _LAYOUT_TO_PREVIEW_SLOT.get(raw_lay)
            if slot is None:
                slot = _LAYOUT_TO_PREVIEW_SLOT.get(_mig(raw_lay))
            if slot is not None and slot not in preview_slot_beat:
                preview_slot_beat[slot] = beat_index
        last_idx = len(timeline.beats) - 1
        for slot in range(len(PREVIEW_KEYS)):
            preview_slot_beat.setdefault(slot, last_idx)

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        logger.error("render_manga: could not start ffmpeg: %s", exc)
        return False

    stderr_tail: list[str] = []

    def _drain_stderr() -> None:
        try:
            for line in proc.stderr:
                stderr_tail.append(line.decode("utf-8", "replace").rstrip())
                del stderr_tail[:-50]
        except (ValueError, OSError):
            pass

    drainer = threading.Thread(target=_drain_stderr, daemon=True, name="ffmpeg-stderr")
    drainer.start()

    def _frame_paths_for(beat_index, beat):
        # Grouped beats carry every panel's frame (frame_indices); legacy expanded
        # beats carry exactly one image per beat.
        idxs = getattr(beat, "frame_indices", ()) or ()
        if idxs:
            return [frames[i] if 0 <= i < len(frames) else None for i in idxs]
        if len(frames) == len(timeline.beats):
            return [frames[beat_index]]
        if beat.shot_index < len(frames):
            return [frames[beat.shot_index]]
        return [None]

    try:
        from scenes import _migrate_layout as _mig_lay
    except Exception:
        _mig_lay = lambda x: x
    has_title_split = any(
        _mig_lay(getattr(shots[b.shot_index], "layout", "panel") if b.shot_index < len(shots) else "panel") == "title_hero_split"
        for b in timeline.beats
    )

    def _beat_chapter_title(beat_index: int, shot) -> str | None:
        if not chapter_title:
            return None
        lay = _mig_lay(getattr(shot, "layout", "panel") if shot else "panel")
        if lay in ("title_hero_split", "book_spread_finale"):
            return chapter_title
        if beat_index == 0 and not has_title_split:
            return chapter_title
        return None

    try:
        if workers <= 1:
            for beat_index, beat in enumerate(timeline.beats):
                beat._index = beat_index
                beat._total_beats = len(timeline.beats)
                n_frames_beat = math.ceil((beat.end_s - beat.start_s) * fps)
                shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
                raw_bytes = _render_beat_frames_pooled(
                    beat, n_frames_beat,
                    _frame_paths_for(beat_index, beat),
                    shot,
                    fps=fps, accent=accent,
                    preview_dir=preview_dir,
                    preview_keys=[PREVIEW_KEYS[slot] for slot, bi
                                  in preview_slot_beat.items() if bi == beat_index],
                    beat_total=n_frames_beat,
                    is_final=(beat_index == len(timeline.beats) - 1),
                    hard_cut=True,
                    chapter_title=_beat_chapter_title(beat_index, shot),
                    chapter_number=chapter_number,
                    series_tag=series_tag, jp_title=jp_title,
                    spot_name=spot_name, genre=genre,
                )
                try:
                    proc.stdin.write(raw_bytes)
                except (BrokenPipeError, OSError):
                    break
        else:
            workers = max(1, min(workers, os.cpu_count() or 1))
            chunk_frames = 8  # ~50 MB per result through the pool IPC
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for beat_index, beat in enumerate(timeline.beats):
                    beat._index = beat_index
                    beat._total_beats = len(timeline.beats)
                    duration = beat.end_s - beat.start_s
                    n_frames = math.ceil(duration * fps)
                    shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
                    preview_keys_for_beat: list[str] = []
                    if preview_dir is not None:
                        preview_keys_for_beat = [PREVIEW_KEYS[slot]
                                                 for slot, bi in preview_slot_beat.items()
                                                 if bi == beat_index]
                    pending: deque = deque()
                    broken = False

                    def _emit(fut) -> bool:
                        try:
                            proc.stdin.write(fut.result())
                        except (BrokenPipeError, OSError):
                            return False
                        return True

                    for start in range(0, n_frames, chunk_frames):
                        pending.append(pool.submit(
                            _render_beat_frames_pooled,
                            beat, min(chunk_frames, n_frames - start),
                            _frame_paths_for(beat_index, beat), shot,
                            fps=fps, accent=accent,
                            preview_dir=preview_dir,
                            preview_keys=preview_keys_for_beat,
                            frame_start=start,
                            beat_total=n_frames,
                            is_final=(beat_index == len(timeline.beats) - 1),
                            hard_cut=(start == 0),
                            chapter_title=_beat_chapter_title(beat_index, shot),
                            chapter_number=chapter_number,
                            series_tag=series_tag, jp_title=jp_title,
                            spot_name=spot_name, genre=genre,
                        ))
                        while len(pending) >= workers:
                            if not _emit(pending.popleft()):
                                broken = True
                                break
                        if broken:
                            break
                    while pending and not broken:
                        broken = not _emit(pending.popleft())
                    if broken:
                        break
    except BrokenPipeError:
        pass
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        proc.wait()
        drainer.join(timeout=5)
        if proc.returncode and stderr_tail:
            logger.error("ffmpeg failed (%s); stderr tail:\n%s",
                         proc.returncode, "\n".join(stderr_tail[-5:]))

    if proc.returncode:
        logger.error("render_manga: ffmpeg exited %s", proc.returncode)
        output_path.unlink(missing_ok=True)
        return False
    if not output_path.exists() or output_path.stat().st_size == 0:
        logger.error("render_manga: ffmpeg exited 0 but wrote no output")
        return False
    seconds = _probe_seconds(output_path)
    if seconds is None:
        logger.error("render_manga: ffprobe could not read %s", output_path)
        output_path.unlink(missing_ok=True)
        return False
    tol = max(1.0, timeline.total_s * 0.25)
    if abs(seconds - timeline.total_s) > tol:
        logger.error("render_manga: encode is %.2fs but timeline is %.2fs; discarding",
                     seconds, timeline.total_s)
        output_path.unlink(missing_ok=True)
        return False
    return True


def _load_frame(path) -> Image.Image | None:
    if path and Path(path).exists():
        try:
            return Image.open(path).convert("RGB")
        except OSError:
            return None
    return None


def _render_beat_frames_pooled(beat, n_frames, frame_paths, shot, *,
                               fps: int, accent: str, preview_dir, preview_keys,
                               frame_start: int = 0, beat_total: int = 0,
                               is_final: bool = False, hard_cut: bool = False,
                               chapter_title: str | None = None,
                               chapter_number: int = 1,
                               series_tag: str = "", jp_title: str = "",
                               spot_name: str = "", genre: str = "") -> bytes:
    """Pool worker: render frames [frame_start, frame_start+n_frames) of one beat.

    Absolute frame indices (frame_start+fi) are passed through so FX/reveal math
    is identical whether rendered in one chunk or many (determinism contract).
    """
    panel_imgs = [im for im in (_load_frame(p) for p in (frame_paths or [])) if im is not None] \
        or ([None] if not frame_paths else [])
    panel_imgs = [im for im in panel_imgs if im is not None]
    src_img = panel_imgs[0] if panel_imgs else None
    span_s = float(getattr(beat, "end_s", 0) or 0) - float(getattr(beat, "start_s", 0) or 0)
    frames_data = bytearray()
    preview_fi = min(beat_total - 1, max(1, int(beat_total * 0.85))) if beat_total > 1 else 0
    for fi in range(frame_start, frame_start + n_frames):
        t_local = fi / max(beat_total - 1, 1) if beat_total else fi / max(fps, 1)
        arr = render_beat(
            beat, shot, None, t_local,
            fps=fps, accent=accent, src_img=src_img, panel_imgs=panel_imgs or None,
            is_final=is_final, hard_cut=hard_cut and fi == 0,
            chapter_title=chapter_title, chapter_number=chapter_number,
            frame_index=fi, beat_span_s=span_s if span_s > 0 else None,
            series_tag=series_tag, jp_title=jp_title,
            spot_name=spot_name, genre=genre,
        )
        frame = Image.fromarray(arr, "RGB")
        if preview_dir and preview_keys and fi == preview_fi:
            for _pk in preview_keys:
                frame.save(Path(preview_dir) / f"{_pk}.png")
        frames_data.extend(frame.convert("RGB").tobytes())
    return bytes(frames_data)


def _render_beat_frames(beat, n_frames, shots_or_path, shot_or_frames=None, *,
                        fps: int = FPS_DEFAULT, accent: str = ACCENT_COLOR,
                        preview_dir=None, preview_keys=None,
                        frame_start: int = 0, beat_total: int = 0) -> bytes:
    """In-process beat render (tests / direct callers).

    Accepts either the new (beat, n, shots, frames) shape or the legacy
    (beat, n, frame_path, shot) shape so older callers keep working.
    """
    if isinstance(shots_or_path, (list, tuple)):
        shots, frames = list(shots_or_path), list(shot_or_frames or [])
        shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
        total_beats = getattr(beat, "_total_beats", None)
        is_final = total_beats is not None and getattr(beat, "_index", 0) == total_beats - 1
        if total_beats is not None and len(frames) == total_beats:
            frame_paths = [frames[getattr(beat, "_index", 0)]]
        elif beat.shot_index < len(frames):
            frame_paths = [frames[beat.shot_index]]
        else:
            frame_paths = [None]
    else:
        frame_paths = [shots_or_path]
        shot = shot_or_frames
        is_final = False
    return _render_beat_frames_pooled(
        beat, n_frames, frame_paths, shot, fps=fps, accent=accent,
        preview_dir=preview_dir, preview_keys=preview_keys or [],
        frame_start=frame_start, beat_total=beat_total, is_final=is_final)
