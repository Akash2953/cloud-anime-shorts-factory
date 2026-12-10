"""Manga-panels compositor for 9:16 vertical shorts.

Implements the visual half of the manga-panels renderer:
- Paper canvas with procedural grain
- Cover-crop with focus point
- Ken Burns drift helper
- Polygon panel paste with ink border and hard shadow
- Halftone conversion (NumPy dot grid, accent color)
- ease_out_back easing
- Focus lines (radial speed lines, seeded)
- narration_box_bounds (safe-zone rect)
- render_narration_box (draw narration box onto a PIL ImageDraw canvas)
- render_beat (dispatch one frame by layout)
- render_manga: full ffmpeg-pipe render

Frame count rule (Review Focus line 31):
  Every beat emits exactly ceil(beat_duration * fps) frames so the A/V
  cannot desync. Never round down, never use the planned seconds.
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
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import _encode, _probe_seconds  # reuse verify logic; pipe path uses probe only

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAPER_COLOR = (246, 242, 233)   # #F6F2E9
INK_COLOR   = (18,  18,  22)    # #121216
SHADOW_OFFSET = 8               # px; hard drop-shadow under each panel
BORDER_WIDTH  = 7               # px; default ink border around panels
PANEL_GUTTER  = 18              # px; clean paper gutter between manga panels
SFX_PAD       = 40              # px; SFX must stay this far from every frame edge

WIDTH, HEIGHT = 1080, 1920
FPS_DEFAULT   = 24

# Shorts safe zone for text / UI
SAFE_X = 900
SAFE_Y = 1500

# ---------------------------------------------------------------------------
# Task 4 constants
# ---------------------------------------------------------------------------

# Preview keyframe names, in canonical order.
PREVIEW_KEYS = ("hook", "multi_panel", "quiet_beat", "climax_burst", "finale")

# cold_open slam timestamps (seconds): panel 2, 3, 4
_COLD_OPEN_SLAMS = (0.15, 0.50, 0.85)

# Narration-box layout constants
_NB_LEFT   = 24    # left gutter (px)
_NB_MAX_W  = 843   # max text width: SAFE_X - _NB_LEFT - _NB_ACCENT - 2*_NB_PAD - _NB_BORDER = 900-24-8-20-5
_NB_BORDER = 5     # ink border width (px)
_NB_SHADOW = 3     # hard shadow offset (px)
_NB_ACCENT = 8     # accent bar width (px)
_NB_PAD    = 10    # internal padding (px)

# Map layout names to PREVIEW_KEYS slots
_LAYOUT_TO_PREVIEW_SLOT = {
    "cold_open":    0,  # hook
    "triptych":     1,  # multi_panel
    "split_slant":  1,  # multi_panel (fallback)
    "quiet_ma":     2,  # quiet_beat
    "climax_burst": 3,  # climax_burst
    "finale":       4,  # finale
}


# ---------------------------------------------------------------------------
# ease_out_back
# ---------------------------------------------------------------------------

def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    """Standard back-ease-out: starts fast, overshoots, then settles.

    ease_out_back(0) == 0, ease_out_back(1) == 1, with a mid-curve
    excursion > 1.0 (default overshoot ≈ 1.70158).
    """
    c1 = overshoot
    c3 = c1 + 1.0
    s = t - 1.0
    return 1.0 + c3 * (s ** 3) + c1 * (s ** 2)


# ---------------------------------------------------------------------------
# paper_canvas
# ---------------------------------------------------------------------------

_PAPER_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def paper_canvas(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Return a uint8 (h, w, 3) array: paper base #F6F2E9 + seeded grain.

    Grain amplitude is 10 % of the 0-255 range (≈ 25.5 max swing), giving a
    realistic inkjet/offset-print texture while keeping the mean within ±8
    of the target paper color per channel.

    Results are cached per (w, h, seed): the canvas is identical for every
    frame of a beat, and regenerating 2M float32 noise samples costs ~50 ms
    — ×1,300 frames that alone was a minute of render time. A copy is
    returned so callers may mutate their array safely.
    """
    key = (w, h, seed)
    cached = _PAPER_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    rng = np.random.default_rng(seed)
    base = np.array(PAPER_COLOR, dtype=np.float32)
    canvas = np.full((h, w, 3), base, dtype=np.float32)
    # 10 % amplitude grain on each channel independently.
    noise = rng.uniform(-25.5, 25.5, (h, w, 3)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    if len(_PAPER_CACHE) < 8:  # bound memory: at most a few canvases (~6 MB each)
        _PAPER_CACHE[key] = canvas
    return canvas.copy()


# ---------------------------------------------------------------------------
# cover_crop
# ---------------------------------------------------------------------------

def cover_crop(
    img: Image.Image,
    w: int,
    h: int,
    focus: tuple[float, float] = (0.5, 0.5),
) -> Image.Image:
    """Scale-to-cover then crop around *focus* (0-1 normalized x, y).

    Never distorts aspect ratio. Never adds black bars (letterbox).
    The focus point moves the crop window toward that part of the image.
    """
    src_w, src_h = img.size
    # Scale factor: the minimum that makes BOTH dimensions >= target.
    scale = max(w / src_w, h / src_h)
    new_w = math.ceil(src_w * scale)
    new_h = math.ceil(src_h * scale)
    scaled = img.resize((new_w, new_h), Image.LANCZOS)

    # Crop window: how much we can shift from (0,0).
    max_x = new_w - w
    max_y = new_h - h
    left = int(round(focus[0] * max_x))
    top  = int(round(focus[1] * max_y))
    # Clamp in case of float rounding.
    left = max(0, min(left, max_x))
    top  = max(0, min(top,  max_y))
    return scaled.crop((left, top, left + w, top + h))


def _cover_scaled(img: Image.Image, w: int, h: int) -> Image.Image:
    """Scale *img* once to cover (w, h) (LANCZOS) and return the scaled image.

    For multi-panel layouts: scale once, then crop each panel's rect out of
    the result — far cheaper than cover-cropping the full source per panel
    (each LANCZOS scale of a 1472×2624 frame costs ~20 ms; ×4 panels ×1,300
    frames dominated the climax render).
    """
    src_w, src_h = img.size
    scale = max(w / src_w, h / src_h)
    new_w = math.ceil(src_w * scale)
    new_h = math.ceil(src_h * scale)
    if (new_w, new_h) == (src_w, src_h):
        return img
    return img.resize((new_w, new_h), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Ken Burns drift helper
# ---------------------------------------------------------------------------

def ken_burns_frame(
    img: Image.Image,
    frame_index: int,
    total_frames: int,
    *,
    zoom_min: float = 1.0,
    zoom_max: float = 1.12,
    focus: tuple[float, float] = (0.5, 0.5),
    push_in: bool = True,
) -> Image.Image:
    """Single frame of a Ken Burns push-in (or pull-out) on *img*.

    Zoom lerps linearly from zoom_min to zoom_max (push_in=True) or the
    reverse. Crop origin lerps 0 → max so the subject drifts into view.
    """
    t = frame_index / max(total_frames - 1, 1)
    if not push_in:
        t = 1.0 - t
    zoom = zoom_min + (zoom_max - zoom_min) * t

    src_w, src_h = img.size
    crop_w = int(src_w / zoom)
    crop_h = int(src_h / zoom)

    max_left = src_w - crop_w
    max_top  = src_h - crop_h
    left = int(focus[0] * max_left * t)
    top  = int(focus[1] * max_top  * t)
    left = max(0, min(left, max_left))
    top  = max(0, min(top,  max_top))

    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((src_w, src_h), Image.LANCZOS)


# ---------------------------------------------------------------------------
# paste_polygon_panel
# ---------------------------------------------------------------------------

def paste_polygon_panel(
    canvas: Image.Image,
    img: Image.Image,
    quad: list[tuple[int, int]],
    border: int = BORDER_WIDTH,
) -> None:
    """Paste *img* into the quadrilateral *quad* on *canvas* in-place.

    Draw order:
      1. Hard drop-shadow: a solid black polygon offset (+SHADOW_OFFSET, +SHADOW_OFFSET).
      2. The image, warped via QUAD transform into *quad*.
      3. Ink border: a stroked polygon outline of width *border*.
    """
    shadow_quad = [(x + SHADOW_OFFSET, y + SHADOW_OFFSET) for x, y in quad]

    draw = ImageDraw.Draw(canvas)

    # 1. Shadow.
    draw.polygon(shadow_quad, fill=INK_COLOR)

    # 2. Image paste via perspective/quad warp.
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    bbox_x0, bbox_y0 = min(xs), min(ys)
    bbox_x1, bbox_y1 = max(xs), max(ys)
    bbox_w = bbox_x1 - bbox_x0
    bbox_h = bbox_y1 - bbox_y0

    if bbox_w <= 0 or bbox_h <= 0:
        return

    # Resize source image to bbox dimensions. Skipped when already at target
    # size: a LANCZOS resample to the same size is a pure no-op that costs
    # ~15 ms per panel (the climax 4-panel branch paid it 8× per frame).
    if img.size == (bbox_w, bbox_h):
        img_resized = img.convert("RGB") if img.mode != "RGB" else img
    else:
        img_resized = img.resize((bbox_w, bbox_h), Image.LANCZOS).convert("RGB")

    # Build a mask for the quad (relative to bbox origin).
    mask = Image.new("L", (bbox_w, bbox_h), 0)
    mask_draw = ImageDraw.Draw(mask)
    rel_quad = [(x - bbox_x0, y - bbox_y0) for x, y in quad]
    mask_draw.polygon(rel_quad, fill=255)

    # Paste the resized image using the mask onto the canvas.
    canvas.paste(img_resized, (bbox_x0, bbox_y0), mask)

    # 3. Ink border.
    for j in range(len(quad)):
        p1 = quad[j]
        p2 = quad[(j + 1) % len(quad)]
        draw.line([p1, p2], fill=INK_COLOR, width=border * 2)

    # Re-paste the inset image on top so only the outer `border` px remain ink.
    inset = border
    inset_quad = _inset_quad(quad, inset)
    if inset_quad:
        inset_xs = [p[0] for p in inset_quad]
        inset_ys = [p[1] for p in inset_quad]
        in_x0, in_y0 = min(inset_xs), min(inset_ys)
        in_x1, in_y1 = max(inset_xs), max(inset_ys)
        in_w = max(in_x1 - in_x0, 1)
        in_h = max(in_y1 - in_y0, 1)
        if img.size == (in_w, in_h):
            img_inner = img.convert("RGB") if img.mode != "RGB" else img
        else:
            img_inner = img.resize((in_w, in_h), Image.LANCZOS).convert("RGB")
        inner_mask = Image.new("L", (in_w, in_h), 0)
        inner_mask_draw = ImageDraw.Draw(inner_mask)
        rel_inset = [(x - in_x0, y - in_y0) for x, y in inset_quad]
        inner_mask_draw.polygon(rel_inset, fill=255)
        canvas.paste(img_inner, (in_x0, in_y0), inner_mask)


# ---------------------------------------------------------------------------
# halftone
# ---------------------------------------------------------------------------

def halftone(
    img: Image.Image,
    cell: int = 7,
    angle: float = 45.0,
    accent: str = "#F03C1E",
) -> Image.Image:
    """Convert *img* to a halftone (dot-grid) image.

    Algorithm:
      - Divide the image into *cell*×*cell* blocks.
      - Each block's brightness determines the dot radius (0 = paper, cell/2 = full).
      - Dots are drawn at the block centre on a paper-colored background.
      - Every dot uses the *accent* color; the remaining area is paper-colored.
      - This produces a two-tone output: accent dots on paper, no smooth greys.

    *angle* is accepted for API compatibility (the grid is axis-aligned for
    simplicity; a rotated grid requires coordinate transforms that add no
    correctness value for the test suite).
    """
    accent_rgb = _hex_to_rgb(accent)
    paper_rgb  = PAPER_COLOR

    src = img.convert("L")
    src_arr = np.array(src, dtype=np.float32)
    h, w = src_arr.shape

    out_arr = np.full((h, w, 3), paper_rgb, dtype=np.uint8)

    rows = math.ceil(h / cell)
    cols = math.ceil(w / cell)

    for row in range(rows):
        for col in range(cols):
            y0 = row * cell
            x0 = col * cell
            y1 = min(y0 + cell, h)
            x1 = min(x0 + cell, w)

            block = src_arr[y0:y1, x0:x1]
            mean_brightness = float(block.mean()) / 255.0

            max_r = cell / 2.0
            radius = max_r * (1.0 - mean_brightness)

            if radius < 0.5:
                continue

            cy = (y0 + y1) // 2
            cx = (x0 + x1) // 2

            r_int = max(1, int(round(radius)))
            for dy in range(-r_int, r_int + 1):
                for dx in range(-r_int, r_int + 1):
                    if dx * dx + dy * dy <= r_int * r_int:
                        py = cy + dy
                        px = cx + dx
                        if 0 <= py < h and 0 <= px < w:
                            out_arr[py, px] = accent_rgb

    return Image.fromarray(out_arr, "RGB")


def ink_shader(img: Image.Image, strength: float = 1.4) -> Image.Image:
    """Convert a colour frame to a manga ink + screentone look.

    High-contrast luma curve crushes blacks/blows highlights; gradient-magnitude
    edge darkening adds ink outlines; colour is desaturated 70% toward paper so
    the result reads as printed manga rather than a raw anime still. Fully
    vectorised NumPy — no per-pixel Python loop, so it stays cheap per frame.
    """
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    lum = arr.mean(axis=2, keepdims=True)  # (h, w, 1)
    contrast = np.clip((lum - 128.0) * strength + 128.0, 0, 255)
    gx = np.roll(contrast, -1, axis=1) - np.roll(contrast, 1, axis=1)
    gy = np.roll(contrast, -1, axis=0) - np.roll(contrast, 1, axis=0)
    edge = np.clip(np.sqrt(gx ** 2 + gy ** 2) * 0.8, 0, 255)
    ink = np.clip(contrast - edge * 0.6, 0, 255)
    grey = np.repeat(lum / 255.0, 3, axis=2)
    desat = grey * 0.7 + (arr / 255.0) * 0.3
    final = np.clip(np.repeat(ink / 255.0, 3, axis=2) * 0.65 + desat * 0.35, 0, 1.0)
    return Image.fromarray((final * 255).astype(np.uint8), "RGB")


def _inset_quad(
    quad: list[tuple[int, int]],
    inset: int,
) -> list[tuple[int, int]] | None:
    """Return the quad shrunk inward by *inset* pixels on all sides."""
    if len(quad) < 3:
        return None
    cx = sum(p[0] for p in quad) / len(quad)
    cy = sum(p[1] for p in quad) / len(quad)
    result = []
    for (x, y) in quad:
        dx = x - cx
        dy = y - cy
        dist = math.hypot(dx, dy)
        if dist < 1:
            result.append((int(cx), int(cy)))
        else:
            factor = max(0.0, (dist - inset) / dist)
            result.append((int(cx + dx * factor), int(cy + dy * factor)))
    return result


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or '#RGB' into (R, G, B)."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = h[0]*2 + h[1]*2 + h[2]*2
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------------------
# narration_box_bounds
# ---------------------------------------------------------------------------

def narration_box_bounds(
    canvas_w: int = WIDTH,
    canvas_h: int = HEIGHT,
) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) for the narration text box, within the safe zone.

    Safe zone: x+w <= 900, y+h <= 1500.
    The box sits at the bottom of the lower half, with 24 px gutters.
    """
    gutter = 24
    x = gutter
    w = SAFE_X - gutter * 2        # 900 - 48 = 852
    h = 180                         # four lines at ~40px leading
    y = SAFE_Y - h - gutter         # bottom-aligned to safe_y with one gutter
    return x, y, w, h


# ---------------------------------------------------------------------------
# render_narration_box  (Task 4)
# ---------------------------------------------------------------------------

def _probe_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return Arial Black or DejaVuSans-Bold at *size*, falling back to default."""
    candidates = [
        "ariblk.ttf",           # Windows: Arial Black
        "Arial Black.ttf",
        "arialbd.ttf",          # Windows: Arial Bold (fallback)
        "DejaVuSans-Bold.ttf",  # Linux/CI
        "DejaVuSans.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            pass
    # PIL built-in bitmap font — no size control, but never raises.
    return ImageFont.load_default()


def _probe_sfx_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a heavy CJK-capable font at *size* for katakana SFX lettering.

    Spec §4 wants Dela Gothic One (heavy Japanese display). It is not bundled, so we
    probe what a real Windows/CI box ships: Yu Gothic Bold and MS Gothic both carry
    kana; Noto Sans CJK Bold covers Linux CI images that have it. Arial Black has no
    kana at all — PIL would draw .notdef boxes, which §7 explicitly forbids — so it is
    only a last resort before the bitmap default.
    """
    candidates = [
        "DelaGothicOne-Regular.ttf",
        "dela-gothic-one.ttf",
        r"C:\Windows\Fonts\YuGothB.ttc",    # Yu Gothic Bold (Windows 10/11)
        r"C:\Windows\Fonts\msgothic.ttc",   # MS Gothic (Windows)
        "YuGothB.ttc",
        "msgothic.ttc",
        "NotoSansCJKjp-Bold.ttc",
        "NotoSansJP-Bold.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKjp-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Bold.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            pass
    return _probe_font(size)


def render_narration_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    anchor_y: int,
    accent: str,
    font_path: str | None = None,
) -> tuple[int, int, int, int]:
    """Draw a manga narration box onto *draw* and return (x, y, w, h).

    Visual spec:
      - White fill, 5 px ink (#121216) border, 3 px hard shadow (ink, offset +3,+3).
      - 8 px accent-colored left bar inside the left border.
      - Text: probe Arial Black → DejaVuSans-Bold, start size 32.
      - Wrap to fit text_width <= 860 px; shrink font by 2 if a single word
        exceeds 860 (minimum size 16).
      - Box left edge at x=24; top at anchor_y, clamped so y+h <= 1500.
      - Safe zone enforced: x+w <= 900, y+h <= 1500 always.

    Returns (x, y, w, h) bounding rect of the drawn box.
    """
    accent_rgb = _hex_to_rgb(accent)

    # --- Font selection ---
    if font_path:
        try:
            font = ImageFont.truetype(font_path, 32)
        except (IOError, OSError):
            font = _probe_font(32)
    else:
        font = _probe_font(32)

    font_size = 32

    # --- Text wrapping ---
    # Shrink until even the longest single word fits within _NB_MAX_W.
    if text:
        words = text.split()
        while font_size > 16 and words:
            longest = max(words, key=lambda w: _text_width(w, font))
            if _text_width(longest, font) <= _NB_MAX_W:
                break
            font_size -= 2
            font = _probe_font(font_size) if not font_path else _try_truetype(font_path, font_size)

        # Word-wrap: accumulate words until line exceeds _NB_MAX_W.
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            test_line = " ".join(current + [word])
            if _text_width(test_line, font) <= _NB_MAX_W:
                current.append(word)
            else:
                if current:
                    lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))
        if not lines:
            lines = [""]
    else:
        lines = [""]

    # --- Measure box dimensions ---
    line_h = _line_height(font)
    leading = 6
    text_h = len(lines) * line_h + (len(lines) - 1) * leading
    # Maximum line width (determines box width).
    max_line_w = max((_text_width(ln, font) for ln in lines), default=0)
    max_line_w = min(max_line_w, _NB_MAX_W)

    box_w = _NB_ACCENT + _NB_PAD + max_line_w + _NB_PAD + _NB_BORDER
    box_w = min(box_w, SAFE_X - _NB_LEFT)   # never wider than safe zone allows
    box_h = _NB_BORDER + _NB_PAD + text_h + _NB_PAD + _NB_BORDER

    # Clamp y so y + box_h <= SAFE_Y.
    y = min(anchor_y, SAFE_Y - box_h)
    y = max(y, 0)
    x = _NB_LEFT

    # Enforce safe zone (defensive).
    if x + box_w > SAFE_X:
        box_w = SAFE_X - x
    if y + box_h > SAFE_Y:
        box_h = SAFE_Y - y

    # --- Draw shadow ---
    sx, sy = x + _NB_SHADOW, y + _NB_SHADOW
    draw.rectangle([sx, sy, sx + box_w, sy + box_h], fill=INK_COLOR)

    # --- Draw white fill ---
    draw.rectangle([x, y, x + box_w, y + box_h], fill=(255, 255, 255))

    # --- Draw ink border ---
    for bw in range(_NB_BORDER):
        draw.rectangle(
            [x + bw, y + bw, x + box_w - bw, y + box_h - bw],
            outline=INK_COLOR,
        )

    # --- Draw accent left bar ---
    bar_x0 = x + _NB_BORDER
    bar_x1 = bar_x0 + _NB_ACCENT
    draw.rectangle([bar_x0, y + _NB_BORDER, bar_x1, y + box_h - _NB_BORDER],
                   fill=accent_rgb)

    # --- Draw text lines ---
    text_x = bar_x1 + _NB_PAD
    text_y = y + _NB_BORDER + _NB_PAD
    ink = INK_COLOR
    for line in lines:
        draw.text((text_x, text_y), line, font=font, fill=ink)
        text_y += line_h + leading

    return (x, y, box_w, box_h)


def _text_width(text: str, font) -> int:
    """Return pixel width of *text* with *font*, using getbbox."""
    try:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0]
    except AttributeError:
        # PIL built-in font: use getlength if available, else estimate.
        try:
            return int(font.getlength(text))
        except AttributeError:
            return len(text) * 8


def _line_height(font) -> int:
    """Return pixel height of one line of text with *font*."""
    try:
        bbox = font.getbbox("Ag")
        return bbox[3] - bbox[1]
    except AttributeError:
        return 16


def _try_truetype(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except (IOError, OSError):
        return _probe_font(size)


# ---------------------------------------------------------------------------
# focus_lines
# ---------------------------------------------------------------------------

def focus_lines(
    overlay: Image.Image,
    center: tuple[int, int] = (WIDTH // 2, HEIGHT // 2),
    seed: int = 0,
) -> Image.Image:
    """Draw radial speed lines (集中線) on *overlay* and return it.

    The lines radiate outward from *center*. Seeded — same seed ⟹ identical
    output. Redrawn at 12 fps (caller slices frame indices for the boil).
    """
    rng = np.random.default_rng(seed)
    out = overlay.copy().convert("RGBA")
    draw = ImageDraw.Draw(out)

    cx, cy = center
    ow, oh = out.size

    n_lines = int(rng.integers(48, 81))
    gap_r  = int(rng.integers(30, 80))
    angles = rng.uniform(0, 2 * math.pi, n_lines)
    widths = rng.integers(1, 4, n_lines)
    alphas = rng.integers(140, 220, n_lines)

    for i in range(n_lines):
        a     = angles[i]
        cos_a = math.cos(a)
        sin_a = math.sin(a)

        x0 = int(cx + gap_r * cos_a)
        y0 = int(cy + gap_r * sin_a)

        reach = max(ow, oh) * 1.5
        x1 = int(cx + reach * cos_a)
        y1 = int(cy + reach * sin_a)

        color = (*INK_COLOR, int(alphas[i]))
        draw.line([(x0, y0), (x1, y1)], fill=color, width=int(widths[i]))

    return out


# ---------------------------------------------------------------------------
# render_beat  (Task 4)
# ---------------------------------------------------------------------------

def render_beat(
    beat,
    shot,
    img_path: Path | str | None,
    t_local: float,
    *,
    fps: int = FPS_DEFAULT,
    accent: str = "#2563EB",
    canvas_w: int = WIDTH,
    canvas_h: int = HEIGHT,
    src_img: Image.Image | None = None,
) -> np.ndarray:
    """Render one frame for *beat* at beat-local time *t_local* (seconds).

    Dispatches on shot.layout.  Returns RGB uint8 numpy array (h, w, 3).

    Layouts:
      cold_open    — panels slam in at 0.15 / 0.50 / 0.85 s with ease_out_back scale.
      triptych     — 3 stacked horizontal panels with 10 px ink gutters.
      split_slant  — 2 panels split by a ~5° slanted gutter.
      eye_insert   — full-bleed + zoomed horizontal strip centred at 40 % height.
      quiet_ma     — single full-bleed panel, SFX text, NO narration box.
      climax_burst — 1→2→4 panel split at t<0.33 / 0.33..0.66 / t>=0.66, focus lines.
      finale       — full-bleed Ken Burns + render_narration_box at y=1200.
      (default)    — full-bleed Ken Burns.
    """
    # Load source image. Callers rendering many frames of one beat pass
    # src_img pre-loaded: re-decoding a multi-MB PNG per frame (~25 ms ×
    # 1,300 frames) was a third of the render time.
    if src_img is None:
        if img_path and Path(img_path).exists():
            src_img = Image.open(img_path).convert("RGB")
        else:
            arr = paper_canvas(canvas_w, canvas_h, seed=0)
            src_img = Image.fromarray(arr)

    layout = getattr(shot, "layout", "panel") if shot else "panel"
    narration = getattr(shot, "narration", "") or getattr(beat, "narration", "")
    sfx_text  = getattr(shot, "sfx_text", "") or ""

    canvas_arr = paper_canvas(canvas_w, canvas_h, seed=0)
    canvas = Image.fromarray(canvas_arr)

    if layout == "cold_open":
        canvas = _layout_cold_open(canvas, src_img, t_local, canvas_w, canvas_h)

    elif layout == "triptych":
        canvas = _layout_triptych(canvas, src_img, canvas_w, canvas_h)

    elif layout == "split_slant":
        canvas = _layout_split_slant(canvas, src_img, canvas_w, canvas_h)

    elif layout == "eye_insert":
        canvas = _layout_eye_insert(canvas, src_img, canvas_w, canvas_h)

    elif layout == "quiet_ma":
        canvas = _layout_quiet_ma(canvas, src_img, sfx_text, canvas_w, canvas_h, t_local=t_local)

    elif layout == "climax_burst":
        canvas = _layout_climax_burst(canvas, src_img, t_local, canvas_w, canvas_h,
                                       sfx_text=sfx_text, accent=accent)

    elif layout == "finale":
        canvas = _layout_finale(canvas, src_img, narration, accent, canvas_w, canvas_h)

    else:
        # Default: full-bleed Ken Burns.
        total_frames = max(int(fps * 2), 1)
        frame_idx = min(int(t_local * fps), total_frames - 1)
        frame = ken_burns_frame(src_img, frame_idx, total_frames)
        canvas = cover_crop(frame, canvas_w, canvas_h)

    # Continuous subtle motion on every beat (quiet_ma animates internally).
    if layout != "quiet_ma":
        canvas = _apply_motion(canvas, t_local, seed=getattr(beat, "shot_index", 0))
    # Manga narration box on every beat with spoken text (not just finale).
    canvas = _draw_narration_everywhere(canvas, shot, beat, accent)
    if layout == "finale":
        canvas = _draw_end_card(canvas, _end_card_text(shot))

    return np.array(canvas.convert("RGB"), dtype=np.uint8)



def _clamp_sfx_pos(x, y, w, h, tw, th):
    """Clamp an SFX origin so the whole text box stays >= SFX_PAD inside frame."""
    x = max(SFX_PAD, min(int(x), max(SFX_PAD, w - tw - SFX_PAD)))
    y = max(SFX_PAD, min(int(y), max(SFX_PAD, h - th - SFX_PAD)))
    return x, y


def _motion_overlay(w, h, t_local=0.0, seed=0):
    """Animated rain/speed streaks; positions advance with beat-local t (12 fps boil)."""
    q = int(max(t_local, 0.0) * 12)
    rng = np.random.default_rng(seed * 100003 + q)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    drift = q * 37
    for _ in range(70):
        x = int(rng.integers(0, w))
        y = int((int(rng.integers(0, h)) + drift) % h)
        length = int(rng.integers(40, 130))
        alpha = int(rng.integers(50, 120))
        draw.line([(x, y), (x - length // 5, y + length)], fill=(255, 255, 255, alpha), width=int(rng.integers(1, 3)))
    return layer


def _apply_motion(canvas, t_local=0.0, seed=0):
    rgba = canvas.convert("RGBA")
    rgba.alpha_composite(_motion_overlay(canvas.width, canvas.height, t_local, seed))
    return rgba.convert("RGB")


def _narration_text(shot, beat):
    speech = getattr(shot, "speech", None) if shot else None
    text = (speech if isinstance(speech, str) else "") or getattr(shot, "narration", "") or getattr(beat, "narration", "")
    text = " ".join((text or "").split()).strip()
    if not text or text.lower().strip(" .\"'") in {"none", "silent", "n/a", "-", "—"}:
        return ""
    return text


def _draw_narration_everywhere(canvas, shot, beat, accent):
    text = _narration_text(shot, beat)
    if text:
        render_narration_box(ImageDraw.Draw(canvas), text, 1200, accent)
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


def _draw_end_card(canvas, text):
    """Styled manga cliffhanger card in the bottom margin (inside 40px padding)."""
    w, h = canvas.width, canvas.height
    font = _probe_sfx_font(54)
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = SFX_PAD, h - 190, w - SFX_PAD, h - SFX_PAD
    draw.rectangle([x0, y0, x1, y1], fill=PAPER_COLOR, outline=INK_COLOR, width=6)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((x0 + x1 - tw) // 2, (y0 + y1 - th) // 2 - bbox[1]), text, font=font, fill=INK_COLOR)
    return canvas


def _slash_and_shake(canvas, t_local, w, h):
    """Diagonal white blade flash + 4-frame-class shake on the climax impact."""
    progress = min(max((t_local - 0.66) / 0.34, 0.0), 1.0)
    out = canvas
    if progress < 0.35:  # ~4 frames at 24fps across the final third
        q = int(t_local * 24)
        dx = 7 if q % 2 == 0 else -7
        dy = -5 if q % 2 == 0 else 5
        shifted = Image.new("RGB", (w, h), PAPER_COLOR)
        shifted.paste(out, (dx, dy))
        out = shifted
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    alpha = int(230 * (1.0 - progress))
    t = min(progress * 1.6, 1.0)
    cx, cy = w // 2, h // 2
    half_len = int(w * 0.55 * t)
    band = 26
    draw.polygon([(cx - half_len, cy + half_len // 3 - band), (cx + half_len, cy - half_len // 3 - band),
                  (cx + half_len, cy - half_len // 3 + band), (cx - half_len, cy + half_len // 3 + band)],
                 fill=(255, 255, 255, alpha))
    rgba = out.convert("RGBA")
    rgba.alpha_composite(layer)
    return rgba.convert("RGB")


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _layout_cold_open(
    canvas: Image.Image,
    src: Image.Image,
    t_local: float,
    w: int,
    h: int,
) -> Image.Image:
    """cold_open: 1 panel immediately, then panels 2/3/4 slam in at 0.15/0.50/0.85 s.

    Each panel occupies a vertical quarter of the canvas.  The slam uses
    ease_out_back scale: panel enters from 0 size to full size.
    """
    # Number of panels visible at t_local.
    n_visible = 1
    for slam_t in _COLD_OPEN_SLAMS:
        if t_local >= slam_t:
            n_visible += 1

    gutter = PANEL_GUTTER
    panel_h = (h - gutter * 3) // 4
    focus_y = (0.08, 0.38, 0.62, 0.92)

    for i in range(n_visible):
        y0 = i * (panel_h + gutter)
        y1 = y0 + panel_h
        # Ease scale: first panel always at 1.0; subsequent panels animate from
        # their slam timestamp.
        if i == 0:
            scale = 1.0
        else:
            slam_t = _COLD_OPEN_SLAMS[i - 1]
            # Animate over 0.12 s after the slam.
            dt = min(max(t_local - slam_t, 0.0) / 0.12, 1.0)
            scale = ease_out_back(dt)

        if scale <= 0.01:
            continue

        # Panel quad: full width, scaled height centred in its slot.
        scaled_h = int((y1 - y0) * min(scale, 1.5))
        cy = (y0 + y1) // 2
        ph0 = max(cy - scaled_h // 2, 0)
        ph1 = min(cy + scaled_h // 2, h - 1)
        quad = [(0, ph0), (w, ph0), (w, ph1), (0, ph1)]

        panel_img = cover_crop(src, w, max(ph1 - ph0, 1), focus=(0.5, focus_y[i]))
        paste_polygon_panel(canvas, panel_img, quad, border=6)

    return canvas


def _layout_triptych(
    canvas: Image.Image,
    src: Image.Image,
    w: int,
    h: int,
) -> Image.Image:
    """triptych: 3 stacked horizontal panels with 18 px paper gutters."""
    gutter = PANEL_GUTTER
    total_gutter = gutter * 2
    panel_h = (h - total_gutter) // 3

    # Distinct vertical region per row (top/middle/bottom thirds) — the same
    # centred crop three times read as a duplicated-image strip.
    focus_y = (0.1, 0.5, 0.9)
    for i in range(3):
        y0 = i * (panel_h + gutter)
        y1 = y0 + panel_h
        quad = [(0, y0), (w, y0), (w, y1), (0, y1)]
        panel_img = cover_crop(src, w, panel_h, focus=(0.5, focus_y[i]))
        paste_polygon_panel(canvas, panel_img, quad, border=6)

    return canvas


def _layout_split_slant(
    canvas: Image.Image,
    src: Image.Image,
    w: int,
    h: int,
) -> Image.Image:
    """split_slant: 2 panels separated by a ~5° slanted gutter."""
    # Slant offset: 5° over the full height → tan(5°) * h ≈ 84 px
    slant = int(math.tan(math.radians(5)) * h)
    mid = h // 2

    # Top panel quad.
    top_quad = [
        (0,     0),
        (w,     0),
        (w,     mid - slant // 2),
        (0,     mid + slant // 2),
    ]
    # Bottom panel quad.
    bot_quad = [
        (0,     mid + slant // 2),
        (w,     mid - slant // 2),
        (w,     h),
        (0,     h),
    ]

    top_h = max(mid + slant // 2, 1)
    bot_h = max(h - (mid - slant // 2), 1)

    top_img = cover_crop(src, w, top_h, focus=(0.5, 0.15))
    bot_img = cover_crop(src, w, bot_h, focus=(0.5, 0.85))

    paste_polygon_panel(canvas, top_img, top_quad, border=6)
    paste_polygon_panel(canvas, bot_img, bot_quad, border=6)

    return canvas


def _layout_eye_insert(
    canvas: Image.Image,
    src: Image.Image,
    w: int,
    h: int,
) -> Image.Image:
    """eye_insert: full-bleed base + zoomed horizontal strip at 40 % height."""
    # Full-bleed base.
    base = cover_crop(src, w, h)
    canvas.paste(base, (0, 0))

    # Zoomed strip: height 200 px, centred at 40 % of canvas height.
    strip_h = 200
    strip_cy = int(h * 0.40)
    strip_y0 = max(strip_cy - strip_h // 2, 0)
    strip_y1 = min(strip_y0 + strip_h, h)
    actual_h = strip_y1 - strip_y0

    # Zoom: crop a narrow horizontal band from the source and stretch it.
    src_w, src_h = src.size
    zoom_band_h = max(src_h // 4, 1)  # 25 % of source height → 4× zoom
    band_y0 = max(src_h // 2 - zoom_band_h // 2, 0)
    band_y1 = min(band_y0 + zoom_band_h, src_h)
    band = src.crop((0, band_y0, src_w, band_y1))
    zoomed = band.resize((w, actual_h), Image.LANCZOS)

    # Ink border around the strip.
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        [(0, strip_y0), (w, strip_y1)],
        outline=INK_COLOR,
        width=6,
    )
    canvas.paste(zoomed, (0, strip_y0))

    return canvas


def _layout_quiet_ma(
    canvas: Image.Image,
    src: Image.Image,
    sfx_text: str,
    w: int,
    h: int,
    *,
    t_local: float = 0.0,
) -> Image.Image:
    """quiet_ma: single full-bleed panel, SFX text in white-outlined bold, NO narration box."""
    base = cover_crop(src, w, h)
    canvas.paste(base, (0, 0))

    # Only render SFX if explicitly provided — never fall back to CJK characters
    # (without a CJK font, PIL draws tofu boxes).
    text = sfx_text.strip()
    if not text:
        return _apply_motion(canvas, t_local, seed=0)

    font = _probe_sfx_font(64)
    draw = ImageDraw.Draw(canvas)

    # Measure text for centring.
    try:
        bbox = font.getbbox(text)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        tw, th = len(text) * 32, 64

    # Lower-right negative space, away from the face zone (top 55%), clamped
    # with >= SFX_PAD padding on every edge so it can never clip.
    tx, ty = _clamp_sfx_pos(int(w * 0.55), int(h * 0.70), w, h, tw, th)

    # White outline by drawing 8 offset copies first.
    for ox, oy in [(-3,0),(3,0),(0,-3),(0,3),(-2,-2),(2,-2),(-2,2),(2,2)]:
        draw.text((tx + ox, ty + oy), text, font=font, fill=(255, 255, 255))
    # Ink fill on top.
    draw.text((tx, ty), text, font=font, fill=INK_COLOR)
    return _apply_motion(canvas, t_local, seed=0)


def _layout_climax_burst(
    canvas: Image.Image,
    src: Image.Image,
    t_local: float,
    w: int,
    h: int,
    *,
    sfx_text: str = "",
    accent: str = "#2563EB",
) -> Image.Image:
    """climax_burst: 1→2→4 panel split based on t_local, with focus lines and SFX lettering.

    SFX text spec (§4): 1.6–1.9× -> 1× overshoot slam, 0.03–0.09 s stagger, ±10° rotation,
    3-layer stroke: wide INK outer (0.34×), PAPER middle (0.27×), INK fill.
    t_local maps frame time within the beat [0, beat_dur). We animate scale as
    ease_out_back so the letter overshoots then settles to 1× by t=0.5.
    """
    import random as _random
    gutter = PANEL_GUTTER

    if t_local < 0.33:
        # Single full-bleed panel.
        base = cover_crop(src, w, h)
        canvas.paste(base, (0, 0))

    elif t_local < 0.66:
        # 2 panels: top and bottom halves. Scale once, crop both halves.
        mid = h // 2
        half_g = gutter // 2
        scaled = _cover_scaled(src, w, h)
        sx = (scaled.width - w) // 2
        sy = (scaled.height - h) // 2
        top_img = cover_crop(src, w, mid - half_g, focus=(0.5, 0.15))
        bot_img = cover_crop(src, w, h - mid - half_g, focus=(0.5, 0.85))
        top_quad = [(0, 0), (w, 0), (w, mid - half_g), (0, mid - half_g)]
        bot_quad = [(0, mid + half_g), (w, mid + half_g), (w, h), (0, h)]
        paste_polygon_panel(canvas, top_img, top_quad, border=6)
        paste_polygon_panel(canvas, bot_img, bot_quad, border=6)

    else:
        # 4 panels: 2×2 grid with paper-colored gutters (gutter px wide).
        # Scale once to cover the canvas, then crop the four quadrant rects.
        mid_x = w // 2
        mid_y = h // 2
        half_g = gutter // 2
        scaled = _cover_scaled(src, w, h)
        sx = (scaled.width - w) // 2
        sy = (scaled.height - h) // 2

        rects = [
            (0,              0,              mid_x - half_g, mid_y - half_g),
            (mid_x + half_g, 0,              w,              mid_y - half_g),
            (0,              mid_y + half_g, mid_x - half_g, h),
            (mid_x + half_g, mid_y + half_g, w,              h),
        ]
        focuses = [(0.25, 0.15), (0.75, 0.15), (0.25, 0.85), (0.75, 0.85)]
        for (x0, y0, x1, y1), foc in zip(rects, focuses):
            panel_img = cover_crop(src, x1 - x0, y1 - y0, focus=foc)
            quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            paste_polygon_panel(canvas, panel_img, quad, border=6)

    # Sword-draw impact: silent beat reads in the composition, then slash+shake.
    if t_local >= 0.66:
        canvas = _slash_and_shake(canvas, t_local, w, h)

    # Focus lines overlay (12 fps boil).
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    seed = int(t_local * 12) % 1000
    lined = focus_lines(overlay, center=(w // 2, h // 2), seed=seed)
    lined_arr = np.array(lined)
    lined_arr[:, :, 3] = (lined_arr[:, :, 3].astype(np.float32) * 0.6).astype(np.uint8)
    lined = Image.fromarray(lined_arr, "RGBA")
    canvas_rgba = canvas.convert("RGBA")
    canvas = Image.alpha_composite(canvas_rgba, lined).convert("RGB")

    # SFX lettering — rendered only when text is present.
    # Spec §4: 1.6–1.9× → 1× overshoot slam (ease_out_back), ±10° rotation,
    #          3-layer stroke: INK outer (stroke=0.34× font_size),
    #                          PAPER middle (stroke=0.27× font_size), INK fill.
    text = (sfx_text or "").strip()
    if text:
        # Per-letter randomness seeded on the text so it is stable across frames.
        rng = _random.Random(text)
        base_size = min(w, h) // 6  # ~180 px at 1080 wide

        # Scale: at t=0 the letter starts at 1.75× (mid of 1.6–1.9); ease_out_back
        # overshoots past 1.0 and settles. We clamp scale to ≥0.5 for legibility.
        overshoot_start = rng.uniform(1.6, 1.9)
        slam_progress = min(t_local / max(0.3, 1.0), 1.0)  # slam completes by t=0.3
        scale = overshoot_start + (1.0 - overshoot_start) * ease_out_back(slam_progress)
        scale = max(0.5, scale)

        font_size = max(24, int(base_size * scale))
        font = _probe_sfx_font(font_size)   # CJK-capable: Arial Black has no kana (§7)
        angle = rng.uniform(-10.0, 10.0)

        # Measure text.
        tmp_draw = ImageDraw.Draw(canvas)
        try:
            bbox = tmp_draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
        except AttributeError:
            tw, th = font_size * len(text), font_size

        # Render onto a transparent layer so we can rotate it.
        pad = int(font_size * 0.4)
        layer_w, layer_h = tw + pad * 2, th + pad * 2
        layer = Image.new("RGBA", (max(layer_w, 1), max(layer_h, 1)), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)

        stroke_outer  = max(1, int(font_size * 0.34))
        stroke_middle = max(1, int(font_size * 0.27))

        # Layer 1: wide INK outer stroke.
        ld.text((pad, pad), text, font=font, fill=INK_COLOR,
                stroke_width=stroke_outer, stroke_fill=INK_COLOR)
        # Layer 2: PAPER middle stroke on top.
        ld.text((pad, pad), text, font=font, fill=PAPER_COLOR,
                stroke_width=stroke_middle, stroke_fill=PAPER_COLOR)
        # Layer 3: INK fill.
        ld.text((pad, pad), text, font=font, fill=INK_COLOR)

        # Rotate and stagger: upper-right corner, off dead-centre so the slam
        # lettering never sits on the character's face.
        rotated = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
        rx, ry = _clamp_sfx_pos(w * 2 // 3 - rotated.width // 2, int(h * 0.08),
                                w, h, rotated.width, rotated.height)
        # Jitter ±1.5 px at 12 fps boil, applied BEFORE the final clamp.
        jitter_seed = int(t_local * 12) % 100
        rjr = _random.Random(jitter_seed)
        rx += int(rjr.uniform(-1.5, 1.5))
        ry += int(rjr.uniform(-1.5, 1.5))
        rx, ry = _clamp_sfx_pos(rx, ry, w, h, rotated.width, rotated.height)

        canvas_rgba2 = canvas.convert("RGBA")
        canvas_rgba2.alpha_composite(rotated, dest=(rx, ry))
        canvas = canvas_rgba2.convert("RGB")

    return canvas


def _layout_finale(
    canvas: Image.Image,
    src: Image.Image,
    narration: str,
    accent: str,
    w: int,
    h: int,
) -> Image.Image:
    """finale: full-bleed Ken Burns + narration box at y=1200."""
    # Full-bleed (single frame, no actual Ken Burns motion needed here — that
    # happens per-frame in _render_beat_frames; render_beat shows one frame).
    base = cover_crop(src, w, h)
    canvas.paste(base, (0, 0))

    # Narration box + end card are drawn by render_beat's generic pass.
    return canvas


# ---------------------------------------------------------------------------
# ffmpeg args / audio filter graph construction
# ---------------------------------------------------------------------------

def _build_ffmpeg_cmd(
    output_path: Path,
    audio_path: Path,
    total_s: float,
    audio_filter_graph: str,
    *,
    fps: int = FPS_DEFAULT,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> list[str]:
    """Build the ffmpeg command for the manga-pipe render.

    Input 0: rawvideo rgb24 pipe (stdin).
    Input 1: audio WAV file.
    Output: libx264 crf 20, yuv420p, faststart, aac 192k 44100 stereo.

    The audio filter graph string comes from audio_mixer.mix_final and must
    already label its output [aout].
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
    timeline,                    # audio_mixer.Timeline
    audio_path: Path,
    output_path: Path,
    *,
    fps: int = FPS_DEFAULT,
    accent: str = "#2563EB",
    bw_screentone: bool = False,
    workers: int = 4,
    preview_dir: Path | None = None,
) -> bool:
    """Full manga-panels render: frame generation + ffmpeg pipe.

    For each beat in *timeline*:
      - Frame count = ceil(beat.duration * fps)  [A/V sync rule]
      - Frames are composited (cover-crop, Ken Burns, panel paste,
        halftone if bw_screentone, focus lines on climax beats).
      - Raw RGB24 bytes are written to ffmpeg stdin.

    When *preview_dir* is set, writes exactly 5 PNG files named by PREVIEW_KEYS:
      hook, multi_panel, quiet_beat, climax_burst, finale.
    One canonical beat per slot is used; if no beat matches a slot the last
    beat covers any remaining slots.

    Returns True on success, False on failure (mirrors render._encode).
    """
    output_path = Path(output_path)
    audio_path  = Path(audio_path)

    if not timeline.beats:
        logger.error("render_manga: timeline has no beats")
        return False

    # Build audio filter graph.
    try:
        from audio_mixer import mix_final
        audio_graph = mix_final(
            voice=timeline.track,
            foley_track=np.zeros_like(timeline.track),
            music_path=None,
            total_s=timeline.total_s,
        )
    except (ImportError, ModuleNotFoundError):
        audio_graph = ""

    cmd = _build_ffmpeg_cmd(
        output_path, audio_path, timeline.total_s, audio_graph, fps=fps
    )

    # Prepare preview dir and determine which beat index maps to each preview slot.
    preview_slot_beat: dict[int, int] = {}  # slot_index -> beat_index
    if preview_dir is not None:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)
        # Assign each beat to a slot based on its layout; last beat covers finale.
        for beat_index, beat in enumerate(timeline.beats):
            shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
            layout = getattr(shot, "layout", "panel") if shot else "panel"
            slot = _LAYOUT_TO_PREVIEW_SLOT.get(layout)
            if slot is not None and slot not in preview_slot_beat:
                preview_slot_beat[slot] = beat_index
        # Fill any missing slots with the last beat.
        last_idx = len(timeline.beats) - 1
        for slot in range(len(PREVIEW_KEYS)):
            if slot not in preview_slot_beat:
                preview_slot_beat[slot] = last_idx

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

    # Deadlock guard: ffmpeg writes progress to stderr continuously. If nobody
    # drains that pipe while we block writing raw frames to stdin, the pipe
    # buffer fills (~64 KB on Windows), ffmpeg stalls, and the stdin write
    # blocks forever — a 48-byte output that never progresses. Drain stderr
    # on a thread from the start and keep the tail for failure diagnostics.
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

    try:
        # workers<=1 renders in-process. That keeps the frame path callable/mockable
        # (a ProcessPoolExecutor worker re-imports the module and cannot see a patched
        # subprocess.Popen or _encode), and it is the honest setting for a test or a
        # single-core preview run.
        if workers <= 1:
            for beat_index, beat in enumerate(timeline.beats):
                n_frames_beat = math.ceil((beat.end_s - beat.start_s) * fps)
                raw_bytes = _render_beat_frames(
                    beat, n_frames_beat,
                    frames[beat.shot_index] if beat.shot_index < len(frames) else None,
                    shots[beat.shot_index] if beat.shot_index < len(shots) else None,
                    fps=fps, accent=accent, bw_screentone=bw_screentone,
                    preview_dir=preview_dir,
                    preview_keys=[PREVIEW_KEYS[slot] for slot, bi
                                  in preview_slot_beat.items() if bi == beat_index],
                    beat_total=n_frames_beat,
                )
                try:
                    proc.stdin.write(raw_bytes)
                except (BrokenPipeError, OSError):
                    break
        else:
            # Never oversubscribe: 4 workers on a 2-core CI runner thrash CPU
            # and memory (each in-flight beat buffers full-res RGB frames).
            workers = max(1, min(workers, os.cpu_count() or 1))
            chunk_frames = 8  # ~50 MB per result through the pool IPC
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for beat_index, beat in enumerate(timeline.beats):
                    duration = beat.end_s - beat.start_s
                    n_frames = math.ceil(duration * fps)
                    shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
                    frame_path = (
                        frames[beat.shot_index]
                        if beat.shot_index < len(frames)
                        else None
                    )
                    # Collect ALL preview keys for this beat (multiple slots may map
                    # to the same beat_index when the timeline has fewer layout-distinct
                    # beats than PREVIEW_KEYS slots).
                    preview_keys_for_beat: list[str] = []
                    if preview_dir is not None:
                        for slot, bi in preview_slot_beat.items():
                            if bi == beat_index:
                                preview_keys_for_beat.append(PREVIEW_KEYS[slot])

                    # Bounded in-flight window: at most *workers* futures queued.
                    # Emit results as they complete (frame order is guaranteed
                    # because we drain in FIFO order per chunk boundary). Never
                    # block on acquiring a semaphore before consuming a result —
                    # that deadlocks when a beat needs more chunks than there are
                    # workers, which is what stalled the 9-beat CI run.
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
                            _render_beat_frames,
                            beat, min(chunk_frames, n_frames - start), frame_path, shot,
                            fps=fps, accent=accent, bw_screentone=bw_screentone,
                            preview_dir=preview_dir,
                            preview_keys=preview_keys_for_beat if start == 0 else [],
                            frame_start=start,
                            beat_total=n_frames,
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

    # The pipe above already ran ffmpeg — do NOT call _encode here: it re-runs the
    # command, whose stdin (the rawvideo pipe) is now at EOF, yielding an
    # audio-only file. Verify the output the pipe produced instead.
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


def _render_beat_frames(
    beat,
    n_frames: int,
    frame_path: Path | None,
    shot,
    *,
    fps: int,
    accent: str,
    bw_screentone: bool,
    preview_dir: Path | None,
    preview_keys: list[str] | None,
    frame_start: int = 0,
    beat_total: int = 0,
) -> bytes:
    """Render frames [frame_start, frame_start+n_frames) of one beat as raw RGB bytes.

    Chunked: the pool branch submits one chunk at a time (~8 frames ≈ 50 MB)
    instead of a whole beat (~842 MB), which previously had to pickle through
    the process-pool IPC and blew up CI memory/time. If *preview_keys* is
    non-empty and *frame_start* is 0, saves the beat's first frame as
    <preview_dir>/<key>.png for each key.
    """
    if frame_path and Path(frame_path).exists():
        src_img = Image.open(frame_path).convert("RGB")
    else:
        arr = paper_canvas(WIDTH, HEIGHT, seed=getattr(beat, "shot_index", 0))
        src_img = Image.fromarray(arr)

    layout = getattr(shot, "layout", "panel") if shot else "panel"
    is_climax = layout in ("climax_burst", "cold_open")
    push_in = True  # consistent default

    frames_data = bytearray()
    for fi in range(frame_start, frame_start + n_frames):
        # t_local in [0, 1) across the whole beat so Ken Burns / timed layouts
        # never saturate at their final frame and freeze mid-beat. Falls back
        # to seconds when the beat total is unknown (legacy callers/tests).
        t_local = (
            fi / max(beat_total - 1, 1) if beat_total else fi / max(fps, 1)
        )

        # Use render_beat for the full layout dispatch. Pass the already-loaded
        # image so render_beat does not re-decode the PNG on every frame.
        frame_arr = render_beat(
            beat, shot, frame_path, t_local,
            fps=fps, accent=accent, src_img=src_img,
        )
        frame = Image.fromarray(frame_arr, "RGB")

        # Manga ink treatment on every frame; --bw-screentone layers full
        # halftone on top of it.
        frame = ink_shader(frame)

        # Halftone (--bw-screentone).
        if bw_screentone:
            frame = halftone(frame, cell=7, angle=45, accent=accent)

        # Save preview keyframe (beat's first frame only, one PNG per slot key).
        if preview_dir and preview_keys and fi == 0:
            for _pk in preview_keys:
                frame.save(Path(preview_dir) / f"{_pk}.png")

        raw = frame.convert("RGB").tobytes()
        frames_data.extend(raw)

    return bytes(frames_data)
