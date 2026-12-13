"""Clean ink panels for the manga renderer.

Generated art already arrives as high-contrast black ink on warm paper (the image
prompt asks for clean ink linework, white highlights and subtle shading only).
This module does exactly one thing: cover-crop/resize each panel to its DISPLAY
size and composite it unchanged. There is deliberately NO global halftone/dither
filter and NO red-key spot-colour remapping here — both turned clean linework
into muddy static and red smears, and neither is needed when the prompt produces
ink art directly. The single spot accent lives on UI lettering (chapter header,
speaker pills, Katakana SFX, end-card bar), never as an image filter.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

PAPER = (244, 240, 230)   # #F4F0E6 — warm manga paper (canvas/gutters)
INK = (20, 20, 24)        # #141418
ACCENT = (240, 60, 30)    # #F03C1E — UI lettering only, never an image filter

_CACHE: dict[tuple, Image.Image] = {}


def _cover_resize(img: Image.Image, w: int, h: int) -> Image.Image:
    src_w, src_h = img.size
    if (src_w, src_h) == (w, h):
        return img.convert("RGB")
    scale = max(w / src_w, h / src_h)
    scaled = img.convert("RGB").resize(
        (math.ceil(src_w * scale), math.ceil(src_h * scale)), Image.LANCZOS)
    left = (scaled.width - w) // 2
    top = (scaled.height - h) // 2
    return scaled.crop((left, top, left + w, top + h))


def clean_panel(img: Image.Image, display_w: int, display_h: int, *,
                cache_key: tuple | None = None) -> Image.Image:
    """Cover-crop *img* to display size and return it unchanged (clean ink art).

    No tone quantisation, no dot screen, no colour remapping: what the generator
    drew is what the panel shows. Cached per (content key, display size).
    """
    key = (cache_key, display_w, display_h) if cache_key else None
    if key is not None and key in _CACHE:
        return _CACHE[key].copy()
    result = _cover_resize(img, display_w, display_h)
    if key is not None and len(_CACHE) < 64:
        _CACHE[key] = result.copy()
    return result
