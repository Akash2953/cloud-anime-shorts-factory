"""The hard pre-render gate: no panel renders without a real, distinct image.

Every frame in the run must exist on disk, be large enough to be a real render,
decode as an image, be portrait, carry actual ink variation, and — within one
multi-panel beat — be distinct from its sibling panels. Anything else is a gap
string; `assert_frames_valid` turns gaps into a refusal, so a missing climax
frame fails the run loudly instead of rendering as a dashed-empty page.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MIN_BYTES = 50 * 1024        # a real 9:16 panel render is never this small
MIN_LUMA_STDDEV = 15.0       # a blank/cream page has ~0 variation


def _luma_stddev(image: Image.Image) -> float:
    luma = np.asarray(image.convert("L"), dtype=np.float64)
    return float(luma.std())


def validate_frames(frames: list[Path], beats: list[tuple[int, int]] | None = None) -> list[str]:
    """Gap strings for every invalid frame; empty means every panel is real.

    `beats[i] = (shot_index, panel_index)` says which beat each frame belongs
    to, so two byte-identical frames inside one multi-panel beat (a clone) are
    reported. Without `beats`, distinctness is checked across the whole run's
    sibling positions only when positions are given.
    """
    gaps: list[str] = []
    hashes: dict[str, int] = {}
    for position, path in enumerate(frames):
        label = f"panel {position}"
        if beats and position < len(beats):
            label = f"shot {beats[position][0]} panel {beats[position][1]}"
        if path is None or not Path(path).exists():
            gaps.append(f"{label}: missing frame ({path})")
            continue
        size = Path(path).stat().st_size
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                stddev = _luma_stddev(image)
        except Exception as exc:
            gaps.append(f"{label}: frame does not decode as an image ({exc})")
            continue
        if width >= height:
            gaps.append(f"{label}: frame is {width}x{height}, not portrait")
        if stddev < MIN_LUMA_STDDEV:
            gaps.append(f"{label}: blank frame (luma stddev {stddev:.1f} < "
                        f"{MIN_LUMA_STDDEV}) — no ink on the page")
        if size < MIN_BYTES:
            gaps.append(f"{label}: frame is only {size} bytes (under {MIN_BYTES}) — "
                        "not a real render")
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        hashes.setdefault(digest, position)
        if beats and digest in hashes and hashes[digest] != position:
            other = hashes[digest]
            if other < len(beats) and beats[other][0] == beats[position][0]:
                gaps.append(f"{label}: identical image to shot {beats[other][0]} "
                            f"panel {beats[other][1]} — cloned panel")
    return gaps


def assert_frames_valid(frames: list[Path], beats: list[tuple[int, int]] | None = None) -> None:
    """Refuse to render when any panel lacks a real, distinct image."""
    gaps = validate_frames(frames, beats=beats)
    if gaps:
        logger.error("Pre-render gate refused %d panel(s): %s", len(gaps), "; ".join(gaps))
        raise RuntimeError(
            "refusing to render — panel image(s) failed the pre-render gate: "
            + "; ".join(gaps))
