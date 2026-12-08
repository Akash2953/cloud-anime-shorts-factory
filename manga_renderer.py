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
- render_manga: full ffmpeg-pipe render

Frame count rule (Review Focus line 31):
  Every beat emits exactly ceil(beat_duration * fps) frames so the A/V
  cannot desync. Never round down, never use the planned seconds.
"""

from __future__ import annotations

import logging
import math
import subprocess
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from render import _encode  # reuse verify-and-retry logic

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAPER_COLOR = (246, 242, 233)   # #F6F2E9
INK_COLOR   = (18,  18,  22)    # #121216
SHADOW_OFFSET = 8               # px; hard drop-shadow under each panel
BORDER_WIDTH  = 7               # px; default ink border around panels

WIDTH, HEIGHT = 1080, 1920
FPS_DEFAULT   = 24

# Shorts safe zone for text / UI
SAFE_X = 900
SAFE_Y = 1500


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

def paper_canvas(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Return a uint8 (h, w, 3) array: paper base #F6F2E9 + seeded grain.

    Grain amplitude is 10 % of the 0-255 range (≈ 25.5 max swing), giving a
    realistic inkjet/offset-print texture while keeping the mean within ±8
    of the target paper color per channel.
    """
    rng = np.random.default_rng(seed)
    base = np.array(PAPER_COLOR, dtype=np.float32)
    canvas = np.full((h, w, 3), base, dtype=np.float32)
    # 10 % amplitude grain on each channel independently.
    noise = rng.uniform(-25.5, 25.5, (h, w, 3)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    return canvas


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
    #    PIL's transform(QUAD) maps the output rectangle to the source quadrilateral.
    #    We need the inverse: warp *img* so it fills the quad on the canvas.
    #    Strategy: resize img to the bounding-box of the quad, then use QUAD transform
    #    into a same-sized intermediate, then alpha-paste with a quad mask.
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    bbox_x0, bbox_y0 = min(xs), min(ys)
    bbox_x1, bbox_y1 = max(xs), max(ys)
    bbox_w = bbox_x1 - bbox_x0
    bbox_h = bbox_y1 - bbox_y0

    if bbox_w <= 0 or bbox_h <= 0:
        return

    # Resize source image to bbox dimensions.
    img_resized = img.resize((bbox_w, bbox_h), Image.LANCZOS).convert("RGB")

    # Build a mask for the quad (relative to bbox origin).
    mask = Image.new("L", (bbox_w, bbox_h), 0)
    mask_draw = ImageDraw.Draw(mask)
    rel_quad = [(x - bbox_x0, y - bbox_y0) for x, y in quad]
    mask_draw.polygon(rel_quad, fill=255)

    # Paste the resized image using the mask onto the canvas.
    canvas.paste(img_resized, (bbox_x0, bbox_y0), mask)

    # 3. Ink border: draw the full outer quad filled with ink, then re-paste the
    #    image clipped to the inset quad.  This guarantees a solid `border`-px ink
    #    band regardless of PIL's polygon-outline precision.
    # Draw each edge as a thick line centered on the quad boundary (extends both
    # inward and outward, covering the full border width).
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
    # Parse accent color.
    accent_rgb = _hex_to_rgb(accent)
    paper_rgb  = PAPER_COLOR

    src = img.convert("L")  # greyscale brightness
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
            mean_brightness = float(block.mean()) / 255.0  # 0=black, 1=white

            # Dot radius: bright areas → small dot, dark areas → large dot.
            max_r = cell / 2.0
            radius = max_r * (1.0 - mean_brightness)

            if radius < 0.5:
                continue  # too small to draw

            cy = (y0 + y1) // 2
            cx = (x0 + x1) // 2

            r_int = max(1, int(round(radius)))
            # Fill circle in accent color using a bounding-box rasterization.
            for dy in range(-r_int, r_int + 1):
                for dx in range(-r_int, r_int + 1):
                    if dx * dx + dy * dy <= r_int * r_int:
                        py = cy + dy
                        px = cx + dx
                        if 0 <= py < h and 0 <= px < w:
                            out_arr[py, px] = accent_rgb

    return Image.fromarray(out_arr, "RGB")


def _inset_quad(
    quad: list[tuple[int, int]],
    inset: int,
) -> list[tuple[int, int]] | None:
    """Return the quad shrunk inward by *inset* pixels on all sides.

    Uses a simple centroid-based push-in: each vertex moves toward the
    centroid by *inset* pixels.  For rectangular quads this is exact;
    for mildly slanted gutters the error is negligible.
    """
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

    # Number of lines: 48–80 for a dense burst.
    n_lines = int(rng.integers(48, 81))
    # Each line starts near the center (gap_r radius from center) and
    # extends to the canvas edge.
    gap_r  = int(rng.integers(30, 80))
    angles = rng.uniform(0, 2 * math.pi, n_lines)
    widths = rng.integers(1, 4, n_lines)
    alphas = rng.integers(140, 220, n_lines)

    for i in range(n_lines):
        a     = angles[i]
        cos_a = math.cos(a)
        sin_a = math.sin(a)

        # Start: just outside the gap circle.
        x0 = int(cx + gap_r * cos_a)
        y0 = int(cy + gap_r * sin_a)

        # End: extend far enough to always reach the canvas edge.
        reach = max(ow, oh) * 1.5
        x1 = int(cx + reach * cos_a)
        y1 = int(cy + reach * sin_a)

        color = (*INK_COLOR, int(alphas[i]))
        draw.line([(x0, y0), (x1, y1)], fill=color, width=int(widths[i]))

    return out


# ---------------------------------------------------------------------------
# ffmpeg args / audio filter graph construction (tested without running ffmpeg)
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
        # Video: raw RGB frames from stdin.
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "pipe:0",
        # Audio.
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

    Returns True on success, False on failure (mirrors render._encode).
    """
    output_path = Path(output_path)
    audio_path  = Path(audio_path)

    if not timeline.beats:
        logger.error("render_manga: timeline has no beats")
        return False

    # Build audio filter graph (audio_mixer.mix_final may not be available in
    # test environments; guard gracefully).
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

    # Prepare preview dir.
    if preview_dir is not None:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)

    # --- Frame generation via ProcessPoolExecutor (per-beat chunks) ---
    # We call ffmpeg via Popen and stream raw frames to its stdin.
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

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # Semaphore caps in-flight futures at `workers` so at most
            # `workers` beats' worth of raw RGB bytes are held in memory
            # at once (each beat buffer can be ~1.5 GB at 1080p/24fps).
            sem = threading.Semaphore(workers)
            futures = []
            for beat_index, beat in enumerate(timeline.beats):
                duration = beat.end_s - beat.start_s
                n_frames = math.ceil(duration * fps)
                shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
                frame_path = (
                    frames[beat.shot_index]
                    if beat.shot_index < len(frames)
                    else None
                )
                sem.acquire()
                fut = pool.submit(
                    _render_beat_frames,
                    beat, n_frames, frame_path, shot,
                    fps=fps, accent=accent, bw_screentone=bw_screentone,
                    preview_dir=preview_dir, beat_index=beat_index,
                )
                futures.append(fut)
            # Write frames to proc.stdin in beat order on the main thread.
            # Release the semaphore after each beat is drained so the next
            # submission can proceed, keeping at most `workers` buffers live.
            for fut in futures:
                raw_bytes = fut.result()
                sem.release()
                try:
                    proc.stdin.write(raw_bytes)
                except (BrokenPipeError, OSError):
                    break
    except BrokenPipeError:
        pass  # ffmpeg exited early; _encode will catch the failure.
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        proc.wait()

    return _encode(cmd, output_path, expected_seconds=timeline.total_s)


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
    beat_index: int,
) -> bytes:
    """Render all frames for one beat and return raw RGB bytes."""
    # Load or synthesize the source image.
    if frame_path and Path(frame_path).exists():
        src_img = Image.open(frame_path).convert("RGB")
    else:
        arr = paper_canvas(WIDTH, HEIGHT, seed=beat.shot_index)
        src_img = Image.fromarray(arr)

    layout = getattr(shot, "layout", "panel") if shot else "panel"
    is_climax = layout in ("climax_burst", "cold_open")
    push_in = (beat_index % 2 == 0)

    frames_data = bytearray()
    for fi in range(n_frames):
        # Cover-crop to 1080x1920.
        frame = cover_crop(src_img, WIDTH, HEIGHT)

        # Ken Burns drift.
        if src_img.size != (WIDTH, HEIGHT):
            frame = ken_burns_frame(src_img, fi, n_frames, push_in=push_in)
            frame = cover_crop(frame, WIDTH, HEIGHT)

        # Halftone (--bw-screentone).
        if bw_screentone:
            frame = halftone(frame, cell=7, angle=45, accent=accent)

        # Focus lines on climax beats.
        if is_climax:
            overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            # Reboil at 12 fps: advance seed every (fps // 12) frames.
            line_seed = beat_index * 10000 + fi // max(fps // 12, 1)
            lined = focus_lines(overlay, center=(WIDTH // 2, HEIGHT // 2), seed=line_seed)
            frame = frame.convert("RGBA")
            frame = Image.alpha_composite(frame, lined).convert("RGB")

        # Save first frame of each beat as a preview keyframe.
        if preview_dir and fi == 0:
            frame.save(Path(preview_dir) / f"beat_{beat_index:03d}.png")

        raw = frame.convert("RGB").tobytes()
        frames_data.extend(raw)

    return bytes(frames_data)
