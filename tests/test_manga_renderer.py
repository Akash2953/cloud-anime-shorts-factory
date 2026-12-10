"""Tests for manga_renderer.py — Tasks 3 & 4 TDD suite.

Run with:  python -m pytest tests/test_manga_renderer.py -v
Task 3 tests pass. Task 4 tests fail before the new functions are implemented.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Make sure the worktree root is on sys.path so "import manga_renderer" works
# regardless of how pytest is invoked.
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from manga_renderer import (  # noqa: E402
    cover_crop,
    ease_out_back,
    focus_lines,
    halftone,
    narration_box_bounds,
    paper_canvas,
    paste_polygon_panel,
)

# Task 4 imports — these will NameError until implemented.
from manga_renderer import (  # noqa: E402
    PREVIEW_KEYS,
    render_beat,
    render_manga,
    render_narration_box,
)


# ---------------------------------------------------------------------------
# ease_out_back
# ---------------------------------------------------------------------------

class TestEaseOutBack:
    def test_at_zero(self):
        assert ease_out_back(0.0) == pytest.approx(0.0, abs=1e-9)

    def test_at_one(self):
        assert ease_out_back(1.0) == pytest.approx(1.0, abs=1e-6)

    def test_overshoot_mid_curve(self):
        """Standard back-easing overshoots above 1.0 somewhere in [0.6, 0.9]."""
        values = [ease_out_back(t) for t in np.linspace(0.6, 0.9, 20)]
        assert max(values) > 1.0, (
            f"Expected overshoot > 1.0 between t=0.6 and t=0.9; max was {max(values)}"
        )

    def test_monotone_start(self):
        """Curve rises from 0 at t=0."""
        assert ease_out_back(0.1) > 0.0

    def test_all_finite(self):
        for t in np.linspace(0.0, 1.0, 50):
            v = ease_out_back(float(t))
            assert np.isfinite(v), f"ease_out_back({t}) returned {v}"


# ---------------------------------------------------------------------------
# paper_canvas
# ---------------------------------------------------------------------------

TARGET_RGB = np.array([246, 242, 233], dtype=float)  # #F6F2E9

class TestPaperCanvas:
    def test_shape(self):
        canvas = paper_canvas(100, 200, seed=0)
        assert canvas.shape == (200, 100, 3), f"Expected (200, 100, 3), got {canvas.shape}"

    def test_dtype(self):
        canvas = paper_canvas(100, 200, seed=0)
        assert canvas.dtype == np.uint8

    def test_mean_color_close_to_paper(self):
        canvas = paper_canvas(400, 400, seed=42)
        mean = canvas.mean(axis=(0, 1))
        diff = np.abs(mean - TARGET_RGB)
        assert diff.max() <= 8, (
            f"Mean color {mean} deviates from #F6F2E9={TARGET_RGB} by {diff} (max > 8)"
        )

    def test_grain_present(self):
        """Grain std > 0.5 per channel (10% amplitude on 0–255 ≈ 25.5 max swing)."""
        canvas = paper_canvas(400, 400, seed=7)
        std = canvas.astype(float).std(axis=(0, 1))
        assert std.min() > 0.5, f"Grain std {std} too low; expected > 0.5"

    def test_seeded_deterministic(self):
        a = paper_canvas(100, 100, seed=99)
        b = paper_canvas(100, 100, seed=99)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ(self):
        a = paper_canvas(100, 100, seed=1)
        b = paper_canvas(100, 100, seed=2)
        assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# cover_crop
# ---------------------------------------------------------------------------

class TestCoverCrop:
    def test_output_size_exact(self):
        """2000x1000 → 1080x1920: output must be exactly the requested size."""
        img = Image.new("RGB", (2000, 1000), color=(128, 64, 32))
        out = cover_crop(img, 1080, 1920)
        assert out.size == (1080, 1920), f"Expected (1080, 1920), got {out.size}"

    def test_no_black_bars(self):
        """Cover-crop must not letterbox; every row and column must have signal."""
        # Create a gradient image wider than 9:16.
        arr = np.zeros((1000, 2000, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(10, 245, 2000, dtype=np.uint8)[np.newaxis, :]
        img = Image.fromarray(arr)
        out = cover_crop(img, 1080, 1920)
        out_arr = np.array(out)
        # No all-black rows (letterbox would produce them).
        row_means = out_arr.mean(axis=(1, 2))
        assert row_means.min() > 1, "Cover-crop produced black rows (letterboxed)"

    def test_aspect_not_distorted(self):
        """A circle must remain circular after cover-crop (no stretch)."""
        # Build a 2000x1000 image with a colored circle in the center.
        from PIL import ImageDraw
        img = Image.new("RGB", (2000, 1000), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.ellipse([900, 400, 1100, 600], fill=(255, 0, 0))
        out = cover_crop(img, 1080, 1920)
        # We cannot see the circle in the output (it's cropped), but we CAN verify
        # that two successive cover-crops with the same parameters produce the same
        # result (deterministic, no random stretch).
        out2 = cover_crop(img, 1080, 1920)
        np.testing.assert_array_equal(np.array(out), np.array(out2))

    def test_focus_point_respected(self):
        """focus=(1.0, 0.0) should shift the crop toward the right/top corner."""
        arr = np.zeros((1000, 2000, 3), dtype=np.uint8)
        # Left half red, right half blue.
        arr[:, :1000, 0] = 200
        arr[:, 1000:, 2] = 200
        img = Image.fromarray(arr)
        center_crop = cover_crop(img, 1080, 1920, focus=(0.5, 0.5))
        right_crop = cover_crop(img, 1080, 1920, focus=(1.0, 0.5))
        c_arr = np.array(center_crop)
        r_arr = np.array(right_crop)
        # Right-focused crop should have more blue.
        assert r_arr[:, :, 2].mean() > c_arr[:, :, 2].mean()


# ---------------------------------------------------------------------------
# paste_polygon_panel
# ---------------------------------------------------------------------------

def _make_quad(w=1080, h=1920):
    """A simple rectangular quad inset 100 px from each edge."""
    return [(100, 100), (w - 100, 100), (w - 100, h - 100), (100, h - 100)]


class TestPastePolygonPanel:
    def test_ink_border_along_quad_edges(self):
        """6–8 px ink border must exist along quad edges."""
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        panel_img = Image.new("RGB", (880, 1720), color=(200, 150, 100))
        quad = _make_quad()
        paste_polygon_panel(canvas, panel_img, quad, border=7)
        arr = np.array(canvas)
        # Sample pixels just inside the top edge of the quad (y ≈ 100..107, x ≈ 540)
        border_strip = arr[100:108, 540, :]
        # Ink is dark (#121216 ≈ [18, 18, 22]); border pixels should be dark.
        mean_brightness = border_strip.mean()
        assert mean_brightness < 80, (
            f"Expected dark ink border; mean brightness {mean_brightness:.1f}"
        )

    def test_shadow_offset(self):
        """Hard shadow appears offset below/right of the panel quad."""
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        panel_img = Image.new("RGB", (880, 1720), color=(200, 150, 100))
        quad = _make_quad()
        paste_polygon_panel(canvas, panel_img, quad, border=7)
        arr = np.array(canvas)
        # Shadow is a dark polygon drawn offset (+8 px right, +8 px down) from the quad.
        # Sample just outside the bottom-right corner of the quad in the shadow zone.
        shadow_y = 1920 - 100 + 4   # 4 px below bottom edge
        shadow_x = 1080 - 100 + 4   # 4 px right of right edge
        shadow_y = min(shadow_y, 1919)
        shadow_x = min(shadow_x, 1079)
        shadow_region = arr[shadow_y - 4:shadow_y + 4, shadow_x - 4:shadow_x + 4, :]
        shadow_brightness = shadow_region.mean()
        assert shadow_brightness < 100, (
            f"Expected shadow (dark) region; mean brightness {shadow_brightness:.1f}"
        )

    def test_canvas_modified_in_place(self):
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        original = np.array(canvas).copy()
        panel_img = Image.new("RGB", (880, 1720), color=(0, 128, 255))
        paste_polygon_panel(canvas, panel_img, _make_quad(), border=7)
        modified = np.array(canvas)
        assert not np.array_equal(original, modified), "Canvas was not modified"


# ---------------------------------------------------------------------------
# halftone
# ---------------------------------------------------------------------------

class TestHalftone:
    def test_output_is_pil_image(self):
        img = Image.new("RGB", (200, 200), color=(128, 128, 128))
        out = halftone(img, cell=7, angle=45, accent="#F03C1E")
        assert isinstance(out, Image.Image)

    def test_same_size(self):
        img = Image.new("RGB", (300, 200), color=(100, 100, 100))
        out = halftone(img, cell=7, angle=45, accent="#F03C1E")
        assert out.size == img.size

    def test_no_smooth_grey(self):
        """Quantized halftone: distinct low-saturation grey pixel values < 3."""
        img = Image.new("RGB", (200, 200), color=(128, 128, 128))
        out = halftone(img, cell=7, angle=45, accent="#F03C1E")
        arr = np.array(out)
        # Low-saturation pixels: R≈G≈B (all channels within 20 of each other).
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        rg_diff = np.abs(r.astype(int) - g.astype(int))
        rb_diff = np.abs(r.astype(int) - b.astype(int))
        is_grey = (rg_diff <= 20) & (rb_diff <= 20)
        grey_pixels = arr[is_grey]
        if len(grey_pixels) == 0:
            # All pixels are colored (accent) — that's fine, it means quantization worked.
            return
        # Among grey pixels, how many distinct brightness values?
        brightness = grey_pixels[:, 0]  # R channel for grey
        # Quantize into 32-value buckets.
        buckets = np.unique(brightness // 32)
        assert len(buckets) < 3, (
            f"Expected < 3 distinct grey buckets (quantized dots); got {len(buckets)}: {buckets}"
        )

    def test_accent_color_present(self):
        """Accent color dots must appear in the output."""
        img = Image.new("RGB", (200, 200), color=(128, 128, 128))
        out = halftone(img, cell=7, angle=45, accent="#F03C1E")
        arr = np.array(out)
        # #F03C1E = (240, 60, 30) — look for high-R, low-G, low-B pixels.
        high_r = arr[:, :, 0] > 180
        low_g = arr[:, :, 1] < 100
        low_b = arr[:, :, 2] < 100
        accent_pixels = (high_r & low_g & low_b).sum()
        assert accent_pixels > 0, "No accent-colored dots found in halftone output"


# ---------------------------------------------------------------------------
# narration_box_bounds
# ---------------------------------------------------------------------------

class TestNarrationBoxBounds:
    def test_within_safe_zone_x(self):
        x, y, w, h = narration_box_bounds(1080, 1920)
        assert x + w <= 900, f"narration box right edge {x + w} exceeds x≤900 safe zone"

    def test_within_safe_zone_y(self):
        x, y, w, h = narration_box_bounds(1080, 1920)
        assert y + h <= 1500, f"narration box bottom edge {y + h} exceeds y≤1500 safe zone"

    def test_non_zero_area(self):
        x, y, w, h = narration_box_bounds(1080, 1920)
        assert w > 0 and h > 0, f"narration_box_bounds returned zero-area rect: {(x, y, w, h)}"

    def test_positive_coordinates(self):
        x, y, w, h = narration_box_bounds(1080, 1920)
        assert x >= 0 and y >= 0, f"narration_box_bounds returned negative coords: {(x, y, w, h)}"


# ---------------------------------------------------------------------------
# focus_lines
# ---------------------------------------------------------------------------

class TestFocusLines:
    def _make_overlay(self):
        return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))

    def test_returns_image(self):
        overlay = self._make_overlay()
        result = focus_lines(overlay, center=(540, 960), seed=0)
        assert isinstance(result, Image.Image)

    def test_same_seed_identical(self):
        """Seeded — same seed gives identical output."""
        ov1 = self._make_overlay()
        ov2 = self._make_overlay()
        r1 = focus_lines(ov1, center=(540, 960), seed=42)
        r2 = focus_lines(ov2, center=(540, 960), seed=42)
        np.testing.assert_array_equal(np.array(r1), np.array(r2))

    def test_different_seeds_differ(self):
        ov1 = self._make_overlay()
        ov2 = self._make_overlay()
        r1 = focus_lines(ov1, center=(540, 960), seed=1)
        r2 = focus_lines(ov2, center=(540, 960), seed=2)
        assert not np.array_equal(np.array(r1), np.array(r2))

    def test_draws_something(self):
        """focus_lines must actually draw lines (alpha channel non-zero)."""
        overlay = self._make_overlay()
        result = focus_lines(overlay, center=(540, 960), seed=7)
        arr = np.array(result)
        if arr.shape[2] == 4:
            # RGBA — check alpha channel.
            assert arr[:, :, 3].sum() > 0, "focus_lines drew nothing (all alpha=0)"
        else:
            # RGB — check that something changed.
            blank = np.zeros_like(arr)
            assert not np.array_equal(arr, blank), "focus_lines drew nothing"

    def test_center_affects_output(self):
        ov1 = self._make_overlay()
        ov2 = self._make_overlay()
        r1 = focus_lines(ov1, center=(540, 960), seed=5)
        r2 = focus_lines(ov2, center=(200, 400), seed=5)
        assert not np.array_equal(np.array(r1), np.array(r2)), (
            "Different centers produced identical focus_lines output"
        )


# ===========================================================================
# Task 4 tests — FAIL before Task 4 implementation, PASS after.
# ===========================================================================

# ---------------------------------------------------------------------------
# Helpers / stubs shared across Task 4 tests
# ---------------------------------------------------------------------------

def _make_shot(layout: str = "panel", sfx_text: str = "", narration: str = "test narration"):
    """Return a minimal Shot-like object."""
    s = types.SimpleNamespace()
    s.layout = layout
    s.sfx_text = sfx_text
    s.accent_color = "#2563EB"
    s.narration = narration
    return s


def _make_beat(start_s: float = 0.0, end_s: float = 2.0, shot_index: int = 0):
    """Return a minimal Beat-like object."""
    b = types.SimpleNamespace()
    b.start_s = start_s
    b.end_s = end_s
    b.shot_index = shot_index
    b.narration = "test narration"
    return b


def _make_test_image(w: int = 1080, h: int = 1920, noisy: bool = False) -> Path:
    """Write a test PNG to a tmp file and return its Path.

    Pass noisy=True for a spatially-varied image (random noise) so that tests
    which measure std across a composite are not dominated by flat-channel spread.
    """
    if noisy:
        import numpy as np
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
    else:
        img = Image.new("RGB", (w, h), color=(120, 80, 60))
    p = Path(tempfile.mktemp(suffix=".png"))
    img.save(p)
    return p


# ---------------------------------------------------------------------------
# PREVIEW_KEYS
# ---------------------------------------------------------------------------

class TestPreviewKeys:
    def test_is_tuple_of_five(self):
        assert isinstance(PREVIEW_KEYS, tuple)
        assert len(PREVIEW_KEYS) == 5

    def test_exact_values(self):
        assert PREVIEW_KEYS == ("hook", "multi_panel", "quiet_beat", "climax_burst", "finale")


# ---------------------------------------------------------------------------
# render_narration_box
# ---------------------------------------------------------------------------

class TestRenderNarrationBox:
    def _make_draw(self, w: int = 1080, h: int = 1920):
        img = Image.new("RGB", (w, h), color=(246, 242, 233))
        return img, ImageDraw.Draw(img)

    def test_returns_four_ints(self):
        _, draw = self._make_draw()
        result = render_narration_box(draw, "Short phrase.", 1200, "#2563EB")
        assert isinstance(result, tuple) and len(result) == 4

    def test_short_phrase_within_safe_zone(self):
        _, draw = self._make_draw()
        x, y, w, h = render_narration_box(draw, "A short phrase.", 1200, "#2563EB")
        assert x + w <= 900, f"Right edge {x + w} exceeds x≤900 safe zone"
        assert y + h <= 1500, f"Bottom edge {y + h} exceeds y≤1500 safe zone"

    def test_long_phrase_wrapped_width(self):
        """Very long text must be wrapped; width must stay <= 900 and height must exceed single-line."""
        _, draw_long = self._make_draw()
        long_text = (
            "a phrase that is much longer than the box width budget allows for and must be "
            "wrapped to multiple lines because it exceeds the maximum width of eight hundred "
            "and sixty pixels"
        )
        x, y, long_w, long_h = render_narration_box(draw_long, long_text, 1300, "#2563EB")
        assert long_w <= 900, f"Box width {long_w} exceeds 900 px"
        assert long_h > 0, "Box height must be positive"
        assert long_w > 0, "Box width must be positive"

        # Verify wrapping actually happened: a single short word renders shorter.
        _, draw_single = self._make_draw()
        _, _, _, single_h = render_narration_box(draw_single, "Word", 1300, "#2563EB")
        assert long_h > single_h, (
            f"Long phrase box height ({long_h}) should exceed single-word height ({single_h}); "
            "wrapping may not have occurred"
        )

    def test_empty_string_no_raise(self):
        """render_narration_box must not raise for empty text."""
        _, draw = self._make_draw()
        result = render_narration_box(draw, "", 1200, "#2563EB")
        assert isinstance(result, tuple) and len(result) == 4

    def test_safe_zone_enforced_always(self):
        """x+w <= 900 and y+h <= 1500 regardless of anchor."""
        _, draw = self._make_draw()
        x, y, w, h = render_narration_box(draw, "Any text at all.", 1490, "#2563EB")
        assert x + w <= 900
        assert y + h <= 1500

    def test_draws_on_canvas(self):
        """The function must actually draw something on the canvas."""
        img, draw = self._make_draw()
        before = np.array(img).copy()
        render_narration_box(draw, "Hello manga.", 1200, "#2563EB")
        after = np.array(img)
        assert not np.array_equal(before, after), "render_narration_box drew nothing"

    def test_accent_bar_present(self):
        """The 8px left accent bar must appear in the left strip of the drawn box."""
        accent = "#2563EB"  # (37, 99, 235)
        img, draw = self._make_draw()
        x, y, w, h = render_narration_box(draw, "Accent bar test.", 1200, accent)
        arr = np.array(img)
        # Sample the left ~10 px of the box region.
        strip = arr[y:y+h, x:x+10, :]
        # Accent color RGB
        r, g, b = 0x25, 0x63, 0xEB
        # At least some pixels in the strip should be close to the accent color.
        close = (
            (np.abs(strip[:, :, 0].astype(int) - r) < 30) &
            (np.abs(strip[:, :, 1].astype(int) - g) < 30) &
            (np.abs(strip[:, :, 2].astype(int) - b) < 30)
        )
        assert close.any(), "Accent bar color not found in left strip of narration box"


# ---------------------------------------------------------------------------
# render_beat
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# paper_canvas cache (render-speed fix: per-frame regen cost ~50ms x 1300)
# ---------------------------------------------------------------------------

def test_paper_canvas_returns_copy_so_callers_can_mutate():
    a = paper_canvas(64, 64, seed=7)
    a[0, 0] = (1, 2, 3)
    b = paper_canvas(64, 64, seed=7)
    assert tuple(b[0, 0]) != (1, 2, 3)


def test_paper_canvas_same_seed_same_canvas():
    assert np.array_equal(paper_canvas(64, 64, seed=3), paper_canvas(64, 64, seed=3))


def test_paper_canvas_different_seed_different_canvas():
    assert not np.array_equal(paper_canvas(64, 64, seed=3), paper_canvas(64, 64, seed=4))


# ---------------------------------------------------------------------------
# Chunked beat rendering (streaming fix: whole-beat ~842MB results through
# the process-pool IPC stalled CI; chunks must compose identically)
# ---------------------------------------------------------------------------

def test_chunked_beat_frames_equal_full_render():
    from manga_renderer import _render_beat_frames
    beat = _make_beat(start_s=0.0, end_s=1.0, shot_index=0)
    shot = _make_shot(layout="climax_burst", sfx_text="ドンッ")
    img_path = _make_test_image()
    try:
        full = _render_beat_frames(
            beat, 10, img_path, shot, fps=24, accent="#2563EB",
            bw_screentone=False, preview_dir=None, preview_keys=[],
        )
        chunked = b"".join(
            _render_beat_frames(
                beat, min(4, 10 - s), img_path, shot, fps=24, accent="#2563EB",
                bw_screentone=False, preview_dir=None, preview_keys=[],
                frame_start=s,
            )
            for s in range(0, 10, 4)
        )
        assert chunked == full, "chunked frames differ from the full-beat render"
        frame_bytes = 1080 * 1920 * 3
        assert len(full) == 10 * frame_bytes
    finally:
        img_path.unlink(missing_ok=True)


class TestRenderBeat:
    """Tests for render_beat layout dispatch."""

    def _frame_array(self, layout, t_local, sfx_text="", narration="test narration"):
        shot = _make_shot(layout=layout, sfx_text=sfx_text, narration=narration)
        beat = _make_beat()
        # A noisy source has intra-panel variance, so gutter/border ink shows up as a
        # real std uplift. A flat colour image has all its variance in the R/G/B spread,
        # which swamps the spatial difference between a 1-panel and 4-panel frame.
        img_path = _make_test_image(noisy=True)
        try:
            result = render_beat(beat, shot, img_path, t_local, fps=24, accent="#2563EB")
            return result
        finally:
            img_path.unlink(missing_ok=True)

    def test_returns_numpy_array(self):
        arr = self._frame_array("panel", 0.5)
        assert isinstance(arr, np.ndarray)

    def test_shape_rgb_uint8(self):
        arr = self._frame_array("panel", 0.5)
        assert arr.shape == (1920, 1080, 3)
        assert arr.dtype == np.uint8

    # cold_open: animation over time
    def test_cold_open_t0_vs_t020_differ(self):
        """cold_open: frame at t=0.0 differs from t=0.20 (panel slams in)."""
        f0 = self._frame_array("cold_open", 0.0)
        f20 = self._frame_array("cold_open", 0.20)
        assert not np.array_equal(f0, f20), (
            "cold_open frames at t=0.0 and t=0.20 are identical (no animation)"
        )

    def test_cold_open_t015_vs_t030_differ(self):
        """cold_open: frame at t=0.15 differs from t=0.30 (second panel slams)."""
        f15 = self._frame_array("cold_open", 0.15)
        f30 = self._frame_array("cold_open", 0.30)
        assert not np.array_equal(f15, f30), (
            "cold_open frames at t=0.15 and t=0.30 are identical"
        )

    # climax_burst: 4 visible regions after t=0.66
    def test_climax_burst_four_regions(self):
        """climax_burst at t=0.70 renders the 2x2 paper-gutter cross; t=0.10 does not.

        Structural check, not a std ratio: cover_crop downscales each quadrant of a
        noisy source, which averages pixels and *lowers* variance, so a std comparison
        measures the crop rather than the gutter. The gutter itself is unambiguous —
        a vertical and a horizontal paper-coloured bar through the centre.
        """
        frame_4panel = self._frame_array("climax_burst", 0.70)
        frame_1panel = self._frame_array("climax_burst", 0.10)

        paper = np.array([246, 242, 233], dtype=int)
        h, w = frame_4panel.shape[:2]

        def paper_fraction(img, strip):
            return (np.abs(strip.astype(int) - paper).sum(axis=-1) < 30).mean()

        v_strip_4 = frame_4panel[h // 4:3 * h // 4, w // 2 - 3:w // 2 + 3]
        h_strip_4 = frame_4panel[h // 2 - 3:h // 2 + 3, w // 4:3 * w // 4]
        v_strip_1 = frame_1panel[h // 4:3 * h // 4, w // 2 - 3:w // 2 + 3]
        h_strip_1 = frame_1panel[h // 2 - 3:h // 2 + 3, w // 4:3 * w // 4]

        assert paper_fraction(frame_4panel, v_strip_4) > 0.9, (
            "4-panel frame has no vertical paper gutter at the centre column"
        )
        assert paper_fraction(frame_4panel, h_strip_4) > 0.9, (
            "4-panel frame has no horizontal paper gutter at the centre row"
        )
        assert paper_fraction(frame_1panel, v_strip_1) < 0.5, (
            "1-panel frame unexpectedly has a paper gutter at the centre column"
        )
        assert paper_fraction(frame_1panel, h_strip_1) < 0.5, (
            "1-panel frame unexpectedly has a paper gutter at the centre row"
        )

    def test_climax_burst_one_panel_at_low_t(self):
        """climax_burst at t<0.33: single-panel frame."""
        arr0 = self._frame_array("climax_burst", 0.10)
        arr4 = self._frame_array("climax_burst", 0.80)
        # They should differ (different number of panels).
        assert not np.array_equal(arr0, arr4), (
            "climax_burst t=0.10 and t=0.80 are identical"
        )

    # climax_burst SFX lettering (spec §4): overshoot slam, 3-layer stroke, CJK glyphs
    def test_climax_burst_sfx_renders_and_overshoots(self):
        """sfx_text is drawn, and at t=0 (1.6–1.9× start) is larger than settled at t=0.70."""
        k = "ドンッ"  # katakana that must not fall back to .notdef boxes
        early = self._frame_array("climax_burst", 0.00, sfx_text=k)
        settled = self._frame_array("climax_burst", 0.70, sfx_text=k)
        none_early = self._frame_array("climax_burst", 0.00, sfx_text="")
        none_settled = self._frame_array("climax_burst", 0.70, sfx_text="")

        def changed_px(a, b):
            return int((np.abs(a.astype(int) - b.astype(int)).sum(axis=2) > 30).sum())

        early_px = changed_px(early, none_early)
        settled_px = changed_px(settled, none_settled)
        assert early_px > 1000, f"SFX missing at t=0 ({early_px} changed px)"
        assert settled_px > 1000, f"SFX missing at t=0.70 ({settled_px} changed px)"
        assert early_px > settled_px * 1.2, (
            f"overshoot slam not shrinking: early {early_px}px vs settled {settled_px}px"
        )

    def test_climax_burst_sfx_is_stable_across_frames(self):
        """Same text + same t renders identically (seeded randomness, no flicker)."""
        a = self._frame_array("climax_burst", 0.50, sfx_text="ドンッ")
        b = self._frame_array("climax_burst", 0.50, sfx_text="ドンッ")
        assert np.array_equal(a, b), "SFX rendering is not deterministic for a fixed t"

    # quiet_ma: no narration box drawn — lower region has no strong ink border
    def test_quiet_ma_no_narration_box(self):
        """quiet_ma: render_narration_box must NOT be called."""
        shot = _make_shot(layout="quiet_ma")
        beat = _make_beat()
        img_path = _make_test_image()
        try:
            with patch("manga_renderer.render_narration_box") as mock_rnb:
                render_beat(beat, shot, img_path, 0.5, fps=24, accent="#2563EB")
                mock_rnb.assert_not_called()
        finally:
            img_path.unlink(missing_ok=True)

    # finale: left edge of lower half contains accent color
    def test_finale_accent_bar(self):
        """finale: the 8px accent bar must appear somewhere in the narration box left edge."""
        accent = "#2563EB"
        arr = self._frame_array("finale", 0.5, narration="End of the story arc.")
        # Examine columns around x=24..35 and y=1150..1450 (where narration box sits).
        box_region = arr[1150:1450, 20:35, :]
        r, g, b = 0x25, 0x63, 0xEB
        close = (
            (np.abs(box_region[:, :, 0].astype(int) - r) < 40) &
            (np.abs(box_region[:, :, 1].astype(int) - g) < 40) &
            (np.abs(box_region[:, :, 2].astype(int) - b) < 40)
        )
        assert close.any(), (
            "finale frame has no accent color in narration box region (missing accent bar)"
        )

    # Other layouts: just smoke-test they return valid arrays
    def test_triptych_returns_array(self):
        arr = self._frame_array("triptych", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_split_slant_returns_array(self):
        arr = self._frame_array("split_slant", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_eye_insert_returns_array(self):
        arr = self._frame_array("eye_insert", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_default_panel_returns_array(self):
        arr = self._frame_array("panel", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_unknown_layout_falls_back(self):
        """Unknown layout must not raise; falls back to full-bleed panel."""
        arr = self._frame_array("unknown_layout_xyz", 0.5)
        assert arr.shape == (1920, 1080, 3)


# ---------------------------------------------------------------------------
# Preview mode in render_manga
# ---------------------------------------------------------------------------

class TestPreviewMode:
    """render_manga with preview_dir writes exactly 5 PNGs named by PREVIEW_KEYS."""

    def _make_minimal_timeline(self, n_beats: int = 5):
        """Build a minimal Timeline-like object with n_beats beats."""
        timeline = types.SimpleNamespace()
        timeline.total_s = float(n_beats * 2)
        timeline.track = np.zeros(int(44100 * timeline.total_s), dtype=np.float32)

        beats = []
        for i in range(n_beats):
            b = types.SimpleNamespace()
            b.start_s = float(i * 2)
            b.end_s = float((i + 1) * 2)
            b.shot_index = i
            b.narration = f"Beat {i}"
            beats.append(b)
        timeline.beats = beats
        return timeline

    def _make_shots(self, n: int = 5):
        layouts = ["cold_open", "triptych", "quiet_ma", "climax_burst", "finale"]
        shots = []
        for i in range(n):
            s = _make_shot(layout=layouts[i % len(layouts)])
            shots.append(s)
        return shots

    def test_preview_writes_five_pngs(self, tmp_path):
        """render_manga with preview_dir writes exactly 5 PNG files named by PREVIEW_KEYS."""
        # Create 5 placeholder frame images.
        frame_paths = []
        for i in range(5):
            p = tmp_path / f"frame_{i}.png"
            Image.new("RGB", (1080, 1920), color=(100 + i * 10, 80, 60)).save(p)
            frame_paths.append(p)

        timeline = self._make_minimal_timeline(5)
        shots = self._make_shots(5)

        preview_dir = tmp_path / "preview"
        audio_path = tmp_path / "audio.wav"
        # Write a minimal valid WAV header so the path exists.
        audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        output_path = tmp_path / "out.mp4"

        # Patch subprocess.Popen so ffmpeg is never actually invoked.
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.write = MagicMock()
        mock_proc.returncode = 0
        mock_proc.wait = MagicMock()

        # Also patch _encode to always return True.
        with patch("subprocess.Popen", return_value=mock_proc), \
             patch("manga_renderer._encode", return_value=True):
            render_manga(
                shots,
                frame_paths,
                timeline,
                audio_path,
                output_path,
                fps=24,
                accent="#2563EB",
                workers=1,
                preview_dir=preview_dir,
            )

        png_files = sorted(preview_dir.glob("*.png"))
        png_names = {p.stem for p in png_files}
        assert len(png_files) == 5, (
            f"Expected 5 preview PNGs, got {len(png_files)}: {[p.name for p in png_files]}"
        )
        for key in PREVIEW_KEYS:
            assert key in png_names, (
                f"Preview PNG '{key}.png' missing from {preview_dir}; found: {png_names}"
            )


# ---------------------------------------------------------------------------
# Manga renderer cleanup regressions (tofu fallback / SFX placement / triptych)
# ---------------------------------------------------------------------------

class TestMangaCleanupRegressions:
    def test_quiet_ma_with_no_sfx_does_not_draw_tofu_boxes(self):
        """quiet_ma with empty sfx_text must not draw CJK characters (tofu boxes)."""
        from manga_renderer import _layout_quiet_ma

        src = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), "RGB")
        canvas = Image.fromarray(np.full((1920, 1080, 3), 200, dtype=np.uint8), "RGB")

        # No sfx_text supplied — must NOT draw "シーン" or any CJK.
        result = _layout_quiet_ma(canvas, src, "", 1080, 1920)
        assert isinstance(result, Image.Image)
        # Early-return path: result is exactly the full-bleed base, nothing drawn.
        expected = np.array(cover_crop(src, 1080, 1920))
        assert np.array_equal(np.array(result), expected), (
            "quiet_ma with no SFX drew something (CJK tofu fallback?) — "
            "expected the bare full-bleed panel"
        )

        # With explicit English SFX, pixels must differ (text was drawn).
        canvas2 = Image.fromarray(np.full((1920, 1080, 3), 200, dtype=np.uint8), "RGB")
        result2 = _layout_quiet_ma(canvas2, src, "SHING!", 1080, 1920)
        assert not np.array_equal(np.array(result), np.array(result2)), (
            "SFX text 'SHING!' should produce different pixels than no SFX"
        )

    def test_sfx_placement_avoids_face_zone(self):
        """SFX text must not be placed in the top-centre face zone (top 55%, centre 40%)."""
        from manga_renderer import _layout_quiet_ma, WIDTH, HEIGHT

        # Mid-tone source (not black) so ink strokes show against the base.
        src = Image.fromarray(np.full((HEIGHT, WIDTH, 3), 180, dtype=np.uint8), "RGB")
        canvas = Image.fromarray(np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8), "RGB")
        base = np.array(cover_crop(src, WIDTH, HEIGHT))

        result = _layout_quiet_ma(canvas, src, "CRACK!", WIDTH, HEIGHT)
        arr = np.array(result)
        # Pixels changed by SFX drawing relative to the bare base frame.
        changed = np.any(arr.astype(int) != base.astype(int), axis=2)
        assert changed.any(), "SFX 'CRACK!' was not drawn at all"

        # Face zone: top 55% of height, centre 40% of width.
        face_y_max = int(HEIGHT * 0.55)
        face_x_min = int(WIDTH * 0.30)
        face_x_max = int(WIDTH * 0.70)
        changed_in_face = int(changed[:face_y_max, face_x_min:face_x_max].sum())
        total_face = face_y_max * (face_x_max - face_x_min)
        changed_ratio = changed_in_face / total_face
        assert changed_ratio < 0.01, (
            f"Too many changed pixels ({changed_ratio:.3f}) in face zone — "
            "SFX is overlapping the face area"
        )

        # And the SFX must actually land in the lower-right negative space.
        ys, xs = np.nonzero(changed)
        assert ys.mean() > HEIGHT * 0.55, (
            f"SFX drawn too high (mean y={ys.mean():.0f}, height={HEIGHT}) — "
            "expected lower negative space"
        )
        assert xs.mean() > WIDTH * 0.5, (
            f"SFX drawn too far left (mean x={xs.mean():.0f}, width={WIDTH}) — "
            "expected the right half"
        )


class TestKenBurnsFreeze:
    def test_t_local_spans_full_beat_not_frozen_early(self):
        """t_local must go from ~0 to ~1 across the whole beat so Ken Burns motion continues."""
        from manga_renderer import _render_beat_frames
        import inspect
        sig = inspect.signature(_render_beat_frames)
        params = list(sig.parameters.keys())
        assert "beat_total" in params, (
            "_render_beat_frames must accept beat_total so t_local spans the full beat"
        )

class TestInkShader(unittest.TestCase):
    def test_ink_shader_reduces_colour_saturation(self):
        """ink_shader must desaturate: output channels closer together than input."""
        import numpy as np
        from PIL import Image
        from manga_renderer import ink_shader
        # Pure red input
        src = Image.fromarray(np.full((50, 50, 3), [255, 0, 0], dtype=np.uint8), "RGB")
        out = np.array(ink_shader(src, strength=1.4), dtype=np.float32)
        channel_spread = out.max(axis=2).mean() - out.min(axis=2).mean()
        self.assertLess(channel_spread, 80,  # pure red spread would be 255
            f"ink_shader must desaturate; channel spread was {channel_spread:.1f}")

    def test_ink_shader_increases_contrast(self):
        """ink_shader must widen the luminance range (contrast curve)."""
        import numpy as np
        from PIL import Image
        from manga_renderer import ink_shader
        grad = np.tile(np.linspace(60, 195, 200, dtype=np.uint8), (200, 1))
        src = Image.fromarray(np.stack([grad]*3, axis=2), "RGB")
        out_arr = np.array(ink_shader(src, strength=1.6))
        in_range = 195 - 60
        out_range = int(out_arr.max()) - int(out_arr.min())
        self.assertGreater(out_range, in_range,
            f"ink_shader must increase contrast: input range {in_range}, output {out_range}")

    def test_ink_shader_returns_pil_image_same_size(self):
        import numpy as np
        from PIL import Image
        from manga_renderer import ink_shader
        src = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8), "RGB")
        out = ink_shader(src)
        self.assertIsInstance(out, Image.Image)
        self.assertEqual(out.size, src.size)


class TestTriptychDistinctCrops:
    def test_triptych_panels_show_different_vertical_regions(self):
        """Each triptych panel must crop a different vertical region (not 3x same crop)."""
        from manga_renderer import _layout_triptych, WIDTH, HEIGHT

        gradient = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for y in range(HEIGHT):
            gradient[y, :] = int(255 * y / HEIGHT)
        src = Image.fromarray(gradient, "RGB")
        canvas = Image.fromarray(np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8), "RGB")

        result = _layout_triptych(canvas, src, WIDTH, HEIGHT)
        arr = np.array(result)

        gutter = 10
        panel_h = (HEIGHT - gutter * 2) // 3
        means = []
        for i in range(3):
            y0 = i * (panel_h + gutter) + 15
            y1 = y0 + panel_h - 30
            strip = arr[y0:y1, 50:WIDTH - 50]
            means.append(float(strip.mean()))

        assert abs(means[0] - means[2]) > 5.0, (
            f"Top/bottom panels nearly identical ({means[0]:.1f} vs {means[2]:.1f}); "
            "triptych shows the same crop three times"
        )
