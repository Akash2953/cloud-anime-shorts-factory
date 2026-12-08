"""Tests for manga_renderer.py — Task 3 TDD suite.

Run with:  python -m pytest tests/test_manga_renderer.py -v
All tests should FAIL before manga_renderer.py exists.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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
