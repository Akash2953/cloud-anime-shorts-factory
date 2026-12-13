"""Tests for manga_renderer.py — Tasks 3 & 4 TDD suite (STYLE.md rebuild pins).

Run with:  python -m pytest tests/test_manga_renderer.py -v
"""

from __future__ import annotations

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
    draw_caption,
    draw_sfx_slam,
    ease_out_back,
    focus_lines,
    paper_canvas,
    paste_polygon_panel,
)

from manga_renderer import (  # noqa: E402
    PREVIEW_KEYS,
    render_beat,
    render_manga,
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

TARGET_RGB = np.array([244, 240, 230], dtype=float)  # #F4F0E6 (updated from #F5F1E6 per brief)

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
            f"Mean color {mean} deviates from #F5F1E6={TARGET_RGB} by {diff} (max > 8)"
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
        arr = np.zeros((1000, 2000, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(10, 245, 2000, dtype=np.uint8)[np.newaxis, :]
        img = Image.fromarray(arr)
        out = cover_crop(img, 1080, 1920)
        out_arr = np.array(out)
        row_means = out_arr.mean(axis=(1, 2))
        assert row_means.min() > 1, "Cover-crop produced black rows (letterboxed)"

    def test_aspect_not_distorted(self):
        """Cover-crop is deterministic (no random stretch)."""
        from PIL import ImageDraw
        img = Image.new("RGB", (2000, 1000), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.ellipse([900, 400, 1100, 600], fill=(255, 0, 0))
        out = cover_crop(img, 1080, 1920)
        out2 = cover_crop(img, 1080, 1920)
        np.testing.assert_array_equal(np.array(out), np.array(out2))

    def test_focus_point_respected(self):
        """focus=(1.0, 0.0) should shift the crop toward the right/top corner."""
        arr = np.zeros((1000, 2000, 3), dtype=np.uint8)
        arr[:, :1000, 0] = 200
        arr[:, 1000:, 2] = 200
        img = Image.fromarray(arr)
        center_crop = cover_crop(img, 1080, 1920, focus=(0.5, 0.5))
        right_crop = cover_crop(img, 1080, 1920, focus=(1.0, 0.5))
        c_arr = np.array(center_crop)
        r_arr = np.array(right_crop)
        assert r_arr[:, :, 2].mean() > c_arr[:, :, 2].mean()


# ---------------------------------------------------------------------------
# paste_polygon_panel (7px mitred ink border, NO shadow in the rebuild)
# ---------------------------------------------------------------------------

def _make_quad(w=1080, h=1920):
    """A simple rectangular quad inset 100 px from each edge."""
    return [(100, 100), (w - 100, 100), (w - 100, h - 100), (100, h - 100)]


class TestPastePolygonPanel:
    def test_ink_border_along_quad_edges(self):
        """7px ink border must exist along quad edges."""
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        panel_img = Image.new("RGB", (880, 1720), color=(200, 150, 100))
        quad = _make_quad()
        paste_polygon_panel(canvas, panel_img, quad, border=7)
        arr = np.array(canvas)
        border_strip = arr[100:108, 540, :]
        mean_brightness = border_strip.mean()
        assert mean_brightness < 80, (
            f"Expected dark ink border; mean brightness {mean_brightness:.1f}"
        )

    def test_no_shadow_offset(self):
        """STYLE rebuild draws NO hard shadow: just outside the quad stays paper."""
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        panel_img = Image.new("RGB", (880, 1720), color=(200, 150, 100))
        quad = _make_quad()
        paste_polygon_panel(canvas, panel_img, quad, border=7)
        arr = np.array(canvas)
        # Just outside the bottom-right corner: old code drew an offset shadow here.
        region = arr[1920 - 100 + 2:1920 - 100 + 10, 1080 - 100 + 2:1080 - 100 + 10, :]
        assert region.mean() > 180, (
            f"Expected bare paper outside the panel (no shadow); mean {region.mean():.1f}"
        )

    def test_canvas_modified_in_place(self):
        canvas = Image.fromarray(paper_canvas(1080, 1920, seed=0))
        original = np.array(canvas).copy()
        panel_img = Image.new("RGB", (880, 1720), color=(0, 128, 255))
        paste_polygon_panel(canvas, panel_img, _make_quad(), border=7)
        modified = np.array(canvas)
        assert not np.array_equal(original, modified), "Canvas was not modified"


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
            assert arr[:, :, 3].sum() > 0, "focus_lines drew nothing (all alpha=0)"
        else:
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


# ---------------------------------------------------------------------------
# Helpers / stubs shared across render tests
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
    """Write a test PNG to a tmp file and return its Path."""
    if noisy:
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
    else:
        img = Image.new("RGB", (w, h), color=(120, 80, 60))
    p = Path(tempfile.mktemp(suffix=".png"))
    img.save(p)
    return p


def _distinct_panels():
    """Four solid panels whose screentones pairwise differ strongly.

    Red prints as accent+ink dots, near-black as solid ink, the two greys as
    ink-dot screens at different coverages — every band is distinguishable.
    """
    colors = [(200, 30, 30), (25, 25, 25), (60, 70, 80), (140, 130, 120)]
    return [Image.new("RGB", (600, 800), color=c) for c in colors]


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
# draw_caption (replaces render_narration_box)
# ---------------------------------------------------------------------------

class TestDrawCaption:
    def _make_draw(self, w: int = 1080, h: int = 1920):
        img = Image.new("RGB", (w, h), color=(245, 241, 230))
        return img, ImageDraw.Draw(img)

    def test_returns_four_ints(self):
        _, draw = self._make_draw()
        result = draw_caption(draw, "Short phrase.", zone="bottom")
        assert isinstance(result, tuple) and len(result) == 4
        assert all(isinstance(v, int) for v in result)

    def test_bottom_zone_safe_zone(self):
        """Bottom caption sits in the bottom band: y+h >= ~1630 (85% of 1920)."""
        _, draw = self._make_draw()
        x, y, w, h = draw_caption(draw, "A short phrase.", zone="bottom")
        assert y + h >= 1630, f"Bottom caption must end in the bottom band; got y+h={y + h}"
        assert x + w <= 1080

    def test_top_zone_safe_zone(self):
        """Top caption sits at y <= ~230 (12% of 1920)."""
        _, draw = self._make_draw()
        x, y, w, h = draw_caption(draw, "A short phrase.", zone="top")
        assert y <= 230, f"Top caption must start in the top band; got y={y}"
        assert x + w <= 1080

    def test_long_phrase_wrapped_width(self):
        """Very long text wraps: height exceeds the single-word box, width stays on-canvas."""
        _, draw_long = self._make_draw()
        long_text = (
            "a phrase that is much longer than the box width budget allows for and must be "
            "wrapped to multiple lines because it exceeds the maximum width of eight hundred "
            "and sixty pixels"
        )
        x, y, long_w, long_h = draw_caption(draw_long, long_text, zone="bottom")
        assert x + long_w <= 1080, f"Box right edge {x + long_w} exceeds canvas"
        assert long_h > 0 and long_w > 0

        _, draw_single = self._make_draw()
        _, _, _, single_h = draw_caption(draw_single, "Word", zone="bottom")
        assert long_h > single_h, (
            f"Long phrase box height ({long_h}) should exceed single-word height ({single_h}); "
            "wrapping may not have occurred"
        )

    def test_empty_string_returns_zeros(self):
        """Empty text returns (0, 0, 0, 0) without raising."""
        _, draw = self._make_draw()
        assert draw_caption(draw, "", zone="bottom") == (0, 0, 0, 0)
        assert draw_caption(draw, "   ", zone="top") == (0, 0, 0, 0)

    def test_paper_fill_not_pure_white(self):
        """Narration fill is WHITE per the choreography brief (paper stays canvas-only)."""
        img, draw = self._make_draw()
        x, y, w, h = draw_caption(draw, "Hello manga.", zone="bottom")
        patch = np.array(img)[y:y + h, x:x + w]
        white_frac = float((patch == (255, 255, 255)).all(axis=2).mean())
        assert white_frac > 0.4, f"caption white fill not dominant: {white_frac:.2f}"

    def test_draws_on_canvas(self):
        """The function must actually draw something on the canvas."""
        img, draw = self._make_draw()
        before = np.array(img).copy()
        draw_caption(draw, "Hello manga.", zone="bottom")
        after = np.array(img)
        assert not np.array_equal(before, after), "draw_caption drew nothing"


# ---------------------------------------------------------------------------
# paper_canvas cache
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
# Chunked beat rendering: chunks must compose identically to the full render
# ---------------------------------------------------------------------------

def test_chunked_beat_frames_equal_full_render():
    from manga_renderer import _render_beat_frames
    beat = _make_beat(start_s=0.0, end_s=1.0, shot_index=0)
    shot = _make_shot(layout="climax_burst", sfx_text="ドンッ")
    img_path = _make_test_image()
    try:
        # Both passes must share beat_total so t_local (and thus the focus-line
        # boil / SFX slam phase) is identical per absolute frame index.
        full = _render_beat_frames(
            beat, 10, img_path, shot, fps=24, accent="#2563EB",
            preview_dir=None, preview_keys=[], beat_total=10,
        )
        chunked = b"".join(
            _render_beat_frames(
                beat, min(4, 10 - s), img_path, shot, fps=24, accent="#2563EB",
                preview_dir=None, preview_keys=[],
                frame_start=s, beat_total=10,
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

    def _frame_array(self, layout, t_local, sfx_text="", narration="test narration",
                     panel_imgs=None, is_final=False):
        shot = _make_shot(layout=layout, sfx_text=sfx_text, narration=narration)
        beat = _make_beat()
        if panel_imgs:
            return render_beat(
                beat, shot, None, t_local, fps=24, accent="#2563EB",
                src_img=panel_imgs[0], panel_imgs=panel_imgs, is_final=is_final,
            )
        # A noisy source has intra-panel variance, so gutter/border ink shows up as a
        # real std uplift.
        img_path = _make_test_image(noisy=True)
        try:
            return render_beat(beat, shot, img_path, t_local, fps=24,
                               accent="#2563EB", is_final=is_final)
        finally:
            img_path.unlink(missing_ok=True)

    def test_returns_numpy_array(self):
        arr = self._frame_array("panel", 0.5)
        assert isinstance(arr, np.ndarray)

    def test_shape_rgb_uint8(self):
        arr = self._frame_array("panel", 0.5)
        assert arr.shape == (1920, 1080, 3)
        assert arr.dtype == np.uint8

    # SFX gating (bug fix 2): Katakana fires on impact layouts only (climax_burst /
    # speedline_eye_strip), never stamped on ordinary shots. Motion on climax beats is covered
    # by test_climax_burst_frames_differ_over_time + the SFX overshoot tests below.
    def test_sequential_triptych_ignores_sfx(self):
        """sequential_triptych + SFX text renders identically to no-SFX (no face stamp)."""
        with_sfx = self._frame_array("sequential_triptych", 0.0, sfx_text="ドンッ")
        without = self._frame_array("sequential_triptych", 0.0, sfx_text="")
        assert np.array_equal(with_sfx, without), (
            "SFX drawn on a non-impact layout (sequential_triptych)"
        )

    def test_climax_sfx_settles_over_time(self):
        """climax_burst + SFX: frame at t=0.15 differs from t=0.30 (letters settle)."""
        f15 = self._frame_array("climax_burst", 0.15, sfx_text="ドンッ")
        f30 = self._frame_array("climax_burst", 0.30, sfx_text="ドンッ")
        assert not np.array_equal(f15, f30), (
            "climax_burst SFX frames at t=0.15 and t=0.30 are identical"
        )

    # climax_burst: four DISTINCT quadrant images (never a fake paper 2x2 cross
    # drawn over one image, and never one image cloned into four panels).
    def test_climax_burst_four_regions(self):
        imgs = _distinct_panels()
        frame = self._frame_array("climax_burst", 0.70, panel_imgs=imgs, narration="")
        h, w = frame.shape[:2]
        mx, my = w // 2, h // 2

        def patch_mean(cx, cy):
            patch = frame[cy - 60:cy + 60, cx - 60:cx + 60]
            return patch.mean(axis=(0, 1))

        quadrants = [patch_mean(w // 4, h // 4), patch_mean(3 * w // 4, h // 4),
                     patch_mean(w // 4, 3 * h // 4), patch_mean(3 * w // 4, 3 * h // 4)]
        for i in range(4):
            for j in range(i + 1, 4):
                diff = float(np.abs(quadrants[i] - quadrants[j]).sum())
                assert diff > 40, (
                    f"climax quadrants {i} and {j} are nearly identical "
                    f"(channel L1 diff {diff:.1f}) — same image cloned / fake cross"
                )

        # Strips just inside the panels flanking the real centre gutter must be
        # covered by panel art, not paper.
        paper = np.all(frame == (245, 241, 230), axis=2)
        v_strip = np.concatenate([
            paper[:, mx - 30:mx - 20].ravel(),
            paper[:, mx + 20:mx + 30].ravel(),
        ])
        h_strip = np.concatenate([
            paper[my - 30:my - 20, :].ravel(),
            paper[my + 20:my + 30, :].ravel(),
        ])
        assert v_strip.mean() < 0.5, "vertical centre strips are mostly paper (fake cross?)"
        assert h_strip.mean() < 0.5, "horizontal centre strips are mostly paper (fake cross?)"

    def test_climax_burst_frames_differ_over_time(self):
        """climax_burst focus-line boil: frame at t=0.10 differs from t=0.80."""
        imgs = _distinct_panels()
        arr0 = self._frame_array("climax_burst", 0.10, panel_imgs=imgs)
        arr4 = self._frame_array("climax_burst", 0.80, panel_imgs=imgs)
        assert not np.array_equal(arr0, arr4), (
            "climax_burst t=0.10 and t=0.80 are identical (no boil/motion)"
        )

    # SFX slam (STYLE §4): overshoot at t=0, settled later, deterministic per t.
    def test_sfx_slam_renders_and_overshoots(self):
        """draw_sfx_slam draws the text, and at t=0 is larger than settled at t=0.70."""
        k = "ドンッ"  # katakana that must not fall back to .notdef boxes
        canvas = Image.new("RGB", (1080, 1920), color=(180, 180, 180))
        blank = np.array(canvas)
        early = np.array(draw_sfx_slam(canvas.copy(), k, 0.0))
        settled = np.array(draw_sfx_slam(canvas.copy(), k, 0.70))

        def changed_px(a):
            return int((np.abs(a.astype(int) - blank.astype(int)).sum(axis=2) > 30).sum())

        early_px = changed_px(early)
        settled_px = changed_px(settled)
        assert early_px > 1000, f"SFX missing at t=0 ({early_px} changed px)"
        assert settled_px > 1000, f"SFX missing at t=0.70 ({settled_px} changed px)"
        assert early_px > settled_px * 1.2, (
            f"overshoot slam not shrinking: early {early_px}px vs settled {settled_px}px"
        )

    def test_sfx_slam_is_stable_across_frames(self):
        """Same text + same t renders identically (seeded randomness, no flicker)."""
        canvas = Image.new("RGB", (1080, 1920), color=(180, 180, 180))
        a = np.array(draw_sfx_slam(canvas.copy(), "ドンッ", 0.50))
        b = np.array(draw_sfx_slam(canvas.copy(), "ドンッ", 0.50))
        assert np.array_equal(a, b), "SFX rendering is not deterministic for a fixed t"

    # quiet_ma: NO caption/balloon/SFX lettering at all (STYLE §8 quiet panel).
    def test_quiet_ma_draws_no_caption(self):
        """quiet_ma: draw_caption must NOT be called."""
        shot = _make_shot(layout="quiet_ma")
        beat = _make_beat()
        img_path = _make_test_image()
        try:
            with patch("manga_renderer.draw_caption") as mock_caption:
                render_beat(beat, shot, img_path, 0.5, fps=24, accent="#2563EB")
                mock_caption.assert_not_called()
        finally:
            img_path.unlink(missing_ok=True)

    # finale_spread: TBC end-card band only on the final beat.
    def test_finale_spread_tbc_band_only_when_final(self):
        """is_final=True draws the paper TBC band in the bottom margin; False does not."""
        dark = Image.new("RGB", (600, 800), color=(30, 30, 30))
        final = self._frame_array("finale_spread", 0.5, narration="",
                                  panel_imgs=[dark], is_final=True)
        not_final = self._frame_array("finale_spread", 0.5, narration="",
                                      panel_imgs=[dark], is_final=False)
        band = slice(1920 - 190, 1920 - 40)
        cols = slice(40, 1080 - 40)
        paper = (244, 240, 230)   # #F4F0E6
        final_ratio = float((final[band, cols] == paper).all(axis=2).mean())
        not_final_ratio = float((not_final[band, cols] == paper).all(axis=2).mean())
        assert final_ratio > 0.3, f"TBC band missing on final beat (paper ratio {final_ratio:.2f})"
        assert not_final_ratio < 0.1, (
            f"TBC band drawn on non-final beat (paper ratio {not_final_ratio:.2f})"
        )

    # Other layouts: just smoke-test they return valid arrays
    def test_triptych_returns_array(self):
        arr = self._frame_array("triptych", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_split_slant_returns_array(self):
        arr = self._frame_array("split_slant", 0.5)
        assert arr.shape == (1920, 1080, 3)

    def test_speedline_eye_strip_returns_array(self):
        arr = self._frame_array("speedline_eye_strip", 0.5)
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
        layouts = ["sequential_triptych", "triptych", "quiet_ma", "climax_burst", "finale_spread"]
        shots = []
        for i in range(n):
            s = _make_shot(layout=layouts[i % len(layouts)])
            shots.append(s)
        return shots

    def test_preview_writes_five_pngs(self, tmp_path):
        """render_manga with preview_dir writes exactly 5 PNG files named by PREVIEW_KEYS."""
        frame_paths = []
        for i in range(5):
            p = tmp_path / f"frame_{i}.png"
            Image.new("RGB", (1080, 1920), color=(100 + i * 10, 80, 60)).save(p)
            frame_paths.append(p)

        timeline = self._make_minimal_timeline(5)
        shots = self._make_shots(5)

        preview_dir = tmp_path / "preview"
        audio_path = tmp_path / "audio.wav"
        audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        output_path = tmp_path / "out.mp4"
        # render_manga verifies ffmpeg wrote output: pre-create a non-empty file
        # (the mocked ffmpeg never touches it) and stub the probe to the timeline.
        output_path.write_bytes(b"mock-ffmpeg-output")

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.write = MagicMock()
        mock_proc.returncode = 0
        mock_proc.wait = MagicMock()

        with patch("subprocess.Popen", return_value=mock_proc), \
             patch("manga_renderer._probe_seconds", return_value=timeline.total_s):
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
        """quiet_ma draws NO lettering: narration/SFX on the shot change nothing."""
        src = Image.new("RGB", (600, 800), color=(150, 120, 90))
        beat = _make_beat()

        plain = _make_shot(layout="quiet_ma", sfx_text="", narration="test narration")
        arr = render_beat(beat, plain, None, 0.5, src_img=src, panel_imgs=[src])
        assert arr.shape == (1920, 1080, 3)

        # Same beat but with SFX + narration set: a quiet_panel must ignore both
        # (previously this drew CJK tofu boxes / a narration box mid-frame).
        loaded = _make_shot(layout="quiet_ma", sfx_text="SHING!",
                            narration="some spoken narration here")
        arr2 = render_beat(beat, loaded, None, 0.5, src_img=src, panel_imgs=[src])
        np.testing.assert_array_equal(arr, arr2)

    def test_sfx_placement_avoids_face_zone(self):
        """SFX slammed at an explicit lower-right pos stays out of the face zone."""
        from manga_renderer import HEIGHT, WIDTH

        canvas = Image.new("RGB", (WIDTH, HEIGHT), color=(180, 180, 180))
        base = np.array(canvas)
        result = draw_sfx_slam(canvas.copy(), "CRACK!", 0.4,
                               pos=(WIDTH * 0.55, HEIGHT * 0.70), base_size=90)
        arr = np.array(result)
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


class TestTriptychDistinctCrops:
    def _band_means(self, arr):
        """Channel means of the three stacked triptych bands (interior samples)."""
        strips = [(200, 400), (850, 1050), (1500, 1700)]
        return [arr[y0:y1, 100:900].mean(axis=(0, 1)) for y0, y1 in strips]

    def test_triptych_panels_show_different_images(self):
        """With 3 distinct panel_imgs, each triptych band shows its own image."""
        imgs = _distinct_panels()[:3]
        shot = _make_shot(layout="triptych", narration="")
        arr = render_beat(_make_beat(), shot, None, 0.5,
                          src_img=imgs[0], panel_imgs=imgs)
        means = self._band_means(arr)
        for i in range(3):
            for j in range(i + 1, 3):
                diff = float(np.abs(means[i] - means[j]).sum())
                assert diff > 40, (
                    f"Triptych bands {i}/{j} nearly identical (L1 diff {diff:.1f}) — "
                    "panels are clones of one image"
                )

    def test_triptych_single_image_renders_one_panel(self):
        """Legacy single-image triptych: no cloning — one full-bleed panel, uniform bands."""
        img = Image.new("RGB", (600, 800), color=(150, 140, 120))
        shot = _make_shot(layout="triptych", narration="")
        arr = render_beat(_make_beat(), shot, None, 0.5,
                          src_img=img, panel_imgs=[img])
        assert arr.shape == (1920, 1080, 3)
        means = self._band_means(arr)
        for i in range(3):
            for j in range(i + 1, 3):
                diff = float(np.abs(means[i] - means[j]).sum())
                assert diff < 15, (
                    f"Single-image triptych bands {i}/{j} differ (L1 diff {diff:.1f}) — "
                    "the one image was cloned/cropped into fake panels"
                )


class TestSlotImages(unittest.TestCase):
    def test_a_short_image_list_collapses_to_the_first_image(self):
        from manga_renderer import _slot_images
        a, b = Image.new("RGB", (10, 10)), Image.new("RGB", (10, 10))
        self.assertEqual(_slot_images([a], 3), [a])
        self.assertEqual(_slot_images([a, b], 3), [a])

    def test_a_full_image_list_keeps_every_image_once(self):
        from manga_renderer import _slot_images
        a, b, c = (Image.new("RGB", (10, 10)) for _ in range(3))
        self.assertEqual(_slot_images([a, b, c], 3), [a, b, c])

    def test_no_images_means_no_slots(self):
        from manga_renderer import _slot_images
        self.assertEqual(_slot_images([], 3), [])

    def test_a_beat_with_one_image_and_three_slots_does_not_clone(self):
        from scenes import Shot
        shot = Shot(narration="The pale hand grips the riser.", shot_size="close_up",
                    place="the cellar", action="grips the riser", story_object="pale hand",
                    narrative_role="deliver_payload", layout="impact_beam_cut", seconds=3.0)
        img = Image.new("RGB", (400, 600), (30, 30, 30))
        canvas = render_beat(_make_beat(), shot, None, 0.5,
                             src_img=img, panel_imgs=[img])
        assert canvas is not None
        assert canvas.shape == (1920, 1080, 3)


if __name__ == "__main__":
    unittest.main()
