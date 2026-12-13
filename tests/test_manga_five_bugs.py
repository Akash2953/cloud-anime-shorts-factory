import types

import sys
sys.path.insert(0, '.')
import numpy as np
import pytest
from PIL import Image
import manga_renderer as mr


def _gradient():
    arr = np.zeros((mr.HEIGHT, mr.WIDTH, 3), dtype=np.uint8)
    for y in range(mr.HEIGHT):
        arr[y, :] = int(255 * y / mr.HEIGHT)
    return Image.fromarray(arr, 'RGB')


class _Beat:
    narration = 'A short spoken line.'
    shot_index = 0


class _Shot:
    def __init__(self, layout='panel', sfx_text='', narration='A short spoken line.'):
        self.layout = layout
        self.sfx_text = sfx_text
        self.narration = narration


def _four_panels():
    """Four panels whose screentones pairwise differ strongly (no cloning)."""
    colors = [(200, 30, 30), (25, 25, 25), (60, 70, 80), (140, 130, 120)]
    return [Image.new('RGB', (600, 800), color=c) for c in colors]


def test_character_pool_has_no_headphones_or_hoodie_tokens():
    import scenes
    blob = ' '.join(' '.join(row) for row in scenes._CHARACTER_POOL).lower()
    assert 'headphone' not in blob
    assert 'hoodie' not in blob
    assert 'earphone' not in blob


def test_stored_arc_signature_is_migrated_to_era_costume():
    import scenes
    migrated = scenes.migrate_character_signature(
        'a girl in a grey hooded poncho with headphones around the neck',
        'historical samurai',
    )
    low = migrated.lower()
    assert 'headphone' not in low
    assert 'hooded poncho' not in low
    assert scenes.genre_costume('historical samurai') in migrated


def test_hero_stack_panels_are_distinct_and_fill_canvas():
    # hero_stack with 4 distinct panel images: bands differ, centre covered,
    # paper only in gutters/borders.
    arr = mr.render_beat(types.SimpleNamespace(shot_index=0, narration=''),
                         _Shot(layout='hero_stack', narration=''), None, 0.5,
                         src_img=_four_panels()[0], panel_imgs=_four_panels())
    bands = [(200, 400), (750, 950), (1300, 1500), (1750, 1900)]
    means = [arr[y0:y1, 100:900].mean(axis=(0, 1)) for y0, y1 in bands]
    for i in range(4):
        for j in range(i + 1, 4):
            diff = float(np.abs(means[i] - means[j]).sum())
            assert diff > 40, f'hero_stack bands {i}/{j} identical-ish (L1 {diff:.1f}); panels cloned'

    paper_ratio = float(np.mean(np.all(arr == mr.PAPER_COLOR, axis=2)))
    assert paper_ratio < 0.25

    # Centre is panel art, not paper.
    centre = arr[mr.HEIGHT // 2 - 30:mr.HEIGHT // 2 + 30, 100:900]
    centre_paper = float(np.mean(np.all(centre == mr.PAPER_COLOR, axis=2)))
    assert centre_paper < 0.35


def test_climax_no_longer_draws_fake_2x2_cross():
    # With 4 distinct panels the centre row/column strips are panel art,
    # not the paper cross the old implementation drew over one image.
    panels = _four_panels()
    out = mr.render_beat(_Beat(), _Shot(layout='impact_beam_cut', narration=''), None, 0.9,
                         src_img=panels[0], panel_imgs=panels)
    paper = np.all(out == mr.PAPER_COLOR, axis=2)
    # Vertical centre gutter and horizontal centre gutter of old cross must not be
    # mostly paper; small values are acceptable at normal panel borders.
    vertical = paper[:, mr.WIDTH // 2 - 4:mr.WIDTH // 2 + 5].mean()
    horizontal = paper[mr.HEIGHT // 2 - 4:mr.HEIGHT // 2 + 5, :].mean()
    assert vertical < 0.35
    assert horizontal < 0.35
    # And the four quadrant centres show their OWN panels (screened).
    q_means = []
    for cx, cy in [(mr.WIDTH // 4, mr.HEIGHT // 4), (3 * mr.WIDTH // 4, mr.HEIGHT // 4),
                   (mr.WIDTH // 4, 3 * mr.HEIGHT // 4), (3 * mr.WIDTH // 4, 3 * mr.HEIGHT // 4)]:
        q_means.append(out[cy - 40:cy + 40, cx - 40:cx + 40].mean(axis=(0, 1)))
    for i in range(4):
        for j in range(i + 1, 4):
            assert float(np.abs(q_means[i] - q_means[j]).sum()) > 40, (
                f'climax quadrants {i}/{j} identical-ish — same image in every quadrant'
            )


def test_quiet_ma_draws_no_sfx_and_routes_sfx_through_sfx_font(monkeypatch):
    # Silent beats draw a vertical シーン in the margin (brief §2.8), NOT a
    # horizontal slam. The font probe should only be called for the vertical SFX.
    calls = []
    real = mr._probe_sfx_font

    def spy(size):
        calls.append(size)
        return real(size)

    monkeypatch.setattr(mr, '_probe_sfx_font', spy)
    src = Image.fromarray(np.full((mr.HEIGHT, mr.WIDTH, 3), 180, dtype=np.uint8), 'RGB')
    out = mr.render_beat(_Beat(), _Shot(layout='silent_beat', sfx_text='シーン'), None, 0.5,
                         src_img=src, panel_imgs=[src])
    assert out.shape == (mr.HEIGHT, mr.WIDTH, 3)
    # Vertical SFX uses the sfx font (probe called), but no horizontal slam.
    assert calls, 'silent_beat vertical SFX should use _probe_sfx_font'

    # The SFX slam itself routes every glyph through _probe_sfx_font.
    calls.clear()
    canvas = Image.new('RGB', (mr.WIDTH, mr.HEIGHT), color=(180, 180, 180))
    mr.draw_sfx_slam(canvas, 'スッ', 0.4)
    assert calls, 'draw_sfx_slam must route SFX through _probe_sfx_font'


def test_sfx_slam_is_clamped_with_padding():
    # Behavioral clamp: after the slam, changed ink stays >= SFX_PAD inside
    # every frame edge (the explicit pos deliberately targets the corner).
    canvas = Image.new('RGB', (mr.WIDTH, mr.HEIGHT), color=(200, 200, 200))
    base = np.array(canvas)
    out = mr.draw_sfx_slam(canvas.copy(), 'ドンッ', 0.4, pos=(0, 0), base_size=120)
    changed = np.any(np.array(out).astype(int) != base.astype(int), axis=2)
    assert changed.any(), 'SFX slam drew nothing'
    ys, xs = np.nonzero(changed)
    assert xs.min() >= mr.SFX_PAD - 2, f'SFX ink too close to left edge: x={xs.min()}'
    assert ys.min() >= mr.SFX_PAD - 2, f'SFX ink too close to top edge: y={ys.min()}'
    assert xs.max() <= mr.WIDTH - mr.SFX_PAD + 2, f'SFX ink too close to right edge: x={xs.max()}'
    assert ys.max() <= mr.HEIGHT - mr.SFX_PAD + 2, f'SFX ink too close to bottom edge: y={ys.max()}'


def test_finale_end_card_drawn_only_when_final():
    src = Image.fromarray(np.full((mr.HEIGHT, mr.WIDTH, 3), 40, dtype=np.uint8), 'RGB')
    band_rows = slice(mr.HEIGHT - 520, mr.HEIGHT - 90)
    band_cols = slice(mr.SFX_PAD, mr.WIDTH - mr.SFX_PAD)

    final = mr.render_beat(_Beat(), _Shot(layout='book_spread_finale', narration=''), None, 0.5,
                           src_img=src, panel_imgs=[src], is_final=True)
    # End-card band sits in the bottom margin: paper fill with ink border.
    final_band = final[band_rows, band_cols]
    paper_ratio = float(np.mean(np.all(final_band == mr.PAPER_COLOR, axis=2)))
    assert paper_ratio > 0.3

    not_final = mr.render_beat(_Beat(), _Shot(layout='book_spread_finale', narration=''), None, 0.5,
                               src_img=src, panel_imgs=[src], is_final=False)
    not_final_band = not_final[band_rows, band_cols]
    nf_ratio = float(np.mean(np.all(not_final_band == mr.PAPER_COLOR, axis=2)))
    assert nf_ratio < 0.1, f'TBC band drawn before the final beat (paper ratio {nf_ratio:.2f})'
