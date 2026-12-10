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


def _canvas():
    return Image.fromarray(np.full((mr.HEIGHT, mr.WIDTH, 3), 246, dtype=np.uint8), 'RGB')


class _Beat:
    narration = 'A short spoken line.'
    shot_index = 0


class _Shot:
    def __init__(self, layout='panel', sfx_text='', narration='A short spoken line.'):
        self.layout = layout
        self.sfx_text = sfx_text
        self.narration = narration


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


def test_cold_open_panels_are_distinct_and_fill_canvas():
    src = _gradient()
    early = np.array(mr._layout_cold_open(_canvas(), src, 0.0, mr.WIDTH, mr.HEIGHT))
    late = np.array(mr._layout_cold_open(_canvas(), src, 1.0, mr.WIDTH, mr.HEIGHT))

    def panel_mean(img, i):
        panel_h = mr.HEIGHT // 4
        y0 = i * panel_h + 18
        y1 = y0 + panel_h - 36
        return float(img[y0:y1, 60:-60].mean())

    means = [panel_mean(late, i) for i in range(4)]
    assert max(means) - min(means) > 20
    # No large empty paper field remains after all panels have slammed in.
    paper_ratio = float(np.mean(np.all(late == mr.PAPER_COLOR, axis=2)))
    assert paper_ratio < 0.25
    # Continuous drift: frame at t=1 differs from t=0.
    assert not np.array_equal(early, late)


def test_climax_no_longer_draws_fake_2x2_cross():
    src = _gradient()
    out = np.array(mr._layout_climax_burst(_canvas(), src, 0.9, mr.WIDTH, mr.HEIGHT, sfx_text=''))
    paper = np.all(out == mr.PAPER_COLOR, axis=2)
    # Vertical centre gutter and horizontal centre gutter of old cross must not be
    # mostly paper; small values are acceptable at normal panel borders.
    vertical = paper[:, mr.WIDTH // 2 - 4:mr.WIDTH // 2 + 5].mean()
    horizontal = paper[mr.HEIGHT // 2 - 4:mr.HEIGHT // 2 + 5, :].mean()
    assert vertical < 0.35
    assert horizontal < 0.35


def test_quiet_ma_uses_sfx_font_and_clamps_inside_frame(monkeypatch):
    calls = []
    real = mr._probe_sfx_font

    def spy(size):
        calls.append(size)
        return real(size)

    monkeypatch.setattr(mr, '_probe_sfx_font', spy)
    src = Image.fromarray(np.full((mr.HEIGHT, mr.WIDTH, 3), 180, dtype=np.uint8), 'RGB')
    out = mr._layout_quiet_ma(_canvas(), src, 'スッ', mr.WIDTH, mr.HEIGHT)
    arr = np.array(out)
    base = np.array(mr.cover_crop(src, mr.WIDTH, mr.HEIGHT))
    assert calls, 'quiet_ma must route SFX through _probe_sfx_font'
    # SFX occupies the lower band; rain streaks are 1-2px wide, lettering is a
    # dense blob. Measure ink-ink pixels (sprites are ink/paper on mid base).
    ink = (arr[:, :, 0].astype(int) < 80) & (arr[:, :, 1].astype(int) < 80)
    band = ink[int(mr.HEIGHT * 0.55):, :]
    ys, xs = np.nonzero(band)
    assert len(xs) > 100, 'SFX lettering not found in lower band'
    assert xs.min() >= mr.SFX_PAD - 3
    assert xs.max() < mr.WIDTH - mr.SFX_PAD + 3
    assert ys.min() >= 0  # already below the 55% face-zone boundary


def test_climax_sfx_is_clamped_with_padding():
    # The clamp helper must keep any SFX box >= SFX_PAD inside every edge,
    # including oversized text and post-jitter positions.
    x, y = mr._clamp_sfx_pos(mr.WIDTH, mr.HEIGHT, mr.WIDTH, mr.HEIGHT, 300, 120)
    assert x + 300 <= mr.WIDTH - mr.SFX_PAD
    assert y + 120 <= mr.HEIGHT - mr.SFX_PAD
    x, y = mr._clamp_sfx_pos(-500, -500, mr.WIDTH, mr.HEIGHT, 300, 120)
    assert x >= mr.SFX_PAD and y >= mr.SFX_PAD
    # And the climax SFX path must route through the clamp helper (both the
    # initial placement and the post-jitter placement), never raw coordinates.
    import inspect
    src_text = inspect.getsource(mr._layout_climax_burst)
    assert src_text.count('_clamp_sfx_pos(') >= 2
    assert 'SFX_PAD' in inspect.getsource(mr._clamp_sfx_pos)

@pytest.mark.parametrize('layout', ['panel', 'cold_open', 'quiet_ma', 'climax_burst', 'finale'])
def test_narration_box_drawn_on_every_layout(layout):
    src = _gradient()
    out = mr.render_beat(_Beat(), _Shot(layout=layout), None, 0.2,
                         src_img=src, accent='#2563EB')
    assert np.any(np.all(out[1150:1450, 24:900] == (255, 255, 255), axis=2))


def test_motion_overlay_changes_frame_over_time():
    src = _gradient()
    early = mr._layout_quiet_ma(_canvas(), src, '', mr.WIDTH, mr.HEIGHT, t_local=0.0)
    late = mr._layout_quiet_ma(_canvas(), src, '', mr.WIDTH, mr.HEIGHT, t_local=0.8)
    assert not np.array_equal(np.array(early), np.array(late))


def test_finale_end_card_drawn():
    src = _gradient()
    out = mr.render_beat(_Beat(), _Shot(layout='finale'), None, 0.2,
                         src_img=src, accent='#2563EB')
    # End-card band sits in the bottom margin: paper fill with ink border.
    band = out[mr.HEIGHT - 190:mr.HEIGHT - mr.SFX_PAD, mr.SFX_PAD:mr.WIDTH - mr.SFX_PAD]
    paper_ratio = float(np.mean(np.all(band == mr.PAPER_COLOR, axis=2)))
    assert paper_ratio > 0.3
