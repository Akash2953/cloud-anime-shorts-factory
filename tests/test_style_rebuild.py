"""STYLE.md rebuild contracts: panels, screentone, lettering, pacing, voice, audio.

These pin the decided behavior (paper #F3F0E8, hybrid panels[] capped ~duration/3,
genre-matched voice, gaps 0.25-0.45, VO chain). Written before the implementation.
"""

import unittest

import numpy as np
from PIL import Image


# ---------------------------------------------------------------- constants

class TestPureBlackAndWhite(unittest.TestCase):
    def test_style_suffix_states_no_colour_and_renderer_only_accent(self):
        from scenes import STYLE
        low = STYLE.lower()
        self.assertNotIn("spot-colour", low)
        self.assertNotIn("spot-color", low)
        self.assertNotIn("pure red", low)
        self.assertIn("no colour", low)
        self.assertIn("renderer", low)

    def test_the_character_sheet_carries_no_colour_word(self):
        from scenes import character_sheet, make_character
        for seed in ("arc-1", "arc-2", "2026-12-11"):
            sheet = character_sheet(make_character(seed), "").lower()
            for word in ("red", "blue", "grey", "green", "pink", "purple", "brown",
                         "navy", "crimson"):
                self.assertNotIn(word, sheet, (seed, word))

    def test_no_genre_look_names_a_colour(self):
        from scenes import GENRES
        from colour_scrub import find_colour_terms
        for g in GENRES:
            self.assertEqual(find_colour_terms(g.look), [], (g.name, g.look))


class TestStyleConstants(unittest.TestCase):
    def test_paper_ink_accent_single_source(self):
        import manga_renderer as mr
        self.assertEqual(mr.PAPER_COLOR, (244, 240, 230))   # #F4F0E6 (brief overrides STYLE.md)
        self.assertEqual(mr.INK_COLOR, (20, 20, 24))        # #141418
        self.assertEqual(mr.ACCENT_COLOR, "#F03C1E")
        self.assertEqual(mr.BORDER_WIDTH, 4)
        self.assertGreaterEqual(mr.PANEL_GUTTER, 18)

    def test_no_legacy_accent_systems(self):
        import scenes
        self.assertFalse(hasattr(scenes, "next_accent"))


# ---------------------------------------------------------------- Panel model

class TestPanelModel(unittest.TestCase):
    def _shot(self, **kw):
        from scenes import Shot
        base = dict(narration="She raises the lantern. The flame bends sideways in the wind.",
                    shot_size="medium", place="a flooded alley",
                    action="she raises the lantern", story_object="paper lantern",
                    narrative_role="build_tension", seconds=3.0)
        base.update(kw)
        return Shot(**base)

    def test_default_single_panel_derived(self):
        panels = self._shot().panels_list()
        self.assertEqual(len(panels), 1)
        self.assertEqual(panels[0].role, "hero")
        self.assertIn("lantern", panels[0].narration)

    def test_panels_round_trip_through_dict(self):
        from scenes import Shot, Panel
        shot = self._shot(panels=[Panel(role="hero", narration="A.", speaker="MIRA",
                                         sfx_text="ドンッ", camera="slow_push"),
                                  Panel(role="support", narration="B.")])
        restored = Shot.from_dict(shot.as_dict())
        self.assertEqual(len(restored.panels_list()), 2)
        self.assertEqual(restored.panels_list()[0].speaker, "MIRA")
        self.assertEqual(restored.panels_list()[0].sfx_text, "ドンッ")

    def test_old_state_without_panels_loads(self):
        from scenes import Shot
        d = self._shot().as_dict()
        d.pop("panels", None)
        shot = Shot.from_dict(d)
        self.assertEqual(len(shot.panels_list()), 1)

    def test_layout_names_are_page_grammar(self):
        from scenes import LAYOUTS, default_layout
        self.assertEqual(LAYOUTS, ("intro_montage", "title_hero_split", "pip_inset",
                                   "sequential_triptych", "asymmetric_split",
                                   "speedline_eye_strip", "impact_beam_cut", "silent_beat",
                                   "book_spread_finale", "panel"))
        self.assertEqual(default_layout("establish_context"), "title_hero_split")
        self.assertEqual(default_layout("resolution"), "book_spread_finale")
        self.assertEqual(default_layout("emotional_beat"), "silent_beat")
        self.assertEqual(default_layout("deliver_payload"), "impact_beam_cut")
        self.assertEqual(default_layout("introduce_subject"), "pip_inset")
        self.assertEqual(default_layout("evidence"), "sequential_triptych")
        self.assertEqual(default_layout("build_tension"), "asymmetric_split")

    def test_speaker_field_defaults_narrator(self):
        from scenes import Panel
        self.assertEqual(Panel().speaker, "")
        self.assertEqual(Panel().role, "hero")


# ---------------------------------------------------------------- pacing

class TestPacing(unittest.TestCase):
    def test_seconds_per_cut_is_a_five_second_beat(self):
        from scenes import SECONDS_PER_CUT, shots_for_duration
        self.assertEqual(SECONDS_PER_CUT, 5.5)
        self.assertEqual(shots_for_duration(55), 10)
        self.assertEqual(shots_for_duration(30), 6)
        self.assertLessEqual(shots_for_duration(120), 10)

    def test_words_per_line_fragment_budget(self):
        from scenes import words_for_duration, shots_for_duration
        per = words_for_duration(55) / shots_for_duration(55)
        self.assertTrue(10 <= per <= 18, f"~{per:.1f} words/beat")   # one complete sentence per beat

    def test_no_outro_loop_instruction(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        self.assertNotIn("looping back to its opening line", PLAN_SYSTEM_PROMPT_DETAILED)
        self.assertNotIn("answers or echoes the first", PLAN_SYSTEM_PROMPT_DETAILED)

    def test_plan_gaps_flags_caption_density_low(self):
        # Fragment-era floor: ~6 words/line is fine now (not a gap).
        from scenes import Shot, _plan_gaps
        shots = [Shot(narration="She lifts the lantern high.", shot_size="medium",
                      place="alley", action="raises lantern", story_object="lantern",
                      narrative_role="build_tension", seconds=2.5) for _ in range(6)]
        gaps = _plan_gaps("", shots, {1: "x"}, want=6)
        caption_gaps = [g for g in gaps if "caption" in g.lower()]
        self.assertEqual(caption_gaps, [])

    def test_plan_gaps_flags_missing_object_token(self):
        from scenes import Shot, _plan_gaps
        shots = [Shot(narration="Something happens somewhere far away completely unrelated.",
                      shot_size="medium", place="alley", action="raises the lantern",
                      story_object="paper lantern", narrative_role="build_tension",
                      seconds=2.5)]
        gaps = _plan_gaps("", shots, {1: "x"}, want=1)
        self.assertTrue(any("lantern" in g or "object" in g.lower() or "action" in g.lower()
                            for g in gaps), gaps)


# ---------------------------------------------------------------- character sheet

class TestCharacterSheet(unittest.TestCase):
    def test_character_sheet_has_face_hair_outfit(self):
        from scenes import character_sheet, make_character
        sheet = character_sheet(make_character("arc-x"), "historical samurai")
        low = sheet.lower()
        self.assertTrue(any(w in low for w in ("hair", "bob", "ponytail", "black hair",
                                               "brown hair", "short hair", "long hair",
                                               "topknot", "braid")), sheet)
        self.assertTrue(any(w in low for w in ("kimono", "haori", "hakama", "coat",
                                               "jacket", "robe", "uniform", "apron",
                                               "dress", "armor", "armour", "cloak")), sheet)
        self.assertNotIn("headphone", low)
        self.assertNotIn("hoodie", low)

    def test_sheet_prepended_in_anchor_prompt(self):
        from scenes import anchor_prompt, character_sheet, make_character
        sig = make_character("arc-x")
        sheet = character_sheet(sig, "")
        out = anchor_prompt("a flooded alley at night", True, sig, "")
        self.assertTrue(out.startswith(sheet[:40]), out[:120])
        # idempotent on re-anchor
        self.assertEqual(anchor_prompt(out, True, sig, ""), out)

    def test_insert_keeps_sheet_not_stripped(self):
        from scenes import anchor_prompt, character_sheet, make_character
        sig = make_character("arc-x")
        out = anchor_prompt("an extreme close-up of a lantern", False, sig, "")
        self.assertIn(character_sheet(sig, "")[:30], out)

    def test_genre_costumes_cover_all_genres(self):
        from scenes import GENRES, genre_costume
        for g in GENRES:
            self.assertTrue(genre_costume(g.name), g.name)


# ---------------------------------------------------------------- screentone prep

class TestCleanInkPrep(unittest.TestCase):
    """Bug fix 1/5: no global halftone/dither and no red-key post filter.

    Panels arrive as clean high-contrast ink art (the prompt asks for it); the prep
    only cover-crops to display size and composites onto warm paper #F5F1E6.
    """

    def _img(self, color, size=(800, 600)):
        return Image.new("RGB", size, color)

    def test_flat_midgrey_stays_smooth_not_dotted(self):
        from manga_prep import clean_panel
        out = np.array(clean_panel(self._img((128, 128, 128), (320, 320)), 320, 320))
        unique = {tuple(int(c) for c in px) for px in out.reshape(-1, 3)[::101]}
        self.assertEqual(unique, {(128, 128, 128)})

    def test_red_source_passes_through_without_spot_remap(self):
        from manga_prep import clean_panel
        img = self._img((190, 190, 190), (200, 200))
        px = img.load()
        for y in range(60, 140):
            for x in range(60, 140):
                px[x, y] = (255, 0, 0)
        out = np.array(clean_panel(img, 200, 200))
        self.assertEqual(tuple(int(c) for c in out[100, 100]), (255, 0, 0))
        self.assertFalse(((out == (240, 60, 30)).all(axis=2)).any())

    def test_display_size_without_tone_quantisation(self):
        from manga_prep import clean_panel
        out = clean_panel(self._img((190, 190, 190), (900, 900)), 320, 320)
        self.assertEqual(out.size, (320, 320))
        arr = np.array(out)
        self.assertTrue(((arr == (190, 190, 190)).all(axis=2)).all())

    def test_no_dot_screen_entry_points(self):
        import manga_prep
        import manga_renderer as mr
        self.assertFalse(hasattr(manga_prep, "screen_panel"))
        self.assertFalse(hasattr(mr, "ink_shader"))
        self.assertFalse(hasattr(mr, "halftone"))
        self.assertFalse(hasattr(mr, "_motion_overlay"))
        self.assertFalse(hasattr(mr, "_slash_and_shake"))


# ---------------------------------------------------------------- lettering

class TestLettering(unittest.TestCase):
    def _canvas(self):
        return Image.new("RGB", (1080, 1920), (243, 240, 232))

    def test_caption_in_safe_zone_top_or_bottom(self):
        import manga_renderer as mr
        canvas = self._canvas()
        from PIL import ImageDraw
        x, y, w, h = mr.draw_caption(ImageDraw.Draw(canvas), "She lifts the lantern high.", zone="bottom")
        self.assertTrue(y >= int(1920 * 0.80) or y + h <= int(1920 * 0.12) + h or y <= int(1920 * 0.12), (x, y, w, h))
        self.assertLessEqual(x + w, 1080)

    def test_caption_paper_fill_not_white(self):
        # Brief §1: narration boxes are WHITE #FFFFFF (canvas stays warm paper).
        import manga_renderer as mr
        from PIL import ImageDraw
        canvas = self._canvas()
        x, y, w, h = mr.draw_caption(ImageDraw.Draw(canvas), "Hello there world.", zone="top")
        arr = np.array(canvas)
        patch = arr[y:y + h, x:x + w]
        self.assertGreater(float((patch == (255, 255, 255)).all(axis=2).mean()), 0.4)

    def test_balloon_and_pill_for_named_speaker(self):
        import manga_renderer as mr
        from PIL import ImageDraw
        canvas = self._canvas()
        rect = mr.draw_balloon(ImageDraw.Draw(canvas), "Run!", anchor="top_right")
        self.assertIsNotNone(rect)
        pill = mr.draw_speaker_pill(ImageDraw.Draw(canvas), "MIRA", rect)
        self.assertIsNotNone(pill)

    def test_sfx_slam_per_letter_and_clamped(self):
        import manga_renderer as mr
        canvas = self._canvas()
        early = mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.0)
        late = mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.4)
        self.assertFalse(np.array_equal(np.array(early), np.array(late)))
        self.assertFalse(np.array_equal(np.array(early), np.array(self._canvas())))

    def test_sfx_is_small_corner_lettering_not_a_face_stamp(self):
        import manga_renderer as mr
        canvas = Image.new("RGB", (1080, 1920), (200, 200, 200))
        out = np.array(mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.4))
        changed = np.any(out != np.array(canvas), axis=2)
        ys, xs = np.nonzero(changed)
        self.assertTrue(changed.any())
        # 60% smaller than the old giant stamp: ink stays a small corner cluster.
        self.assertLess(int(changed.sum()), 25000)
        self.assertLess(float(xs.max() - xs.min()), 520)
        # Bottom-right above the caption zone (never the y=20% eye band).
        self.assertGreater(float(ys.min()), 1920 * 0.55)
        self.assertGreater(float(xs.mean()), 1080 * 0.55)
        self.assertGreaterEqual(int(xs.min()), mr.SFX_PAD)
        self.assertLessEqual(int(xs.max()), mr.WIDTH - mr.SFX_PAD)

    def test_sfx_only_on_impact_beats(self):
        import manga_renderer as mr
        base = Image.new("RGB", (300, 400), (150, 150, 150))
        # Ordinary layout with shot-level SFX only: never stamped (panel-level
        # sfx_text always fires, so use shot-level here to pin the gating).
        from scenes import Shot
        ordinary_shot = Shot(narration="", shot_size="medium", place="alley",
                             action="raises lantern", story_object="lantern",
                             narrative_role="build_tension", layout="panel",
                             sfx_text="ドンッ")
        ordinary = mr.render_beat(None, ordinary_shot, None, 0.5,
                                  src_img=base, panel_imgs=[base])
        plain_shot = Shot(narration="", shot_size="medium", place="alley",
                          action="raises lantern", story_object="lantern",
                          narrative_role="build_tension", layout="panel", sfx_text="")
        self.assertTrue(np.array_equal(
            ordinary, mr.render_beat(None, plain_shot, None, 0.5,
                                     src_img=base, panel_imgs=[base])))
        # Impact layout: SFX pops.
        impact = mr.render_beat(
            None, self._sfx_shot("impact_beam_cut", "ドンッ"), None, 0.5,
            src_img=base, panel_imgs=[base])
        self.assertFalse(np.array_equal(ordinary, impact))

    def _sfx_shot(self, layout, sfx):
        from scenes import Shot, Panel
        return Shot(narration="", shot_size="medium", place="alley",
                    action="raises lantern", story_object="lantern",
                    narrative_role="build_tension", layout=layout,
                    panels=[Panel(narration="", sfx_text=sfx)])

    def test_quiet_panel_has_no_lettering(self):
        from scenes import Shot, Panel
        import manga_renderer as mr
        shot = Shot(narration="none", shot_size="wide", place="roof", action="she waits",
                    story_object="no object", narrative_role="emotional_beat",
                    layout="silent_beat", panels=[Panel(narration="", sfx_text="")])
        img = Image.new("RGB", (200, 200), (128, 90, 40))
        arr = mr.render_beat(None, shot, None, 0.2, src_img=img, panel_imgs=[img])
        self.assertEqual(arr.shape, (1920, 1080, 3))


# ---------------------------------------------------------------- renderer layouts

class TestRendererLayouts(unittest.TestCase):
    def _shot(self, layout, **kw):
        from scenes import Shot
        base = dict(narration="She lifts the lantern.", shot_size="medium", place="alley",
                    action="raises lantern", story_object="lantern",
                    narrative_role="build_tension", layout=layout)
        base.update(kw)
        return Shot(**base)

    def _img(self, color):
        return Image.new("RGB", (600, 800), color)

    def test_triptych_uses_three_distinct_images(self):
        import manga_renderer as mr
        shot = self._shot("triptych")
        imgs = [self._img((200, 30, 30)), self._img((30, 200, 30)), self._img((30, 30, 200))]
        arr = mr.render_beat(None, shot, None, 0.5, src_img=imgs[0], panel_imgs=imgs)
        # Clean ink compositing passes each distinct image through untouched: the
        # bands must differ strongly — a cloned image would not.
        top = arr[100:400].mean(axis=(0, 1))
        mid = arr[800:1100].mean(axis=(0, 1))
        bot = arr[1500:1800].mean(axis=(0, 1))
        self.assertGreater(abs(top[0] - top[1]), 30)
        self.assertGreater(float(np.abs(top - mid).sum()), 40)
        self.assertGreater(float(np.abs(top - bot).sum()), 40)
        self.assertGreater(float(np.abs(mid - bot).sum()), 40)

    def test_chapter_header_on_first_beat_only(self):
        import manga_renderer as mr
        from scenes import Shot
        shot = Shot(narration="", shot_size="medium", place="alley",
                    action="raises lantern", story_object="lantern",
                    narrative_role="build_tension", layout="panel")
        img = self._img((120, 120, 120))
        first = mr.render_beat(None, shot, None, 0.5, src_img=img,
                               chapter_title="The Extra Step")
        later = mr.render_beat(None, shot, None, 0.5, src_img=img)
        header = slice(0, 110)
        self.assertFalse(np.array_equal(first[header], later[header]))
        # Accent bar is the one spot-colour element in the header band.
        accent = np.array([240, 60, 30])
        band = first[header]
        self.assertTrue(((band == accent).all(axis=2)).any())

    def test_single_image_still_renders_all_layouts(self):
        import manga_renderer as mr
        for layout in ("hero_stack", "split_slant", "triptych", "eye_push",
                       "quiet_ma", "climax_burst", "finale_spread", "panel"):
            shot = self._shot(layout)
            arr = mr.render_beat(None, shot, None, 0.5, src_img=self._img((120, 120, 120)))
            self.assertEqual(arr.shape, (1920, 1080, 3), layout)

    def test_tbc_only_on_final_beat(self):
        import manga_renderer as mr
        shot = self._shot("finale_spread")
        img = self._img((150, 150, 150))
        not_final = mr.render_beat(None, shot, None, 0.5, src_img=img, is_final=False)
        final = mr.render_beat(None, shot, None, 0.5, src_img=img, is_final=True)
        self.assertFalse(np.array_equal(not_final, final))

    def test_invert_flash_on_hard_cut(self):
        import manga_renderer as mr
        shot = self._shot("climax_burst")
        img = self._img((200, 200, 200))
        a = mr.render_beat(None, shot, None, 0.0, src_img=img, hard_cut=True)
        b = mr.render_beat(None, shot, None, 0.05, src_img=img, hard_cut=True)
        self.assertFalse(np.array_equal(a, b))  # flash frame differs from settled frame


# ---------------------------------------------------------------- gaps / audio chain

class TestAudioChainGaps(unittest.TestCase):
    def test_gap_window_025_045(self):
        import audio_mixer as am
        self.assertEqual((am.GAP_MIN_S, am.GAP_MAX_S), (0.25, 0.45))
        self.assertTrue(0.25 <= am.DEFAULT_GAP_S <= 0.45)

    def test_beat_span_is_clip_plus_pause_and_reported(self):
        """Bug fix 3: beat span = exact TTS clip duration + 0.30s pause; the
        measured clip durations and beat windows are printed for verification,
        and the tail pad starts only after the last clip ends."""
        import audio_mixer as am
        from scenes import Shot
        shots = [Shot(narration=f"Line {i} spoken here.", shot_size="medium",
                      place="alley", action="waits", story_object="no object",
                      narrative_role="build_tension") for i in range(3)]
        segs = [np.ones(24000, dtype=np.float32),
                np.ones(48000, dtype=np.float32) * 0.5,
                np.ones(12000, dtype=np.float32) * 0.25]
        tl = am.build_timeline(shots, segs)
        cursor = 0.0
        for beat, seg in zip(tl.beats, segs):
            clip = seg.size / am.SAMPLE_RATE
            self.assertAlmostEqual(beat.start_s, cursor, places=6)
            self.assertAlmostEqual(beat.end_s - beat.start_s, clip + 0.30, places=6)
            cursor = beat.end_s
        self.assertAlmostEqual(tl.total_s, cursor + 0.6, places=6)
        report = am.format_timing_report(tl, [s.speech for s in shots])
        self.assertIn("clip=1.000s", report)
        self.assertIn("beat=0.000-1.300s", report)
        self.assertIn("beat=1.300-3.600s", report)

    def test_vo_chain_in_mix_graphs(self):
        import audio_mixer as am
        from pathlib import Path
        g = am.mix_final(np.zeros(24000, dtype=np.float32),
                         np.zeros(24000, dtype=np.float32), Path("x.wav"), 1.0)
        for token in ("highpass", "equalizer=f=150", "acompressor", "loudnorm"):
            self.assertIn(token, g)
        g2 = am.mix_final(np.zeros(24000, dtype=np.float32),
                          np.zeros(24000, dtype=np.float32), None, 1.0)
        for token in ("highpass", "equalizer=f=150", "acompressor", "loudnorm"):
            self.assertIn(token, g2)

    def test_music_graph_has_vo_chain(self):
        import music
        g = music.mix_graph(10.0)
        for token in ("highpass", "equalizer=f=150", "acompressor"):
            self.assertIn(token, g)

    def test_fallback_bed_is_atmospheric_not_a_beep_loop(self):
        """Bug fix 5: the synth bed is a low drone + room tone/rain texture —
        no impulsive 8th-note pulses repeating at a fixed tempo."""
        import music
        from audio import SAMPLE_RATE
        bed = music.synthesize_ambient_bed(4.0)
        self.assertLess(float(np.max(np.abs(bed))), 0.95)
        tail = bed[int(3.0 * SAMPLE_RATE):]
        head = bed[:int(1.0 * SAMPLE_RATE)]
        self.assertFalse(np.allclose(head, tail, atol=1e-6))
        # Rain is filtered noise, never a full-scale impulse train.
        self.assertLess(float(np.percentile(np.abs(bed), 99.9)), 0.6)


# ---------------------------------------------------------------- panel pages

class TestPanelPages(unittest.TestCase):
    """Bug fix 4: planner shots derive alternating 1/2/3-panel pages."""

    def _shot(self, role="build_tension", layout="panel"):
        from scenes import Shot
        return Shot(narration="She lifts the lantern. The flame bends sideways.",
                    shot_size="medium", place="alley", action="raises lantern",
                    story_object="lantern", narrative_role=role, layout=layout)

    def test_an_ordinary_beat_derives_one_panel(self):
        hero = self._shot(role="build_tension")
        self.assertEqual(len(hero.panels_list()), 1)
        detail = self._shot(role="evidence")
        self.assertEqual(len(detail.panels_list()), 1)
        spread = self._shot(role="deliver_payload")
        self.assertEqual(len(spread.panels_list()), 1)
        self.assertEqual(spread.panels_list()[0].role, "hero")

    def test_only_named_layouts_derive_multi_panel_pages(self):
        trip = self._shot(role="evidence", layout="sequential_triptych")
        self.assertEqual(len(trip.panels_list()), 3)
        self.assertEqual([p.role for p in trip.panels_list()],
                         ["hero", "support", "insert"])
        beam = self._shot(role="deliver_payload", layout="impact_beam_cut")
        self.assertEqual(len(beam.panels_list()), 3)

    def test_multi_panel_fragments_split_the_line(self):
        panels = self._shot(role="evidence", layout="sequential_triptych").panels_list()
        self.assertTrue(panels[0].speech)
        self.assertEqual(" ".join(p.speech for p in panels if p.speech),
                         "She lifts the lantern. The flame bends sideways.")

    def test_caption_zone_keeps_bottom_text_clear(self):
        self.assertTrue(hasattr(__import__("manga_renderer"), "CAPTION_ZONE_Y"))


# ---------------------------------------------------------------- genre voice

class TestGenreVoice(unittest.TestCase):
    def test_dark_genre_stoic_slow(self):
        from scenes import voice_for_genre
        for genre in ("supernatural horror", "heist thriller", "historical samurai"):
            voice, speed = voice_for_genre(genre, "female", seed="arc-1")
            self.assertIn(voice, ("bm_george", "am_michael", "am_adam"), genre)
            # Brief wins: 1.0x everywhere; register comes from the stoic voice + mood music.
            self.assertEqual(speed, 1.0, (genre, speed))

    def test_light_genre_brighter(self):
        from scenes import voice_for_genre
        voice, speed = voice_for_genre("comedy", "female", seed="arc-1")
        self.assertTrue(voice.startswith("af_"), voice)
        self.assertTrue(0.96 <= speed <= 1.0, speed)

    def test_cta_demoted_for_dark(self):
        from scenes import cta_voice_for_genre
        narrator, npeed = "bm_george", 0.94
        voice, speed = cta_voice_for_genre("supernatural horror", narrator, npeed,
                                           configured="auto")
        self.assertEqual(voice, narrator)
        self.assertEqual(speed, npeed)

    def test_default_voices_cover_pools(self):
        import audio
        packed = set(audio.DEFAULT_VOICES)
        for pool in audio.VOICES_BY_GENDER.values():
            self.assertTrue(packed >= set(pool), set(pool) - packed)
        self.assertIn("am_adam", packed)


# ---------------------------------------------------------------- slideshow gone

class TestSlideshowGone(unittest.TestCase):
    def test_render_module_deleted(self):
        import importlib.util
        self.assertIsNone(importlib.util.find_spec("render"))

    def test_no_renderer_switch(self):
        import config
        cfg = config.load_config()
        self.assertNotIn("RENDERER", cfg)
        self.assertNotIn("MANGA_BW", cfg)
        import orchestrator
        self.assertFalse(hasattr(orchestrator, "resolve_renderer"))
        self.assertFalse(hasattr(orchestrator, "beat_track"))

    def test_captions_module_gone_thumbnail_ok(self):
        import importlib.util
        self.assertIsNone(importlib.util.find_spec("captions"))
        import thumbnail  # font helper now lives here; must import cleanly
        self.assertTrue(callable(thumbnail._resolve_font))


# ---------------------------------------------------------------- dynamic choreography

class TestDynamicChoreographyContracts(unittest.TestCase):
    """Phase 0 contracts for the dynamic-layout rebuild: layout migration, grouping,
    spot-color picker, and the new Shot/Panel choreography fields (round-trip)."""

    def test_old_layout_names_migrate_to_successors(self):
        from scenes import Shot
        base = dict(narration="She waits.", shot_size="medium", place="alley",
                    action="waits", story_object="no object",
                    narrative_role="build_tension")
        expected = {
            "cold_open": "intro_montage", "hero_stack": "sequential_triptych",
            "triptych": "sequential_triptych", "split_slant": "asymmetric_split",
            "eye_push": "speedline_eye_strip", "eye_insert": "speedline_eye_strip",
            "climax_burst": "impact_beam_cut", "quiet_ma": "silent_beat",
            "finale_spread": "book_spread_finale", "finale": "book_spread_finale",
            "panel": "panel", "bogus": "panel",
        }
        for old, new in expected.items():
            d = Shot(**base).as_dict()
            d["layout"] = old
            d.pop("layout_type", None)
            self.assertEqual(Shot.from_dict(d).layout, new, old)

    def test_layout_type_key_wins_over_legacy_layout_key(self):
        from scenes import Shot
        d = Shot(narration="She waits.", shot_size="medium", place="alley",
                 action="waits", story_object="no object",
                 narrative_role="build_tension").as_dict()
        d["layout"] = "panel"
        d["layout_type"] = "pip_inset"
        self.assertEqual(Shot.from_dict(d).layout, "pip_inset")

    def test_choreography_fields_round_trip(self):
        from scenes import Shot, Panel
        shot = Shot(narration="One sentence here now.", shot_size="wide", place="alley",
                    action="waits", story_object="lantern",
                    narrative_role="evidence", layout="sequential_triptych",
                    motion_type="ken_burns", fx_overlay=["speedlines"],
                    particles_kind="snow", particles_density=20, mood="quiet",
                    timestamp_tag="+50 YEARS", sfx_text="キラッ…", sfx_cue01=0.5,
                    foley_cues=["chime"], title_jp="最後の手紙",
                    end_card_text="THE LAST LETTER",
                    panels=[Panel(role="hero", narration="One sentence here now.",
                                  hold_s=0.45, reveal_at01=0.5,
                                  timestamp_tag="YEAR 0", foley_cue="thud",
                                  fx_overlay=["particles"])])
        restored = Shot.from_dict(shot.as_dict())
        self.assertEqual(restored.layout, "sequential_triptych")
        self.assertEqual(restored.motion_type, "ken_burns")
        self.assertEqual(restored.fx_overlay, ["speedlines"])
        self.assertEqual((restored.particles_kind, restored.particles_density), ("snow", 20))
        self.assertEqual(restored.mood, "quiet")
        self.assertEqual(restored.timestamp_tag, "+50 YEARS")
        self.assertEqual(restored.sfx_cue01, 0.5)
        self.assertEqual(restored.foley_cues, ["chime"])
        self.assertEqual(restored.title_jp, "最後の手紙")
        self.assertEqual(restored.end_card_text, "THE LAST LETTER")
        panel = restored.panels_list()[0]
        self.assertEqual(panel.hold_s, 0.45)
        self.assertEqual(panel.reveal_at01, 0.5)
        self.assertEqual(panel.timestamp_tag, "YEAR 0")
        self.assertEqual(panel.foley_cue, "thud")
        self.assertEqual(panel.fx_overlay, ["particles"])

    def test_group_panels_rule(self):
        from scenes import Shot, Panel, group_panels
        # Grouped layout: one group holding every panel (one Beat, one TTS call).
        grouped = Shot(narration="She lifts the lantern.", shot_size="medium",
                       place="alley", action="raises lantern", story_object="lantern",
                       narrative_role="evidence", layout="sequential_triptych",
                       panels=[Panel(role="hero", narration="She lifts"),
                               Panel(role="insert", narration="the lantern.")])
        groups = group_panels(grouped)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)
        # Expanded `panel` layout: one group per panel (legacy behaviour verbatim).
        expanded = Shot(narration="She lifts the lantern.", shot_size="medium",
                        place="alley", action="raises lantern", story_object="lantern",
                        narrative_role="evidence", layout="panel",
                        panels=[Panel(role="hero", narration="She lifts"),
                                Panel(role="insert", narration="the lantern.")])
        groups = group_panels(expanded)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(len(g) == 1 for g in groups))

    def test_spot_color_picker_stable_and_in_palette(self):
        from scenes import SPOT_PALETTE, pick_spot_color
        hex1, name1 = pick_spot_color("2026-12-10")
        hex2, name2 = pick_spot_color("2026-12-10")
        self.assertEqual((hex1, name1), (hex2, name2))
        self.assertIn(hex1, [h for h, _ in SPOT_PALETTE])
        self.assertIn(name1, [n for _, n in SPOT_PALETTE])

    def test_spot_color_resolution_precedence(self):
        from scenes import resolve_spot_color
        state = {"series": {"id": "2026-12-10", "spot_color": "#DC2626",
                            "spot_name": "crimson"}}
        self.assertEqual(resolve_spot_color(state, ""), ("#DC2626", "crimson"))
        # env override beats persisted
        self.assertEqual(resolve_spot_color(state, "#2563EB"), ("#2563EB", "azure"))
        # invalid env falls back to persisted
        self.assertEqual(resolve_spot_color(state, "nothex"), ("#DC2626", "crimson"))
        # no persisted -> deterministic pick from series id
        fresh = {"series": {"id": "2026-12-10"}}
        first = resolve_spot_color(fresh, "")
        self.assertEqual(first, resolve_spot_color(fresh, ""))

    def test_old_state_loads_with_new_defaults(self):
        from scenes import Shot
        d = {"narration": "She waits.", "shot_size": "medium", "place": "alley",
             "action": "waits", "story_object": "no object",
             "narrative_role": "build_tension"}
        shot = Shot.from_dict(d)
        self.assertEqual(shot.motion_type, "")
        self.assertEqual(shot.foley_cues, [])
        self.assertEqual(shot.sfx_cue01, -1.0)
        self.assertEqual(len(shot.panels_list()), 1)


# ---------------------------------------------------------------- lettering restyle

class TestLetteringRestyle(unittest.TestCase):
    """Phase 1: white narration boxes w/ accent shadow, 1.25x/120ms SFX bounce,
    vertical SFX, and the invert-flash accent threading fix."""

    def _canvas(self, color=(200, 200, 200)):
        return Image.new("RGB", (1080, 1920), color)

    def test_caption_white_fill_accent_shadow(self):
        import manga_renderer as mr
        from PIL import ImageDraw
        canvas = self._canvas()
        draw = ImageDraw.Draw(canvas)
        x, y, w, h = mr.draw_caption(draw, "She lifts the lantern high.", zone="bottom",
                                     accent="#2563EB")
        arr = np.array(canvas)
        patch = arr[y:y + h, x:x + w]
        # White fill dominant, ink border present, azure shadow peeking bottom-right.
        self.assertGreater(float((patch == (255, 255, 255)).all(axis=2).mean()), 0.4)
        self.assertTrue(((patch == mr.INK_COLOR).all(axis=2)).any())
        shadow = ((arr == (37, 99, 235)).all(axis=2))
        self.assertTrue(shadow[y:y + h + 3, x:x + w + 3].any())
        # 3px border (rows y, y+1, y+2 across the middle column are ink).
        col = arr[y:y + 3, x + w // 2]
        self.assertTrue(((col == mr.INK_COLOR).all(axis=1)).all())

    def test_sfx_bounce_is_small_and_settles_in_120ms(self):
        import manga_renderer as mr
        canvas = self._canvas()
        # With t_sec semantics an early frame is bigger than settled, and by
        # 0.12s after the cue the size has fully settled (identical thereafter).
        early = np.array(mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.0,
                                          t_sec=0.0, base_size=100))
        settled_a = np.array(mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.0,
                                              t_sec=0.12, base_size=100))
        settled_b = np.array(mr.draw_sfx_slam(canvas.copy(), "ドンッ", t_local=0.0,
                                              t_sec=0.30, base_size=100))
        base = np.array(canvas).astype(int)

        def ink_px(a):
            return int((np.abs(a.astype(int) - base).sum(axis=2) > 30).sum())

        self.assertGreater(ink_px(early), ink_px(settled_a) * 1.05)
        # Settled in size (boil jitter may move ±1.5px, but scale no longer changes).
        self.assertAlmostEqual(ink_px(settled_a), ink_px(settled_b),
                               delta=max(50, ink_px(settled_a) * 0.1))

    def test_sfx_vertical_stacks_letters(self):
        import manga_renderer as mr
        canvas = self._canvas()
        out = np.array(mr.draw_sfx_slam(canvas.copy(), "シーン", t_local=0.4,
                                        t_sec=0.4, vertical=True, base_size=80))
        changed = np.any(out.astype(int) != np.array(canvas).astype(int), axis=2)
        self.assertTrue(changed.any())
        ys, xs = np.nonzero(changed)
        # Vertical stack: taller than wide.
        self.assertGreater(float(ys.max() - ys.min()), float(xs.max() - xs.min()))

    def test_invert_flash_preserves_chosen_accent(self):
        import manga_renderer as mr
        img = Image.new("RGB", (60, 60), (37, 99, 235))  # azure patch
        out = np.array(mr.invert_flash(img, accent="#2563EB"))
        self.assertTrue(((out == (37, 99, 235)).all(axis=2)).all())
        # and ink/paper still invert
        dark = np.array(mr.invert_flash(Image.new("RGB", (10, 10), (20, 20, 24)),
                                        accent="#2563EB"))
        self.assertGreater(float(dark.mean()), 200)


# ---------------------------------------------------------------- layout engine

class TestLayoutEngine(unittest.TestCase):
    """Phase 2: rect invariants, reveal gating, cam curves, FX presence."""

    def _shot(self, layout, panels=None, narration="She lifts the lantern."):
        from scenes import Shot
        return Shot(narration=narration, shot_size="medium", place="alley",
                    action="raises lantern", story_object="lantern",
                    narrative_role="build_tension", layout=layout, panels=panels)

    def _img(self, color):
        return Image.new("RGB", (600, 800), color)

    def test_rects_invariants_all_layouts(self):
        import manga_renderer as mr
        W, H = 1080, 1920
        for layout, n in (("intro_montage", 4), ("title_hero_split", 1),
                          ("pip_inset", 2), ("sequential_triptych", 3),
                          ("asymmetric_split", 3), ("speedline_eye_strip", 1),
                          ("impact_beam_cut", 1), ("silent_beat", 1),
                          ("book_spread_finale", 1), ("panel", 1)):
            rects = mr._layout_rects(layout, n, W, H)
            self.assertEqual(len(rects), n, layout)
            for (x0, y0, x1, y1) in rects:
                self.assertTrue(0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H,
                                (layout, (x0, y0, x1, y1)))
            # disjoint interiors (pip_inset's inset intentionally overlays the main panel)
            if layout == "pip_inset":
                continue
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    a, b = rects[i], rects[j]
                    overlap = not (a[2] <= b[0] or b[2] <= a[0] or
                                   a[3] <= b[1] or b[3] <= a[1])
                    self.assertFalse(overlap, (layout, a, b))

    def test_pip_inset_absent_early_present_late(self):
        import manga_renderer as mr
        from scenes import Panel
        shot = self._shot("pip_inset", panels=[
            Panel(role="hero", narration="A wide view of the alley."),
            Panel(role="insert", narration="")])
        imgs = [self._img((90, 90, 90)), self._img((30, 200, 30))]
        early = mr.render_beat(None, shot, None, 0.25, src_img=imgs[0],
                               panel_imgs=imgs, beat_span_s=3.0)
        late = mr.render_beat(None, shot, None, 0.75, src_img=imgs[0],
                              panel_imgs=imgs, beat_span_s=3.0)
        self.assertFalse(np.array_equal(early, late))
        # Late frame's bottom-right inset band carries the green second image's ink.
        inset = late[1920 - 700:1920 - 300, 1080 - 500:1080 - 100]
        self.assertGreater(float((inset[:, :, 1] > inset[:, :, 0]).mean()), 0.2)

    def test_intro_montage_reveals_sequentially(self):
        import manga_renderer as mr
        from scenes import Panel
        shot = self._shot("intro_montage", panels=[
            Panel(role="hero", narration="", hold_s=0.45),
            Panel(role="support", narration="", hold_s=0.45),
            Panel(role="support", narration="", hold_s=0.45),
            Panel(role="insert", narration="", hold_s=0.45)])
        imgs = [self._img(c) for c in
                [(200, 30, 30), (30, 200, 30), (30, 30, 200), (190, 190, 40)]]
        first = mr.render_beat(None, shot, None, 0.05, src_img=imgs[0],
                               panel_imgs=imgs, beat_span_s=1.8)
        last = mr.render_beat(None, shot, None, 0.95, src_img=imgs[0],
                              panel_imgs=imgs, beat_span_s=1.8)
        # Early frame: only the first-revealed (TR, red) quadrant is inked; the
        # other three sit on bright grained paper. Late frame: all inked.
        def quad_means(a):
            return [a[100:800, 580:980].mean(), a[100:800, 100:500].mean(),
                    a[1100:1800, 100:500].mean(), a[1100:1800, 580:980].mean()]
        f_means, l_means = quad_means(first), quad_means(last)
        self.assertLess(float(f_means[0]), 120)                 # TR inked early (red)
        self.assertGreater(float(f_means[1]), 200)              # TL still paper early
        self.assertLess(float(l_means[1]), 200)                 # TL inked by the end

    def test_beam_cut_fx_present_and_frozen(self):
        import manga_renderer as mr
        shot = self._shot("impact_beam_cut")
        img = self._img((120, 120, 120))
        a = mr.render_beat(None, shot, None, 0.10, src_img=img,
                           panel_imgs=[img], beat_span_s=3.0, accent="#2563EB")
        b = mr.render_beat(None, shot, None, 0.50, src_img=img,
                           panel_imgs=[img], beat_span_s=3.0, accent="#2563EB")
        self.assertFalse(np.array_equal(a, b))
        # Accent (azure) pixels present in the beam frame.
        arr = np.array(Image.fromarray(a))
        azure = (37, 99, 235)
        self.assertTrue(((arr == azure).all(axis=2)).any())

    def test_invert_flash_only_on_beat_first_frame(self):
        """The negative flash is ONE frame: frame_index=0 only. Later frames of the
        same beat must not be inverted just because a direct call defaults to 0."""
        import manga_renderer as mr
        shot = self._shot("impact_beam_cut")
        img = self._img((220, 220, 220))
        flash = mr.render_beat(None, shot, None, 0.0, src_img=img, panel_imgs=[img],
                               beat_span_s=3.0, accent="#2563EB", frame_index=0)
        later = mr.render_beat(None, shot, None, 0.0, src_img=img, panel_imgs=[img],
                               beat_span_s=3.0, accent="#2563EB", frame_index=7)
        # Beat start, frame 7: the flash is over, so the frame is bright (paper-side)
        # rather than the inverted dark plate the frame-0 flash produces.
        self.assertGreater(float(np.asarray(later).mean()), float(np.asarray(flash).mean()))

    def test_beam_arc_ends_after_sweep(self):
        """The slash arc exists only during its 0.35s sweep; at 1.0s it must be gone."""
        import manga_renderer as mr
        img = self._img((120, 120, 120))
        during = mr.draw_energy_beam(img.copy(), 0.20, accent="#2563EB", seed="x")
        after = mr.draw_energy_beam(img.copy(), 1.00, accent="#2563EB", seed="x")
        self.assertFalse(np.array_equal(np.asarray(during), np.asarray(img)))
        self.assertTrue(np.array_equal(np.asarray(after), np.asarray(img)))

    def test_freeze_washes_then_releases(self):
        """White-hot freeze peaks during the hold, then releases back toward clean ink."""
        import manga_renderer as mr
        img = self._img((30, 30, 30))
        peak = float(np.asarray(mr.apply_freeze(img, 0.45)).mean())
        late = float(np.asarray(mr.apply_freeze(img, 3.0)).mean())
        base = float(np.asarray(img).mean())
        self.assertGreater(peak, base)
        self.assertLess(late, peak)

    def test_silent_beat_vertical_sfx_no_caption(self):
        import manga_renderer as mr
        from scenes import Panel
        shot = self._shot("silent_beat", panels=[Panel(narration="", sfx_text="シーン")])
        img = self._img((150, 150, 150))
        with_sfx = mr.render_beat(None, shot, None, 0.5, src_img=img,
                                  panel_imgs=[img], beat_span_s=1.0)
        # Baseline: same art, quiet layout with an explicit different word — the
        # vertical margin SFX ink must land in the right-margin band near x~950.
        shot2 = self._shot("silent_beat", panels=[Panel(narration="", sfx_text="ドン")])
        other = mr.render_beat(None, shot2, None, 0.5, src_img=img,
                               panel_imgs=[img], beat_span_s=1.0)
        self.assertFalse(np.array_equal(with_sfx, other))
        changed = np.any(with_sfx.astype(int) != other.astype(int), axis=2)
        ys, xs = np.nonzero(changed)
        self.assertTrue(changed.any())
        self.assertGreater(float(xs.mean()), 1080 * 0.6)   # right margin, not centre

    def test_finale_spine_and_endcard(self):
        import manga_renderer as mr
        shot = self._shot("book_spread_finale")
        img = self._img((170, 170, 170))
        out = mr.render_beat(None, shot, None, 0.5, src_img=img, panel_imgs=[img],
                             is_final=True, beat_span_s=3.0, accent="#DC2626")
        # Spine darkens the centre column vs its neighbours.
        centre = float(out[600:900, 535:545].mean())
        side = float(out[600:900, 400:410].mean())
        self.assertLess(centre, side)
        # End card bottom-left: accent bar pixels present.
        card = out[1920 - 500:1920 - 60, 40:700]
        self.assertTrue(((card == (220, 38, 38)).all(axis=2)).any())

    def test_cam_new_curves(self):
        import manga_renderer as mr
        # Gradient source so zoom/pan actually changes pixels (flat color wouldn't).
        arr = np.zeros((400, 400, 3), dtype=np.uint8)
        for y in range(400):
            arr[y, :] = (y * 255 // 400, 255 - y * 255 // 400, y // 2)
        img = Image.fromarray(arr)
        for cam in ("hero_push", "slow_pan", "ken_burns"):
            out = mr._cam_transform(img, 0.5, cam, seed=3)
            self.assertEqual(out.size, img.size, cam)
            self.assertFalse(np.array_equal(np.array(out), np.array(img)), cam)


# ---------------------------------------------------------------- grouped audio

class TestGroupedTimeline(unittest.TestCase):
    """Phase 3: grouped layouts = one Beat per shot (one TTS clip, intra-beat reveals);
    gap default 0.30; new foley synths; layout-driven cue table."""

    def test_gap_default_is_030(self):
        import audio_mixer as am
        self.assertEqual(am.DEFAULT_GAP_S, 0.30)
        self.assertTrue(0.25 <= am.DEFAULT_GAP_S <= 0.45)

    def test_grouped_shot_one_beat_one_clip(self):
        import audio_mixer as am
        from scenes import Shot, Panel
        shot = Shot(narration="She lifts the lantern. The flame bends sideways.",
                    shot_size="wide", place="alley", action="raises lantern",
                    story_object="lantern", narrative_role="evidence",
                    layout="sequential_triptych",
                    panels=[Panel(role="hero", narration="She lifts the lantern."),
                            Panel(role="insert", narration="The flame bends sideways.")])
        seg = np.ones(24000, dtype=np.float32)  # 1.0s joined sentence clip
        tl = am.build_timeline([shot], panel_segments=[seg])
        self.assertEqual(len(tl.beats), 1)
        beat = tl.beats[0]
        self.assertEqual(len(beat.frame_indices), 2)
        self.assertEqual(beat.frame_index, beat.frame_indices[0])
        self.assertEqual(beat.layout, "sequential_triptych")
        self.assertAlmostEqual(beat.clip_s, 1.0, places=6)
        self.assertAlmostEqual(beat.end_s - beat.start_s, 1.30, places=6)

    def test_intro_montage_hold_clamped(self):
        import audio_mixer as am
        from scenes import Shot, Panel
        shot = Shot(narration="none", shot_size="wide", place="alley", action="waits",
                    story_object="no object", narrative_role="build_tension",
                    layout="intro_montage",
                    panels=[Panel(role="hero", narration="", hold_s=0.45),
                            Panel(role="support", narration="", hold_s=0.45),
                            Panel(role="support", narration="", hold_s=0.45),
                            Panel(role="insert", narration="", hold_s=0.45)])
        tl = am.build_timeline([shot], panel_segments=[])
        self.assertEqual(len(tl.beats), 1)
        span = tl.beats[0].end_s - tl.beats[0].start_s
        self.assertTrue(1.5 <= span <= 2.0, span)

    def test_new_foley_synths_audible(self):
        import audio_mixer as am
        from scenes import Shot
        shot = Shot(narration="One long spoken line.", shot_size="medium",
                    place="roof", action="waits", story_object="no object",
                    narrative_role="build_tension")
        tl = am.build_timeline([shot], [np.ones(24000 * 10, dtype=np.float32) * 0.4])
        for name in ("chime", "crackle", "thud", "resolve_chord", "whoosh"):
            out = am.foley(tl, sfx_events=[(1.0, name)])
            seg = out[int(1.0 * 24000):int(2.0 * 24000)]
            self.assertGreater(float(np.abs(seg).max()), 0.01, name)

    def test_sfx_events_layout_table(self):
        import audio_mixer as am
        from orchestrator import sfx_events_for
        from scenes import Shot, Panel
        def mk(layout, sfx=""):
            return Shot(narration="A spoken line here now.", shot_size="medium",
                        place="alley", action="waits", story_object="no object",
                        narrative_role="build_tension", layout=layout, sfx_text=sfx)
        shots = [mk("pip_inset"), mk("impact_beam_cut"), mk("silent_beat"),
                 mk("book_spread_finale"), mk("speedline_eye_strip")]
        segs = [np.ones(24000, dtype=np.float32) for _ in shots]
        tl = am.build_timeline(shots, panel_segments=segs)
        events = sfx_events_for(tl, shots)
        names = [n for _, n in events]
        self.assertIn("chime", names)          # pip inset pop (midpoint)
        self.assertIn("sub_hit", names)        # beam cut
        self.assertIn("resolve_chord", names)  # finale
        self.assertIn("crackle", names)        # eye strip
        # silent beat: heartbeat only (reconciled with test_task5_orchestrator —
        # no panel_slam or other cue at its start, just the heartbeat).
        silent_start = tl.beats[2].start_s
        at_start = [n for t, n in events if abs(t - silent_start) < 1e-6]
        self.assertEqual(at_start, ["heartbeat"])

    def test_orchestrator_writes_foley_into_narration_wav(self):
        """mix_final expects input 1 (build/narration.wav) to carry voice + foley."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        from audio_mixer import Beat, Timeline
        from orchestrator import run_pipeline
        from scenes import Shot

        shots = [
            Shot(narration="She waits.", shot_size="medium", place="alley",
                 action="waits", story_object="no object",
                 narrative_role="build_tension", layout="impact_beam_cut"),
        ]
        cfg = {
            "CFAI_TOKEN": "", "CF_ACCOUNT_ID": "", "OPENROUTER_API_KEY": "",
            "SHOTS_PER_PART": 0, "PREFERRED_SECONDS": 55.0,
            "MIN_SECONDS": 45.0, "MAX_SECONDS": 75.0, "HARD_MAX_SECONDS": 175.0,
            "IMAGE_STRATEGY": "edit", "SERIES_PARTS": 1,
            "KOKORO_VOICE": "auto", "MUSIC_ENABLED": False,
            "CTA_SECONDS": 0.0, "THUMBNAIL": False, "CLEANUP_AFTER_UPLOAD": False,
        }
        state = {
            "processed": [], "daily": {},
            "series": {
                "id": "2026-01-01", "theme": "t", "title": "Test",
                "character": "a hero", "genre": "action",
                "parts": [[s.as_dict() for s in shots]],
                "next_part": 0, "total_parts": 1, "strategy": "edit",
            },
        }
        silent_voice = np.zeros(24000 * 2, dtype=np.float32)
        tl = Timeline(track=silent_voice,
                      beats=[Beat(0.0, 2.0, 0, False, layout="impact_beam_cut", clip_s=1.7)],
                      total_s=2.0)
        written = {}

        def capture_wav(path, arr):
            written["arr"] = np.array(arr, copy=True)
            return Path(path)

        # Real distinct portrait frames: the pre-render gate refuses MagicMocks.
        import tempfile
        _fd = Path(tempfile.mkdtemp())
        _frames = []
        for _i in range(3):
            _arr = np.random.default_rng(_i).integers(0, 255, (600, 400, 3), dtype=np.uint8)
            _p = _fd / f"frame_{_i}.png"
            Image.fromarray(_arr).save(_p)
            _frames.append(_p)

        with patch("orchestrator.load_config", return_value=cfg), \
             patch("orchestrator.load_state", return_value=state), \
             patch("orchestrator.load_frames", return_value=_frames), \
             patch("orchestrator.Narration") as mock_nar, \
             patch("audio_mixer.build_timeline", return_value=tl), \
             patch("manga_renderer.render_manga", return_value=True), \
             patch("orchestrator.write_wav", side_effect=capture_wav):
            mock_nar.return_value.line.return_value = silent_voice
            run_pipeline(render_only=True, reuse_frames=True)

        self.assertIn("arr", written)
        self.assertGreater(float(np.abs(written["arr"]).max()), 0.01,
                           "foley was not summed into build/narration.wav")

    def test_preview_slots_map_new_layouts_and_skip_flash_frame(self):
        """Preview PNGs map the 9 new layouts to distinct slots and capture settled
        midpoint frames rather than the fi==0 negative invert flash."""
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import manga_renderer as mr
        from audio_mixer import Beat, Timeline
        from scenes import Shot

        layouts = ["intro_montage", "sequential_triptych", "silent_beat",
                   "impact_beam_cut", "book_spread_finale"]
        shots = [
            Shot(narration="Line.", shot_size="medium", place="alley",
                 action="waits", story_object="no object",
                 narrative_role="build_tension", layout=lay)
            for lay in layouts
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            frames = []
            # Distinct dark-ish solid colors per beat so each slot differs and
            # an inverted frame (bright ~225) is distinguishable from settled (~30).
            for i in range(5):
                p = td_p / f"f{i}.png"
                Image.new("RGB", (400, 600), (30 + i * 5, 30, 30)).save(p)
                frames.append(p)
            beats = [Beat(float(i), float(i + 1), i, lay == "silent_beat",
                          layout=lay, frame_indices=(i,))
                     for i, lay in enumerate(layouts)]
            tl = Timeline(track=np.zeros(24000 * 5, dtype=np.float32),
                          beats=beats, total_s=5.0)
            wav = td_p / "a.wav"
            wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            out = td_p / "out.mp4"
            out.write_bytes(b"mock")
            prev = td_p / "preview"

            mock_proc = MagicMock()
            mock_proc.stdin = MagicMock()
            mock_proc.returncode = 0
            with patch("subprocess.Popen", return_value=mock_proc), \
                 patch("manga_renderer._probe_seconds", return_value=5.0):
                ok = mr.render_manga(shots, frames, tl, wav, out,
                                     fps=24, workers=1, preview_dir=prev)
            self.assertTrue(ok)
            hook_arr = np.array(Image.open(prev / "hook.png"))
            finale_arr = np.array(Image.open(prev / "finale.png"))
            # hook slot must NOT fall back to finale, and must NOT be the fi==0 invert flash.
            # intro_montage panel 0 lands in TR (x > 540, y < 960).
            self.assertFalse(np.array_equal(hook_arr, finale_arr))
            self.assertLess(float(hook_arr[400:800, 650:900].mean()), 120.0)

    def test_storyboard_8beat_fixture_parses_via_shot_from_dict(self):
        """tests/fixtures/storyboard_8beat.json parses cleanly through Shot.from_dict."""
        import json
        from pathlib import Path
        from scenes import Shot
        data = json.loads(Path("tests/fixtures/storyboard_8beat.json").read_text(encoding="utf-8"))
        shots = [Shot.from_dict(b) for b in data["beats"]]
        self.assertEqual(len(shots), 8)
        # Beat 0: intro_montage nested sfx/particles/foley/reveal
        self.assertEqual(shots[0].layout, "intro_montage")
        self.assertEqual(shots[0].sfx_text, "ドン!!")
        self.assertAlmostEqual(shots[0].sfx_cue01, 0.0)
        self.assertEqual(shots[0].particles_kind, "ash")
        self.assertEqual(shots[0].particles_density, 24)
        self.assertEqual(shots[0].foley_cues, ["thud"])
        self.assertEqual(shots[0].reveal_mode, "slam_stagger")
        self.assertEqual(shots[0].reveal_stagger_ms, 450)
        # Beat 1: title_hero_split
        self.assertEqual(shots[1].title_jp, "最後の手紙")
        self.assertEqual(shots[1].timestamp_tag, "YEAR 0")
        # Beat 2: pip_inset cue01=0.5
        self.assertEqual(shots[2].sfx_text, "キラッ…")
        self.assertAlmostEqual(shots[2].sfx_cue01, 0.5)
        self.assertEqual(shots[2].foley_cues, ["paper_swish", "chime"])
        # Beat 7: book_spread_finale
        self.assertEqual(shots[7].end_card_text, "THE LAST LETTER")
        self.assertEqual(shots[7].foley_cues, ["resolve_chord"])

    def test_sfx_cue01_gates_sfx_before_cue(self):
        """pip_inset SFX with cue01=0.5 must not draw at t01=0.25, and draws at t01=0.75."""
        import manga_renderer as mr
        from scenes import Panel, Shot
        img = Image.new("RGB", (400, 600), (140, 140, 140))
        pip_with_sfx = Shot(
            narration="One key remained.", shot_size="medium", place="alley",
            action="looks", story_object="key", narrative_role="reveal",
            layout="pip_inset", sfx_text="キラッ…", sfx_cue01=0.5,
            panels=[Panel(role="hero", narration="One key remained."),
                    Panel(role="insert", narration="")],
        )
        pip_no_sfx = Shot(
            narration="One key remained.", shot_size="medium", place="alley",
            action="looks", story_object="key", narrative_role="reveal",
            layout="pip_inset", sfx_text="", sfx_cue01=-1.0,
            panels=[Panel(role="hero", narration="One key remained."),
                    Panel(role="insert", narration="")],
        )
        before_sfx = mr.render_beat(None, pip_with_sfx, None, 0.25,
                                    src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        before_plain = mr.render_beat(None, pip_no_sfx, None, 0.25,
                                      src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        self.assertTrue(np.array_equal(before_sfx, before_plain),
                        "SFX drew before sfx_cue01=0.5")
        after_sfx = mr.render_beat(None, pip_with_sfx, None, 0.75,
                                   src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        after_plain = mr.render_beat(None, pip_no_sfx, None, 0.75,
                                     src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        self.assertFalse(np.array_equal(after_sfx, after_plain),
                         "SFX missing after sfx_cue01=0.5")

    def test_grouped_caption_uses_full_sentence(self):
        """sequential_triptych caption uses the full spoken sentence rather than panel 0's fragment."""
        import manga_renderer as mr
        from scenes import Panel, Shot
        img = Image.new("RGB", (400, 600), (140, 140, 140))
        trip_full = Shot(
            narration="Fifty winters later, the shrine bell rang for a stranger.",
            shot_size="wide", place="shrine", action="rings", story_object="bell",
            narrative_role="evidence", layout="sequential_triptych",
            panels=[Panel(role="hero", narration="Fifty winters later,"),
                    Panel(role="support", narration="the shrine bell rang"),
                    Panel(role="insert", narration="for a stranger.")],
        )
        trip_frag_only = Shot(
            narration="Fifty winters later,",
            shot_size="wide", place="shrine", action="rings", story_object="bell",
            narrative_role="evidence", layout="sequential_triptych",
            panels=[Panel(role="hero", narration="Fifty winters later,"),
                    Panel(role="support", narration=""),
                    Panel(role="insert", narration="")],
        )
        arr_full = mr.render_beat(None, trip_full, None, 0.85,
                                  src_img=img, panel_imgs=[img, img, img], beat_span_s=3.0)
        arr_frag = mr.render_beat(None, trip_frag_only, None, 0.85,
                                  src_img=img, panel_imgs=[img, img, img], beat_span_s=3.0)
        self.assertFalse(np.array_equal(arr_full, arr_frag),
                         "sequential_triptych caption truncated to panel 0 fragment")

        # Derived panels (panels=None) on sequential_triptych also render the full sentence.
        trip_derived = Shot(
            narration="Fifty winters later. The shrine bell rang. For a stranger.",
            shot_size="wide", place="shrine", action="rings", story_object="bell",
            narrative_role="evidence", layout="sequential_triptych",
        )
        trip_derived_frag = Shot(
            narration="Fifty winters later.",
            shot_size="wide", place="shrine", action="rings", story_object="bell",
            narrative_role="evidence", layout="sequential_triptych",
        )
        self.assertFalse(np.array_equal(
            mr.render_beat(None, trip_derived, None, 0.85,
                           src_img=img, panel_imgs=[img, img, img], beat_span_s=3.0),
            mr.render_beat(None, trip_derived_frag, None, 0.85,
                           src_img=img, panel_imgs=[img, img, img], beat_span_s=3.0),
        ), "derived sequential_triptych caption truncated to panel 0 fragment")

    def test_title_hero_split_receives_chapter_title_when_not_beat_zero(self):
        """When intro_montage is beat 0 and title_hero_split is beat 1, render_manga
        still passes chapter_title to title_hero_split."""
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        import manga_renderer as mr
        from audio_mixer import Beat, Timeline
        from scenes import Shot

        shots = [
            Shot(narration="none", shot_size="wide", place="alley", action="waits",
                 story_object="no object", narrative_role="hook", layout="intro_montage"),
            Shot(narration="Mika burned the letter.", shot_size="medium", place="alley",
                 action="burns", story_object="letter", narrative_role="establish_context",
                 layout="title_hero_split", title_jp="最後の手紙"),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f0 = td_p / "f0.png"
            Image.new("RGB", (400, 600), (120, 120, 120)).save(f0)
            tl = Timeline(
                track=np.zeros(24000 * 2, dtype=np.float32),
                beats=[Beat(0.0, 1.0, 0, False, layout="intro_montage", frame_indices=(0,)),
                       Beat(1.0, 2.0, 1, False, layout="title_hero_split", frame_indices=(0,))],
                total_s=2.0,
            )
            wav = td_p / "a.wav"
            wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            out = td_p / "out.mp4"
            out.write_bytes(b"mock")
            seen_titles = []
            real_rb = mr.render_beat

            def spy_rb(*args, **kwargs):
                seen_titles.append((getattr(args[1], "layout", ""), kwargs.get("chapter_title")))
                return real_rb(*args, **kwargs)

            mock_proc = MagicMock()
            mock_proc.stdin = MagicMock()
            mock_proc.returncode = 0
            with patch("subprocess.Popen", return_value=mock_proc), \
                 patch("manga_renderer._probe_seconds", return_value=2.0), \
                 patch("manga_renderer.render_beat", side_effect=spy_rb):
                mr.render_manga(shots, [f0], tl, wav, out, fps=24, workers=1,
                                chapter_title="The Last Letter")
            split_titles = [t for lay, t in seen_titles if lay == "title_hero_split"]
            self.assertTrue(split_titles and all(t == "The Last Letter" for t in split_titles),
                            f"title_hero_split missed chapter_title: {seen_titles}")

    def test_page_number_does_not_overlap_bottom_caption(self):
        """Bottom-right page number must stay disjoint from a wide bottom caption box."""
        from PIL import ImageDraw
        import manga_renderer as mr

        num_canvas = Image.new("RGB", (1080, 1920), (200, 200, 200))
        mr._draw_page_number(num_canvas, 12)
        changed = np.any(np.array(num_canvas) != 200, axis=2)
        self.assertTrue(changed.any(), "_draw_page_number drew nothing")
        ys, xs = np.nonzero(changed)
        px0, py0, px1, py1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

        for line in (
            "Inside the ashes, one black key still refused to melt.",
            "Fifty winters later, the shrine bell rang for a stranger.",
            "The heavy iron gate split open like a struck temple bell.",
            "Mika burned the last letter before dawn could judge her.",
        ):
            cap_canvas = Image.new("RGB", (1080, 1920), (200, 200, 200))
            cx, cy, cw, ch = mr.draw_caption(ImageDraw.Draw(cap_canvas), line, zone="bottom")
            cap_x1 = cx + cw + mr.CAPTION_SHADOW_OFFSET
            cap_y1 = cy + ch + mr.CAPTION_SHADOW_OFFSET
            overlap_x = not (cap_x1 < px0 or px1 < cx)
            overlap_y = not (cap_y1 < py0 or py1 < cy)
            self.assertFalse(
                overlap_x and overlap_y,
                f"caption ({cx},{cy},{cap_x1},{cap_y1}) overlaps page number ({px0},{py0},{px1},{py1}) for {line!r}",
            )

    def test_impact_beam_cut_single_panel_fills_frame(self):
        """Single-panel impact_beam_cut fills the full frame instead of 1/4 quadrant."""
        import manga_renderer as mr
        rects = mr._layout_rects("impact_beam_cut", 1, 1080, 1920)
        self.assertEqual(rects, [(14, 14, 1066, 1906)])

    def test_title_hero_split_jp_title_renders_distinct_kanji_not_tofu(self):
        """Vertical JP title uses a CJK font so distinct kanji strings render differently."""
        import manga_renderer as mr
        from scenes import Shot
        img = Image.new("RGB", (400, 600), (120, 120, 120))
        s1 = Shot(narration="Line.", shot_size="medium", place="alley", action="waits",
                  story_object="no object", narrative_role="establish_context",
                  layout="title_hero_split", title_jp="最後の手紙")
        s2 = Shot(narration="Line.", shot_size="medium", place="alley", action="waits",
                  story_object="no object", narrative_role="establish_context",
                  layout="title_hero_split", title_jp="一二三四五")
        a1 = mr.render_beat(None, s1, None, 0.5, src_img=img, panel_imgs=[img],
                            chapter_title="The Last Letter", beat_span_s=2.0)
        a2 = mr.render_beat(None, s2, None, 0.5, src_img=img, panel_imgs=[img],
                            chapter_title="The Last Letter", beat_span_s=2.0)
        # Right margin of bottom column (x > 950, y > 1150) holds the vertical JP title.
        self.assertFalse(np.array_equal(a1[1150:1750, 950:1060], a2[1150:1750, 950:1060]),
                         "JP title rendered identical tofu boxes for distinct kanji strings")

    def test_sfx_slam_fits_long_text_and_keeps_vertical_kana_upright(self):
        """Long SFX like ドォォオン!! keeps both trailing ! inside SFX_PAD, and
        vertical katakana stays upright (only ー rotates 90 deg)."""
        import manga_renderer as mr
        canvas = Image.new("RGB", (1080, 1920), (200, 200, 200))
        two_bang = np.array(mr.draw_sfx_slam(canvas.copy(), "ドォォオン!!", t_sec=0.0, seed="b"))
        one_bang = np.array(mr.draw_sfx_slam(canvas.copy(), "ドォォオン!", t_sec=0.0, seed="b"))
        self.assertFalse(np.array_equal(two_bang, one_bang),
                         "second ! in ドォォオン!! was clipped off")
        changed = np.any(two_bang != 200, axis=2)
        _, xs = np.nonzero(changed)
        self.assertGreaterEqual(int(xs.min()), mr.SFX_PAD - 2)
        self.assertLessEqual(int(xs.max()), mr.WIDTH - mr.SFX_PAD + 2)

        # Vertical single katakana 'シ' stays upright (matches horizontal orientation).
        horiz = np.array(mr.draw_sfx_slam(canvas.copy(), "シ", t_sec=0.5,
                                          pos=(300, 300), vertical=False, seed="v"))
        vert = np.array(mr.draw_sfx_slam(canvas.copy(), "シ", t_sec=0.5,
                                         pos=(300, 300), vertical=True, seed="v"))
        h_mask = np.any(horiz != 200, axis=2)
        v_mask = np.any(vert != 200, axis=2)
        iou = float((h_mask & v_mask).sum()) / max(1, int((h_mask | v_mask).sum()))
        self.assertGreater(iou, 0.55, f"vertical katakana rotated sideways (IoU={iou:.2f})")

    def test_pip_inset_sfx_does_not_overlap_inset_panel(self):
        """pip_inset SFX must not draw on top of the inset panel rect."""
        import manga_renderer as mr
        from scenes import Panel, Shot
        img = Image.new("RGB", (400, 600), (140, 140, 140))
        with_sfx = Shot(
            narration="One key remained.", shot_size="medium", place="alley",
            action="looks", story_object="key", narrative_role="reveal",
            layout="pip_inset", sfx_text="キラッ…", sfx_cue01=0.5,
            panels=[Panel(role="hero", narration="One key remained."),
                    Panel(role="insert", narration="")],
        )
        no_sfx = Shot(
            narration="One key remained.", shot_size="medium", place="alley",
            action="looks", story_object="key", narrative_role="reveal",
            layout="pip_inset", sfx_text="", sfx_cue01=-1.0,
            panels=[Panel(role="hero", narration="One key remained."),
                    Panel(role="insert", narration="")],
        )
        a_sfx = mr.render_beat(None, with_sfx, None, 0.75,
                               src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        a_plain = mr.render_beat(None, no_sfx, None, 0.75,
                                 src_img=img, panel_imgs=[img, img], beat_span_s=2.0)
        sfx_mask = np.any(a_sfx != a_plain, axis=2)
        self.assertTrue(sfx_mask.any())
        _, inset_rect = mr._layout_rects("pip_inset", 2, 1080, 1920)
        ix0, iy0, ix1, iy1 = inset_rect
        overlap = sfx_mask[iy0 - 12:iy1 + 12, ix0 - 12:ix1 + 12]
        self.assertFalse(overlap.any(), "pip_inset SFX overlapped the inset panel")

    def test_sfx_events_for_explicit_intro_stagger_and_pip_chime_midpoint(self):
        """Explicit foley_cues still stagger intro_montage thuds and place pip_inset
        chime at sfx_cue01 midpoint rather than beat start."""
        from audio_mixer import Beat, Timeline
        from orchestrator import sfx_events_for
        from scenes import Panel, Shot

        intro = Shot(
            narration="none", shot_size="wide", place="alley", action="waits",
            story_object="no object", narrative_role="hook", layout="intro_montage",
            foley_cues=["thud"],
            panels=[Panel(role="hero", narration="", hold_s=0.45) for _ in range(4)],
        )
        pip = Shot(
            narration="One key remained.", shot_size="medium", place="alley",
            action="looks", story_object="key", narrative_role="reveal",
            layout="pip_inset", sfx_text="キラッ…", sfx_cue01=0.5,
            foley_cues=["paper_swish", "chime"],
            panels=[Panel(role="hero", narration="One key remained."),
                    Panel(role="insert", narration="")],
        )
        tl = Timeline(
            track=np.zeros(24000 * 4, dtype=np.float32),
            beats=[Beat(0.0, 1.8, 0, False, layout="intro_montage", frame_indices=(0, 1, 2, 3)),
                   Beat(1.8, 3.8, 1, False, layout="pip_inset", frame_indices=(4, 5))],
            total_s=3.8,
        )
        events = sfx_events_for(tl, [intro, pip])
        thuds = [t for t, n in events if n == "thud"]
        self.assertEqual(len(thuds), 4, f"expected 4 staggered thuds, got {events}")
        self.assertAlmostEqual(thuds[1], 0.45, places=3)
        chimes = [t for t, n in events if n == "chime"]
        self.assertEqual(len(chimes), 1)
        self.assertAlmostEqual(chimes[0], 2.8, places=3)


if __name__ == "__main__":
    unittest.main()
