"""Reddit theory pivot: fetcher/filter/dedup, hybrid prompts, halftone,
KOMA layouts, 124 BPM sidechain mix. Offline only. Run: python -m pytest tests/ -q"""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory
import reddit_theories as rt


def _post(title, ups=2000, body="Chapter 1 clue explains this canon detail", pid="abc123"):
    return {"id": pid, "title": title, "selftext": body, "score": ups,
            "author": "someone", "subreddit": "Jujutsushi", "stickied": False,
            "permalink": f"/r/Jujutsushi/comments/{pid}/x/"}


class TestRedditFilter(unittest.TestCase):
    def test_keeps_high_upvote_lore_theory(self):
        self.assertTrue(rt.is_theory_post(_post("[Theory] Sukuna was never one person — Chapter 1 evidence")))

    def test_skips_memes_fanart_shipping_tierlists_whatif(self):
        for t in ("Sukuna meme of the week", "My fanart of Gojo", "Gojo x Yuji shipping thread",
                  "Official tier list debates", "What if Sukuna ate the finger earlier?"):
            self.assertFalse(rt.is_theory_post(_post(t)), t)

    def test_skips_low_score_and_stickied(self):
        self.assertFalse(rt.is_theory_post(_post("A canon clue nobody noticed in Chapter 1", ups=42)))
        p = _post("A canon clue nobody noticed in Chapter 1"); p["stickied"] = True
        self.assertFalse(rt.is_theory_post(p))

    def test_fallback_curated_when_reddit_down(self):
        def boom(sub):
            raise RuntimeError("403")
        th = rt.select_theory(used_path=Path(tempfile.mkdtemp()) / "used.json", fetcher=boom)
        self.assertEqual(th["subreddit"], "curated")
        self.assertIn("Jujutsu Kaisen", th["title"] + th["selftext"] + th.get("source", "Jujutsu Kaisen"))

    def test_dedup_never_repeats(self):
        with tempfile.TemporaryDirectory() as d:
            used = Path(d) / "used.json"
            def fake(sub):
                return [_post("Sukuna was never one person, Chapter 1 proof", pid="t1"),
                        _post("Kenjaku body-swapping clue in Chapter 143", pid="t2",
                              body="Evidence from Chapter 143 shows the scar clue")]
            a = rt.select_theory(used_path=used, fetcher=fake)
            rt.mark_used(a, used)
            b = rt.select_theory(used_path=used, fetcher=fake)
            self.assertNotEqual(a["id"], b["id"])

    def test_curated_bank_unique_and_deep(self):
        keys = [rt.topic_key(t["title"]) for t in rt.CURATED_THEORIES]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreaterEqual(len(keys), 20)  # never exhausts back into repeat

    def test_exhausted_bank_never_repeats_head(self):
        def boom(sub):
            raise RuntimeError("403")
        with tempfile.TemporaryDirectory() as d:
            used = Path(d) / "used.json"
            used.write_text(json.dumps([{"id": t["id"], "title": t["title"]}
                                        for t in rt.CURATED_THEORIES]))
            self.assertIsNone(rt.select_theory(used_path=used, fetcher=boom))

    def test_topic_dedupe_ignores_id_chapter_and_word_order(self):
        def fake(sub):
            return [_post("Healing Souls, Mahito Was Never", pid="new1")]
        with tempfile.TemporaryDirectory() as d:
            used = Path(d) / "used.json"
            used.write_text(json.dumps([
                {"id": "old-id", "title": "Mahito Was NEVER Healing Souls In Chapter 053"}]))
            state = Path(d) / "state.json"
            state.write_text(json.dumps({"published": []}))
            th = rt.select_theory(used_path=used, fetcher=fake, state_path=state)
        self.assertNotEqual(th["id"], "new1")

    def test_state_published_titles_also_block_repeats(self):
        def fake(sub):
            return [_post("Person One Never Was Sukuna", pid="dup1")]
        with tempfile.TemporaryDirectory() as d:
            used = Path(d) / "used.json"
            used.write_text("[]")
            state = Path(d) / "state.json"
            state.write_text(json.dumps({"published": [
                {"date": "2026-12-17", "title": "Sukuna Was NEVER One Person"}]}))
            th = rt.select_theory(used_path=used, fetcher=fake, state_path=state)
        self.assertNotEqual(th["id"], "dup1")

    def test_used_topics_block_lists_published_titles(self):
        with tempfile.TemporaryDirectory() as d:
            used = Path(d) / "used.json"
            state = Path(d) / "state.json"
            used.write_text(json.dumps([{"id": "a", "title": "Sukuna Was NEVER One Person"}]))
            state.write_text(json.dumps({"published": [
                {"title": "Mahito Was NEVER Healing Souls"}]}))
            blk = rt.used_topics_block(used, state)
            self.assertIn("Sukuna Was NEVER One Person", blk)
            self.assertIn("Mahito Was NEVER Healing Souls", blk)

    def test_planner_bans_published_topics_and_rejects_repeat(self):
        seen = []
        dup = factory.Plan("Sukuna Was NEVER One Person", "c", [
            factory.Shot("Sukuna was never one person.", "x", True),
            factory.Shot("Chapter 1 split the name.", "y", False),
            factory.Shot("The vessel hid a second voice.", "z", False),
        ], genre="Mystery")

        def gen(prompt, temp):
            seen.append(prompt)
            return dup

        cfg = factory.Config(plan_candidates=1, theory_fetch=True)
        with mock.patch.object(rt, "select_theory", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                factory.improve_plan(cfg, gen_fn=gen)
        self.assertIn("reused a published topic", str(ctx.exception))
        self.assertIn("ALREADY PUBLISHED TOPICS", seen[0])
        self.assertIn("Sukuna Was NEVER One Person", seen[0])


class TestHybridPrompts(unittest.TestCase):
    def _plan(self):
        return factory.parse_plan(json.dumps({
            "title": "Sukuna Was NEVER One Person", "genre": "Mystery",
            "hook_card": "NEVER ONE PERSON", "character": "tall sorcerer, markings, dark coat",
            "source_id": "curated-sukuna",
            "shots": [
                {"narration": "Sukuna was never one person at all.",
                 "image_prompt": "close-up of Sukuna's copyrighted face smiling", "character": True},
                {"narration": "Chapter 1 already split the name in two.",
                 "image_prompt": "anime screenshot of a shrine", "character": False},
                {"narration": "The name was spoken like a title from the start.",
                 "image_prompt": "hands holding a split mask", "character": False},
                {"narration": "The vessel reacts to a second voice inside.",
                 "image_prompt": "two shadows on a wall diagram", "character": False},
                {"narration": "Did Gege plan this from Chapter 1, or is this a reach?",
                 "image_prompt": "open manga book with spine", "character": False},
                {"narration": "The hidden shrine carving proves the vessel always carried two souls.",
                 "image_prompt": "carved shrine stone with two faces", "character": False},
                {"narration": "Every fan missed the quiet clue planted inside that very first chapter.",
                 "image_prompt": "ink-stained chapter page with seal", "character": False},
            ]}))

    def test_panel1_is_original_stylized_character(self):
        p = self._plan()
        low = p.shots[0].image_prompt.lower()
        self.assertTrue(p.shots[0].character)
        self.assertIn("stylized seinen manga character illustration", low)
        self.assertIn("#da291c", low)
        self.assertIn("no screenshot", low)
        self.assertNotIn("sukuna", low)
        self.assertNotIn("copyrighted face", low)

    def test_panels_2_to_5_are_symbolic(self):
        p = self._plan()
        for s in p.shots[1:]:
            low = s.image_prompt.lower()
            self.assertFalse(s.character)
            self.assertIn("symbolic", low)
            self.assertIn("#da291c", low)
            self.assertNotIn("anime screenshot of", low)
        self.assertEqual(p.source_id, "curated-sukuna")

    def test_mahoraga_theory_describes_actual_wheel(self):
        t = next(x for x in rt.CURATED_THEORIES if x["id"] == "curated-megumi-mahoraga-wheel")
        text = (t["title"] + " " + t["selftext"]).lower()
        self.assertIn("eight-handled", text)
        self.assertIn("dharma wheel", text)

    def test_evidence_visual_spec_locks_symbolic_panels(self):
        data = {
            "title": "Why Did Mahoraga's Wheel Keep Turning?", "genre": "Mystery",
            "hook_card": "EIGHT HANDLED WHEEL",
            "visual_subject": {
                "anime_title": "Jujutsu Kaisen", "character_name": "Mahoraga",
                "character_visual_spec": "towering pale humanoid, golden eight-handled wheel above its head",
                "evidence_visual_spec": "golden eight-handled ritual dharma wheel with eight projecting handles"},
            "shots": [
                {"narration": "You missed why Mahoraga's wheel kept turning?", "image_prompt": "hero", "character": True},
                {"narration": "The wheel above its head turns as it adapts.", "image_prompt": "a spinning wheel", "character": False},
                {"narration": "Every turn brought it closer to cutting Infinity.", "image_prompt": "eyes and wheel", "character": False},
                {"narration": "The golden wheel adapted to every attack thrown at it that night.", "image_prompt": "golden wheel glowing", "character": False},
                {"narration": "Each new adaptation made the pale giant harder to defeat again.", "image_prompt": "pale giant silhouette", "character": False},
                {"narration": "Did Gege plan that wheel from the start or was it pure luck?", "image_prompt": "open manga panel", "character": False},
                {"narration": "The wheel never stopped turning after that night.", "image_prompt": "wheel in dark shrine", "character": False},
            ]}
        p = factory.parse_plan(json.dumps(data))
        self.assertEqual(p.visual_subject["evidence_visual_spec"],
                         "golden eight-handled ritual dharma wheel with eight projecting handles")
        for s in p.shots[1:]:
            self.assertNotIn("Mahoraga", s.image_prompt)  # named IP stripped from symbolic panels
        self.assertIn("eight-handled ritual dharma wheel", p.shots[1].image_prompt)
        self.assertNotIn("Canonical evidence appearance:", p.shots[2].image_prompt)

    def test_prompt_requires_evidence_visual_spec(self):
        self.assertIn("evidence_visual_spec", factory.PROMPT)
        self.assertIn("mahoraga", factory._NAMED_IP.pattern)

    def test_theory_title_forces_vermilion_and_beat(self):
        preset = factory.genre_preset("Mystery", "Sukuna Was NEVER One Person")
        self.assertEqual(preset["spot"], "#DA291C")
        self.assertEqual(preset["mood"], "theory")


class TestHalftone(unittest.TestCase):
    def test_red_snaps_to_vermilion(self):
        img = Image.new("RGB", (64, 64), (255, 0, 0))
        out = np.asarray(factory.halftone_manga_filter(img)).astype(int)
        verm = np.array([218, 41, 28])
        self.assertGreater(float((np.abs(out - verm).max(axis=2) < 8).mean()), 0.9)

    def test_midgrey_becomes_dots_on_cream_with_ink_101012(self):
        out = np.asarray(factory.halftone_manga_filter(
            Image.new("RGB", (128, 128), (128, 128, 128)))).astype(int)
        colors = {(int(r), int(g), int(b)) for r, g, b in out.reshape(-1, 3)[::37]}
        self.assertIn((244, 240, 230), colors)   # cream paper
        self.assertIn((16, 16, 18), colors)      # #101012 ink
        ink_frac = float((np.abs(out - (16, 16, 18)).max(axis=2) < 8).mean())
        self.assertTrue(0.15 < ink_frac < 0.85, ink_frac)  # dotted, not flat grey

    def test_make_images_applies_filter(self):
        import io
        plan = factory.Plan("Sukuna Was NEVER One Person", "c", [
            factory.Shot("Sukuna was never one person.", "hero silhouette", True),
            factory.Shot("Chapter 1 split the name.", "split mask", False),
        ], genre="Mystery")
        red_png = io.BytesIO(); Image.new("RGB", (120, 90), (255, 0, 0)).save(red_png, "PNG")
        data = red_png.getvalue()
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(factory, "_shot_image_named",
                                            return_value=("agnes", data)):
                paths = factory.make_images(plan, factory.Config(agnes_key="test"), Path(d))
            out = np.asarray(Image.open(paths[0]).convert("RGB")).astype(int)
        verm = np.array([218, 41, 28])
        self.assertGreater(float((np.abs(out - verm).max(axis=2) < 8).mean()), 0.8)


class TestLayouts(unittest.TestCase):
    def test_koma_variety_across_12_beats(self):
        kinds = set()
        for i in range(12):
            for kind, rect, _off in factory._panel_layouts(i, 12, 1080, 1920):
                kinds.add(kind)
                self.assertTrue(rect[0] < rect[2] and rect[1] < rect[3], (i, kind, rect))
        self.assertIn("hero", kinds)          # page1 opener
        self.assertNotIn("preview", kinds)    # audit: no empty ... placeholder box
        self.assertIn("eyestrip", kinds)      # speedline eye strip
        self.assertIn("burst", kinds)         # 3x3 punchline burst
        self.assertIn("page_left", kinds)     # book spread finale
        self.assertIn("page_right", kinds)
        self.assertGreaterEqual(len(kinds), 6)

    def test_sfx_vocabulary(self):
        for w in ("ドンッ", "ゴゴゴ", "ドクン", "バシッ", "ギロッ", "ピピッ"):
            self.assertIn(w, factory.SFX_WORDS)
        hits = [i for i in range(12) if factory._sfx_for(i, 12)]
        self.assertTrue({0, 6, 10} <= set(hits), hits)


class TestTheoryAudio(unittest.TestCase):
    def test_bed_duck_target_minus_19_5(self):
        voice = (np.sin(np.arange(factory.SAMPLE_RATE) / factory.SAMPLE_RATE * 440) * 0.3).astype(np.float32)
        bed = factory.synth_bed("theory", 1.0)
        gain = factory._duck_gain(voice, bed)
        db = 20 * np.log10((_rms(bed * gain) + 1e-12) / (_rms(voice) + 1e-12))
        self.assertTrue(-21 <= db <= -18, db)

    def test_theory_bed_is_mystery_score_not_taiko_grid(self):
        bed = factory.synth_bed("theory", 4.0).astype(np.float64)
        sr = factory.SAMPLE_RATE
        spec = np.abs(np.fft.rfft(bed * np.hanning(len(bed)))) ** 2
        freqs = np.fft.rfftfreq(len(bed), 1 / sr)
        mid = float(spec[(freqs >= 150) & (freqs <= 4000)].sum() / spec.sum())
        self.assertGreater(mid, 0.3)  # melody/pad audible on phone speakers
        beat = 60.0 / 124.0
        rms_at = lambda t0: float(np.sqrt(np.mean(bed[int(t0 * sr):int(t0 * sr) + sr // 20] ** 2)))
        on = [rms_at(k * beat) for k in range(4)]
        off = [rms_at(k * beat + beat / 2) for k in range(3)]
        self.assertLess(np.mean(on), np.mean(off) * 1.15)  # old 124 BPM taiko grid gone

    def test_mystery_narrator_is_dark_mature_voice(self):
        for gender in ("neutral", "male"):
            plan = factory.Plan("Sukuna Was NEVER One Person", "c", [], genre="Mystery",
                                protagonist_gender=gender)
            self.assertEqual(factory.voice_for_plan(plan, factory.Config()), "am_michael")
        self.assertEqual(factory._edge_voice("am_michael"), "en-US-AndrewNeural")

    def test_sidechain_ducks_bed_under_voice(self):
        sr = factory.SAMPLE_RATE
        bed = np.ones(sr, dtype=np.float64) * 0.5
        loud = (np.sin(np.arange(sr) / sr * 220) * 0.8).astype(np.float32)
        ducked = factory._sidechain(bed, loud)
        self.assertLess(float(np.sqrt(np.mean(ducked ** 2))), 0.45)  # pulled down under voice
        silent = factory._sidechain(bed, np.zeros(sr, dtype=np.float32))
        self.assertGreater(float(np.sqrt(np.mean(silent ** 2))), 0.45)  # recovers in pauses

    def test_mix_limited(self):
        clips = [np.sin(np.arange(factory.SAMPLE_RATE // 2) / factory.SAMPLE_RATE * 220).astype(np.float32) * 0.9] * 2
        mixed, _ = factory.build_mix(clips, "theory")
        self.assertLessEqual(float(np.abs(mixed).max()), 0.9)


class TestAuditFixes(unittest.TestCase):
    def test_multi_panel_offsets_are_distinct(self):
        for i in (2, 4, 5, 7, 8, 10):  # progressive pair, strip stack, contact sheets, burst
            panels = factory._panel_layouts(i, 12, 1080, 1920)
            offs = [o for _k, _r, o in panels]
            self.assertEqual(len(offs), len(set(offs)), (i, panels))

    def test_crop_zoom_upper_bias_keeps_top_of_frame(self):
        arr = np.full((200, 100, 3), 255, np.uint8)
        arr[:60] = (255, 0, 0)  # red band at the top (the "head" zone)
        img = Image.fromarray(arr)
        up = np.asarray(factory.crop_zoom(img, 100, 100, pan_y=-0.35)).astype(int)
        mid = np.asarray(factory.crop_zoom(img, 100, 100, pan_y=0.0)).astype(int)
        red = lambda a: float(((a[:, :, 0] > 200) & (a[:, :, 1] < 100)).mean())
        self.assertGreater(red(up), red(mid) + 0.1, (red(up), red(mid)))

    def test_hero_prompt_specifies_headroom(self):
        p = TestHybridPrompts()._plan()
        low = p.shots[0].image_prompt.lower()
        self.assertIn("generous headroom", low)
        self.assertIn("upper third", low)

    def test_corner_tags_are_short(self):
        for i in range(12):
            tag = factory._corner_tag_text(i, 12)
            self.assertLessEqual(len(tag.split()), 3, tag)
        self.assertEqual(factory._corner_tag_text(0, 12), "r/JUJUTSUSHI")
        self.assertIn("CLUE //", factory._corner_tag_text(2, 12))

    def test_pages_fill_to_caption_floor_no_blank_bottom(self):
        for i in range(12):  # every page, including the finale book spread
            lay = factory._panel_layouts(i, 12, 1080, 1920)
            top = min(r[1] for _k, r, _o in lay)
            bot = max(r[3] for _k, r, _o in lay)
            self.assertLessEqual(top, int(1920 * 0.14), i)  # <=14% blank top (flash-card row on beat 1)
            self.assertGreaterEqual(bot, int(1920 * 0.90), i)  # <=10% blank bottom
            cov = sum((r[2] - r[0]) * (r[3] - r[1]) for _k, r, _o in lay) / (1080 * 1920)
            self.assertGreaterEqual(cov, 0.54, i)  # no ~40% dead paper (spotlight page has round corners)

    def test_beat_weights_rank_punch_above_filler(self):
        plan = factory.Plan("T", "hero", [
            factory.Shot("Look.", "x", True),
            factory.Shot("Then the ceiling gave way!", "x", False),
            factory.Shot("And that was the whole trick?", "x", False),
            factory.Shot("So the answer was never hidden.", "x", False),
            factory.Shot("TO BE CONTINUED", "x", False),
        ], genre="Mystery", hook_card="X")
        weights = factory._beat_weights(plan)
        self.assertEqual(len(weights), 5)
        self.assertTrue(all(w in (1, 2, 3) for w in weights))
        self.assertLess(weights[1], weights[0])  # heavy beat outranks a one-word reaction

    def test_neutral_script_still_gets_weight_contrast(self):
        shots = [factory.Shot(f"The record says chapter {i} mentions the vessel.", "x", False)
                 for i in range(8)]
        plan = factory.Plan("T", "hero", shots, genre="Mystery", hook_card="X")
        weights = factory._beat_weights(plan)
        self.assertIn(1, weights)  # one dominant page even with no punctuation cues
        self.assertIn(3, weights)  # and quick-beat pages for contrast

    def test_panel_weight_controls_panel_count_and_size(self):
        splash = factory._panel_layouts(3, 8, 1080, 1920, 1)
        strips = factory._panel_layouts(3, 8, 1080, 1920, 3)
        largest = lambda lay: max((r[2] - r[0]) * (r[3] - r[1]) for _k, r, _o in lay)
        self.assertGreater(largest(splash), largest(strips) * 2)
        self.assertGreater(len(strips), len(splash))

    def test_weight_does_not_erase_authored_pages(self):
        shots = [factory.Shot("He waited there quietly.", "x", False) for _ in range(12)]
        shots[7] = factory.Shot("Then the whole ceiling suddenly gave way without any warning at all!", "x", False)
        plan = factory.Plan("T", "hero", shots, genre="Mystery", hook_card="X")
        weights = factory._beat_weights(plan)
        self.assertEqual(weights[7], 1)
        kinds = [k for i in range(12)
                 for k, _r, _o in factory._panel_layouts(i, 12, 1080, 1920, weights[i])]
        self.assertIn("eyestrip", kinds)  # mid-script slam survives a heavy beat
        self.assertIn("burst", kinds)

    def test_render_video_feeds_beat_weights_to_layout(self):
        plan = factory.Plan("T", "hero", [
            factory.Shot("Look.", "x", True),
            factory.Shot("Then the ceiling gave way!", "x", False),
            factory.Shot("Was that the trick?", "x", False),
        ], genre="Mystery", hook_card="X")
        seen = []
        real = factory._panel_layouts

        def spy(i, n, w, h, weight=2):
            seen.append(weight)
            return real(i, n, w, h, weight)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            frames = []
            for j in range(3):
                p = tmp / f"s{j}.png"
                Image.new("RGB", (270, 480), (j * 80, j * 80, j * 80)).save(p)
                frames.append(p)
            with mock.patch.object(factory, "_panel_layouts", spy):
                factory.render_video(plan, frames, np.zeros(factory.SAMPLE_RATE * 3, dtype=np.float32),
                                     [1.0, 1.0, 1.0], tmp / "c.mp4", size=(270, 480), fps=8)
        self.assertEqual(seen, factory._beat_weights(plan))

    def test_no_speech_bubble_or_preview_in_renderer(self):
        self.assertFalse(hasattr(factory, "_speech_bubble"))  # audit: bubble duplicated the caption
        self.assertFalse(hasattr(factory, "_dashed_rect"))

    def test_phonetic_map_tts_only(self):
        out = factory._phonetic("Gege hid Sukuna from Yuji and Ryomen saw it.")
        self.assertIn("Geh-geh", out)
        self.assertIn("Soo-koo-nah", out)
        self.assertIn("Yoo-jee", out)
        self.assertIn("Ree-oh-men", out)
        self.assertNotIn("Gege", out)

    def test_narrate_sends_phonetic_but_plan_keeps_display_text(self):
        import types
        captured = {}

        class FakeKokoro:
            def __init__(self, *a): pass
            def create(self, text, voice=None, speed=1.0, lang=None):
                captured["text"] = text
                return np.zeros(factory.SAMPLE_RATE, dtype=np.float32) + 0.1, factory.SAMPLE_RATE

        fake = types.ModuleType("kokoro_onnx"); fake.Kokoro = FakeKokoro
        texts = ["Did Gege plan Sukuna from Chapter 1?"]
        with unittest.mock.patch.dict(sys.modules, {"kokoro_onnx": fake}), \
                unittest.mock.patch.object(factory, "_ensure_kokoro", return_value=("m", "v")):
            factory.narrate(texts, "af_heart")
        self.assertIn("Geh-geh", captured["text"])
        self.assertEqual(texts[0], "Did Gege plan Sukuna from Chapter 1?")

    def test_script_bans_essay_outline_filler(self):
        self.assertNotIn('"Step one... Step two..."', factory.PROMPT)
        self.assertIn("Step one:", factory.PROMPT)  # banned explicitly, not taught
        from story_scorer import score_plan
        beats = ["Sukuna was never one person in Chapter 1 at all.",
                 "Step one: examine the heart swap scene in Chapter 2 closely now.",
                 "Step two: notice how the narrator splits the vessel from the name.",
                 "Gege hid the second identity inside the cursed finger object.",
                 "Yuji answers a voice that was never his own voice inside.",
                 "That choice reframes every vessel scene Gege drew afterward.",
                 "Two names, one object, zero body shown anywhere on panel.",
                 "The boy was only the door the curse walked through.",
                 "No original body appears in any chapter Gege published.",
                 "Did Gege plan Sukuna from Chapter 1, or is this a reach?"]
        r = score_plan("Sukuna Was NEVER One Person", beats)
        detail = r["dimensions"]["BURSTINESS"]["detail"].lower()
        self.assertTrue("step one" in detail or "step two" in detail, detail)
        root = Path(__file__).resolve().parent.parent
        self.assertNotIn("Step one", (root / "tools" / "dry_run_theory.py").read_text())


class TestAuditRender(unittest.TestCase):
    def _render(self, tmp: Path):
        plan = factory.Plan("Sukuna Was NEVER One Person", "sorcerer silhouette", [
            factory.Shot("Sukuna was never one person in Chapter 1.", "hero", True),
            factory.Shot("Did Gege plan this from Chapter 1 at all?", "door", False),
            factory.Shot("Did Gege plan Sukuna from Chapter 1, or is this a reach?", "book", False),
        ], genre="Mystery", hook_card="NEVER ONE PERSON")
        frames = []
        for i, lum in enumerate((30, 230, 130)):  # dark / bright / midgrey solids, no red in source
            p = tmp / f"s{i}.png"
            Image.new("RGB", (270, 480), (lum, lum, lum)).save(p)
            frames.append(p)
        factory.render_video(plan, frames, np.zeros(factory.SAMPLE_RATE * 3, dtype=np.float32),
                             [1.0, 1.0, 1.0], tmp / "c.mp4", size=(270, 480), fps=8)
        return tmp / "c.mp4"

    def _grab(self, mp4, at, tmp):
        dest = tmp / f"g{at}.png"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(mp4),
                        "-frames:v", "1", str(dest)], check=True)
        return np.asarray(Image.open(dest).convert("RGB")).astype(int)

    def test_no_bottom_narration_box(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = self._render(tmp)
            f = self._grab(out, 1.5, tmp)
            h, w = f.shape[:2]
            band = f[int(h * 0.68):int(h * 0.75)]  # old narration-box zone
            white_frac = float((np.abs(band - 255).max(axis=2) < 12).mean())
            self.assertLess(white_frac, 0.35, white_frac)  # no big white box; caption text only

    def test_burst_tiles_distinct_and_end_card_late(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = self._render(tmp)
            h, w = 480, 270
            f_mid = self._grab(out, 1.5, tmp)  # climax burst beat (n=3: i=1)
            means = []
            for r in range(3):
                for c in range(3):
                    cy = int(h * (0.08 + (r + 0.5) * 0.28))  # 3 rows between 8% and 92% floor
                    cx = int(w * ((c + 0.5) / 3))
                    tile = f_mid[cy - 8:cy + 8, cx - 8:cx + 8]
                    means.append(float(tile.mean()))
            distinct = len({round(m / 40) for m in means})
            self.assertGreaterEqual(distinct, 3, means)
            bar = lambda a: float((np.abs(a[int(h * 0.68):int(h * 0.74), int(w * 0.1):int(w * 0.9)]
                                         - factory.VERMILION).max(axis=2) < 30).mean())
            bottom_bar = lambda a: float((np.abs(a[int(h * 0.94):int(h * 0.99), int(w * 0.1):int(w * 0.9)]
                                                 - factory.VERMILION).max(axis=2) < 30).mean())
            self.assertLess(bar(self._grab(out, 2.05, tmp)), 0.05)   # final beat, VO still running
            self.assertGreater(bar(self._grab(out, 2.8, tmp)), 0.3)  # after VO: end card above dead zone
            self.assertLess(bottom_bar(self._grab(out, 2.8, tmp)), 0.05)


class TestGeminiImageStage(unittest.TestCase):
    def setUp(self):
        factory._ag_quota_dead = False

    def _png(self):
        import io as _io
        buf = _io.BytesIO(); Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, "PNG")
        return buf.getvalue()

    def test_gemini_used_when_antigravity_quota_dead_and_key_present(self):
        png = self._png()
        cfg = factory.Config(gemini_key="test-key")
        with unittest.mock.patch.object(factory, "_ag_image",
                                        side_effect=RuntimeError("429 QUOTA_EXHAUSTED exhausted your capacity")), \
                unittest.mock.patch.object(factory, "_gemini_image", return_value=png) as gem, \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=b"agnes-should-not-run"):
            name, data = factory._shot_image_named(cfg, "prompt", None)
        self.assertEqual((name, data), ("gemini", png))
        gem.assert_called_once()

    def test_gemini_skipped_without_key(self):
        png = self._png()
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)

    def test_quota_latch_skips_antigravity_after_first_429(self):
        png = self._png()
        calls = []
        def fake_ag(cfg, p, r):
            calls.append(1)
            raise RuntimeError("429: You have exhausted your capacity QUOTA_EXHAUSTED reset after 69h")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            for _ in range(3):
                self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)
        self.assertEqual(len(calls), 2)  # both default AG image models tried once, then latched off
        self.assertTrue(factory._ag_quota_dead)

    def test_gemini_image_request_shape(self):
        import base64 as _b64
        captured = {}
        class FakeResp:
            status_code = 200
            text = ""
            def json(self):
                return {"candidates": [{"content": {"parts": [
                    {"inlineData": {"mimeType": "image/png", "data": _b64.b64encode(self._png).decode()}}]}}]}
            _png = self._png()
        def fake_post(url, **kw):
            captured.update(url=url, kw=kw)
            return FakeResp()
        cfg = factory.Config(gemini_key="k", gemini_image_model="gemini-3.1-flash-image")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            data = factory._gemini_image(cfg, "hero prompt", None)
        self.assertEqual(data, self._png())
        self.assertIn("gemini-3.1-flash-image:generateContent", captured["url"])
        self.assertEqual(captured["kw"]["headers"]["x-goog-api-key"], "k")
        body = captured["kw"]["json"]
        self.assertEqual(body["generationConfig"]["responseModalities"], ["IMAGE"])


class TestCloudflareImageStage(unittest.TestCase):
    def setUp(self):
        factory._ag_quota_dead = False
        factory._gemini_quota_dead = False

    def _png(self):
        import io as _io
        buf = _io.BytesIO(); Image.new("RGB", (32, 32), (30, 30, 200)).save(buf, "PNG")
        return buf.getvalue()

    def test_cloudflare_used_when_antigravity_and_gemini_dead(self):
        png = self._png()
        cfg = factory.Config(gemini_key="k", cf_token="t", cf_account_id="acc123")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_gemini_image", side_effect=RuntimeError("429 quota exceeded")), \
                unittest.mock.patch.object(factory, "_cf_image", return_value=png) as cf, \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=b"agnes-no"):
            name, data = factory._shot_image_named(cfg, "prompt", None)
        self.assertEqual((name, data), ("cloudflare", png))
        cf.assert_called_once()

    def test_cloudflare_skipped_without_credentials(self):
        png = self._png()
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)

    def test_gemini_quota_latches_off(self):
        png = self._png()
        calls = []
        def fake_gemini(cfg, p, r):
            calls.append(1)
            raise RuntimeError("429 You exceeded your current quota")
        cfg = factory.Config(gemini_key="k")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_gemini_image", side_effect=fake_gemini), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            for _ in range(3):
                self.assertEqual(factory._shot_image(cfg, "p", None), png)
        self.assertEqual(len(calls), 1)
        self.assertTrue(factory._gemini_quota_dead)

    def test_cf_image_request_shape_and_b64_response(self):
        import base64 as _b64
        captured = {}
        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json"}
            text = ""
            def json(self):
                return {"image": _b64.b64encode(TestCloudflareImageStage._png(self)).decode()}
        def fake_post(url, **kw):
            captured.update(url=url, kw=kw)
            return FakeResp()
        cfg = factory.Config(cf_token="tok", cf_account_id="acc9")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            data = factory._cf_image(cfg, "manga hero prompt", None)
        self.assertEqual(data, self._png())
        # default symbolic model is now FLUX.2-klein-4b via multipart (portrait 768x1344)
        self.assertIn("/accounts/acc9/ai/run/@cf/black-forest-labs/flux-2-klein-4b", captured["url"])
        self.assertEqual(captured["kw"]["headers"]["Authorization"], "Bearer tok")
        fields = {k: v[1] for k, v in captured["kw"]["files"].items()}
        self.assertEqual(fields["prompt"], "manga hero prompt")
        self.assertEqual((fields["width"], fields["height"]), ("768", "1344"))

    def test_cf_hero_uses_flux2_dev_multipart(self):
        import base64 as _b64
        captured = {}
        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json"}
            text = ""
            content = b""
            def json(self):
                return {"image": _b64.b64encode(TestCloudflareImageStage._png(self)).decode()}
        def fake_post(url, **kw):
            captured.update(url=url, kw=kw)
            return FakeResp()
        cfg = factory.Config(cf_token="tok", cf_account_id="acc9")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            factory._cf_image(cfg, "hero prompt", None, hero=True)
        self.assertIn("flux-2-dev", captured["url"])
        fields = {k: v[1] for k, v in captured["kw"]["files"].items()}
        self.assertEqual((fields["width"], fields["height"], fields["steps"]), ("1024", "1024", "20"))

    def test_cf_hero_falls_back_to_klein_when_dev_flags_prompt(self):
        # live failure (run 49273591423): FLUX.2-dev 400/3030 "output flagged" on the named
        # hero prompt -> hero fell all the way to Agnes. Stay on Cloudflare: retry klein-4b.
        import base64 as _b64
        png = self._png()
        class Resp:
            def __init__(self, code):
                self.status_code = code
                self.headers = {"content-type": "application/json"}
                self.text = "flagged" if code != 200 else ""
                self.content = b""
            def json(self):
                return {"image": _b64.b64encode(png).decode()}
        seen = []
        def fake_post(url, **kw):
            seen.append(url)
            return Resp(400 if "flux-2-dev" in url else 200)
        cfg = factory.Config(cf_token="tok", cf_account_id="acc9")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            data = factory._cf_image(cfg, "hero prompt", None, hero=True)
        self.assertEqual(data, png)
        self.assertEqual(len(seen), 2)
        self.assertIn("flux-2-klein-4b", seen[1])

    def test_cf_symbolic_falls_back_to_schnell_when_klein_flags(self):
        import base64 as _b64
        png = self._png()
        class Resp:
            def __init__(self, code):
                self.status_code = code
                self.headers = {"content-type": "application/json"}
                self.text = "flagged" if code != 200 else ""
                self.content = b""
            def json(self):
                return {"image": _b64.b64encode(png).decode()}
        def fake_post(url, **kw):
            return Resp(400 if "klein" in url else 200)
        cfg = factory.Config(cf_token="tok", cf_account_id="acc9")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            self.assertEqual(factory._cf_image(cfg, "symbolic prompt", None), png)

    def test_gemini_auth_failure_latches_off(self):
        png = self._png()
        calls = []
        def fake_gemini(cfg, p, r):
            calls.append(1)
            raise RuntimeError("Gemini image -> 401: API key not valid")
        cfg = factory.Config(gemini_key="k")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_gemini_image", side_effect=fake_gemini), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            for _ in range(3):
                factory._shot_image(cfg, "p", None)
        self.assertEqual(len(calls), 1)

    def test_cf_defaults_are_higher_quality_models(self):
        cfg = factory.Config()
        self.assertEqual(cfg.cf_image_model, "@cf/black-forest-labs/flux-2-klein-4b")
        self.assertEqual(cfg.cf_hero_image_model, "@cf/black-forest-labs/flux-2-dev")


class TestOpenAiCompatImageStage(unittest.TestCase):
    def setUp(self):
        factory._ag_quota_dead = False
        factory._gemini_quota_dead = False

    def _png(self):
        import io as _io
        buf = _io.BytesIO(); Image.new("RGB", (32, 32), (30, 200, 30)).save(buf, "PNG")
        return buf.getvalue()

    def test_openai_stage_used_after_cloudflare_failure(self):
        png = self._png()
        cfg = factory.Config(image_api_key="sf-key")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_cf_image", side_effect=RuntimeError("cf down")), \
                unittest.mock.patch.object(factory, "_openai_image", return_value=png) as oai, \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=b"agnes-no"):
            name, data = factory._shot_image_named(cfg, "prompt", None)
        self.assertEqual((name, data), ("openai", png))
        oai.assert_called_once()

    def test_openai_stage_skipped_without_key(self):
        png = self._png()
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=png):
            self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)

    def test_openai_image_request_shape_b64(self):
        import base64 as _b64
        captured = {}
        class FakeResp:
            status_code = 200
            text = ""
            def json(self):
                return {"data": [{"b64_json": _b64.b64encode(TestOpenAiCompatImageStage._png(self)).decode()}]}
        def fake_post(url, **kw):
            captured.update(url=url, kw=kw)
            return FakeResp()
        cfg = factory.Config(image_api_key="sf-key")
        with unittest.mock.patch.object(factory.requests, "post", side_effect=fake_post):
            data = factory._openai_image(cfg, "manga prompt", None)
        self.assertEqual(data, self._png())
        self.assertEqual(captured["url"], "https://api.siliconflow.cn/v1/images/generations")
        self.assertEqual(captured["kw"]["headers"]["Authorization"], "Bearer sf-key")
        self.assertEqual(captured["kw"]["json"]["model"], "Kwai-Kolors/Kolors")


class TestAntigravityEconomy(unittest.TestCase):
    def setUp(self):
        factory._ag_quota_dead = False
        factory._gemini_quota_dead = False

    def _png(self, color=(30, 30, 200)):
        import io as _io
        buf = _io.BytesIO(); Image.new("RGB", (32, 32), color).save(buf, "PNG")
        return buf.getvalue()

    def test_ag_image_requests_1k_not_2k(self):
        captured = {}
        def fake_stream(cfg, model, body, req_type, timeout=300):
            captured["body"] = body
            return {"candidates": [{"content": {"parts": [
                {"inlineData": {"data": __import__("base64").b64encode(self._png()).decode()}}]}}]}
        with unittest.mock.patch.object(factory, "_ag_stream", side_effect=fake_stream):
            factory._ag_image(factory.Config(), "prompt", None)
        self.assertEqual(captured["body"]["generationConfig"]["imageConfig"]["imageSize"], "1K")

    def test_symbolic_prefers_cloudflare_hero_prefers_antigravity(self):
        # superseded: maximize AG output -> AG first for every panel (see TestMaxAgOutput)
        cfg = factory.Config(cf_token="t", cf_account_id="a")
        with unittest.mock.patch.object(factory, "_ag_image", return_value=self._png((200, 0, 0))), \
                unittest.mock.patch.object(factory, "_cf_image", return_value=self._png((0, 0, 200))):
            self.assertEqual(factory._shot_image_named(cfg, "symbolic", None)[0], "antigravity")
            self.assertEqual(factory._shot_image_named(cfg, "hero", None, hero=True)[0], "antigravity")

    def test_short_window_429_does_not_latch(self):
        calls = []
        def fake_ag(cfg, p, r):
            calls.append(1)
            raise RuntimeError("429 exhausted your capacity reset after 42m35s")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=self._png()), \
                unittest.mock.patch.object(factory, "_sleep", lambda s: None):
            for _ in range(3):
                factory._shot_image(factory.Config(), "p", None)
        self.assertEqual(len(calls), 18)  # 3 backoff attempts x 2 AG models per shot, never latched: refill windows get caught

    def test_long_window_429_latches(self):
        calls = []
        def fake_ag(cfg, p, r):
            calls.append(1)
            raise RuntimeError("429 exhausted your capacity reset after 69h15m40s")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=self._png()):
            for _ in range(3):
                factory._shot_image(factory.Config(), "p", None)
        self.assertEqual(len(calls), 2)  # both AG models tried once, then latched

    def test_empty_stream_retries_once_and_partial_quota_does_not_latch(self):
        png = self._png()
        primary_calls = []

        def fake_ag(cfg, p, r):
            if cfg.ag_image_model == "gemini-nano-banana-3":
                raise RuntimeError("429 exhausted your capacity reset after 69h15m40s")
            primary_calls.append(1)
            if len(primary_calls) <= 2:  # both attempts in shot 1 return an empty stream
                raise RuntimeError("Antigravity gemini-3.1-flash-image stream contained no usable parts")
            return png

        cfg = factory.Config(ag_image_model="gemini-3.1-flash-image",
                             ag_image_models=("gemini-nano-banana-3",))
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_agnes_image", side_effect=RuntimeError("AGNES_API_KEY not set")), \
                unittest.mock.patch.object(factory, "_sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                factory._shot_image(cfg, "p", None)
            self.assertFalse(factory._ag_quota_dead)
            self.assertEqual(factory._shot_image(cfg, "p", None), png)
        self.assertEqual(len(primary_calls), 3)  # 2 attempts on shot 1 + 1 success on shot 2


class TestMaxAgOutput(unittest.TestCase):
    def setUp(self):
        factory._ag_quota_dead = False
        factory._gemini_quota_dead = False

    def _png(self, color=(30, 30, 200)):
        import io as _io
        buf = _io.BytesIO(); Image.new("RGB", (32, 32), color).save(buf, "PNG")
        return buf.getvalue()

    def test_short_window_429_retries_with_backoff_then_succeeds(self):
        png = self._png()
        attempts = []
        def fake_ag(cfg, p, r):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("429 exhausted your capacity reset after 42m35s")
            return png
        sleeps = []
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_sleep", lambda s: sleeps.append(s)):
            self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(sleeps, [15, 45])

    def test_long_window_429_never_retries(self):
        calls = []
        def fake_ag(cfg, p, r):
            calls.append(1)
            raise RuntimeError("429 exhausted your capacity reset after 69h15m40s")
        with unittest.mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                unittest.mock.patch.object(factory, "_agnes_image", return_value=self._png()), \
                unittest.mock.patch.object(factory, "_sleep", lambda s: None):
            factory._shot_image(factory.Config(), "p", None)
        self.assertEqual(len(calls), 2)  # one try per AG image model, no retries

    def test_image_cache_hit_skips_generation(self):
        plan = factory.Plan("T Title Here", "char", [
            factory.Shot("First beat narration here now.", "unique panel alpha", False),
            factory.Shot("Second beat narration follows.", "unique panel beta", False),
        ])
        with tempfile.TemporaryDirectory() as d:
            cfg = factory.Config(agnes_key="k", image_cache_dir=str(Path(d) / "cache"))
            calls = []
            def fake_named(c, prompt, reference, exclude=(), hero=False):
                calls.append(prompt)
                return "agnes", self._png((len(prompt) * 37 % 255, 80, 160))
            with unittest.mock.patch.object(factory, "_shot_image_named", side_effect=fake_named):
                factory.make_images(plan, cfg, Path(d) / "out1")
                n1 = len(calls)
                factory.make_images(plan, cfg, Path(d) / "out2")
            self.assertEqual(n1, 2)
            self.assertEqual(len(calls), 2)  # second run served entirely from cache: zero quota


class TestMalformedJsonTolerance(unittest.TestCase):
    def test_trailing_comma_plan_parses(self):
        # live failure (run 49265860054): Antigravity emitted a trailing comma ->
        # "Expecting property name enclosed in double quotes: line 52" -> slow OpenRouter fallthrough
        payload = ('{"title": "Sukuna Was NEVER One Person", "genre": "Mystery",'
                   ' "hook_card": "NEVER ONE PERSON", "character": "sorcerer",'
                   ' "shots": [{"narration": "Sukuna was never one person here.",'
                   ' "image_prompt": "hero", "character": true,},'
                   ' {"narration": "Chapter 1 already split the name.",'
                   ' "image_prompt": "mask", "character": false,},'
                   ' {"narration": "Did Gege plan this, or is it a reach?",'
                   ' "image_prompt": "book", "character": false,},'
                   ' {"narration": "The dark vessel carried a second voice inside the shrine.",'
                   ' "image_prompt": "vessel", "character": false,},'
                   ' {"narration": "Every fan missed the quiet clue hidden in that first panel.",'
                   ' "image_prompt": "panel", "character": false,},'
                   ' {"narration": "The old carving proves the vessel always held two separate souls.",'
                   ' "image_prompt": "carving", "character": false,},'
                   ' {"narration": "The shrine carving shows two souls inside one body.",'
                   ' "image_prompt": "shrine", "character": false,},'
                   ' {"narration": "Every fan missed that quiet clue in Chapter 1.",'
                   ' "image_prompt": "clue", "character": false,},],}')
        plan = factory.parse_plan(payload)
        self.assertEqual(plan.title, "Sukuna Was NEVER One Person")
        self.assertEqual(len(plan.shots), 8)

    def test_prompt_pronunciation_example_is_concrete_json(self):
        self.assertNotIn("<Japanese proper noun", factory.PROMPT)
        self.assertIn('"Gege": "Geh-geh"', factory.PROMPT)


class TestGenericAnimeLock(unittest.TestCase):
    def _generic_plan(self):
        return factory.parse_plan(json.dumps({
            "title": "Luffy Was NEVER Free Before Chapter 1",
            "genre": "Adventure", "hook_card": "NEVER BEFORE CHAPTER 1",
            "character": "ignored legacy field",
            "visual_subject": {
                "anime_title": "One Piece",
                "character_name": "Monkey D. Luffy",
                "character_visual_spec": "wild black spiky hair, round scar under left eye, straw hat, unbuttoned red vest"},
            "tts_pronunciation_map": {"Luffy": "Loo-fee", "Megumi": "Meh-goo-mee"},
            "shots": [
                {"narration": "Luffy was never just a pirate in Chapter 1.",
                 "image_prompt": "hero portrait standing on a ship deck", "character": False},
                {"narration": "Chapter 1 hides the scar clue in plain sight.",
                 "image_prompt": "a random smiling sailor face close-up", "character": True},
                {"narration": "The straw hat carries the whole promise.",
                 "image_prompt": "straw hat on a wooden post", "character": False},
                {"narration": "The dark ship carried a hidden promise across the quiet sea.",
                 "image_prompt": "ship under storm clouds", "character": False},
                {"narration": "Every careful fan missed the quiet clue inside that first panel.",
                 "image_prompt": "straw hat on a wooden post", "character": False},
                {"narration": "Did the author plan that promise before the very first chapter began?",
                 "image_prompt": "old map with a marked scar", "character": False},
                {"narration": "The quiet clue was hidden inside that very first panel.",
                 "image_prompt": "open book with hat sketch", "character": False},
            ]}))

    def test_subreddits_configurable_list(self):
        self.assertEqual(rt.SUBREDDITS, ["Jujutsushi"])
        seen = []
        def fake(sub):
            seen.append(sub)
            return [_post("A canon clue in Chapter 1 changes everything", pid="op1")]
        th = rt.select_theory(used_path=Path(tempfile.mkdtemp()) / "u.json",
                              fetcher=fake, subs=["OnePiece"])
        self.assertEqual(seen, ["OnePiece"])
        self.assertEqual(th["id"], "op1")
        self.assertEqual(factory.Config().subreddits, ("Jujutsushi",))

    def test_visual_lock_injected_on_beat1_only(self):
        p = self._generic_plan()
        hero = p.shots[0].image_prompt
        self.assertIn("Original seinen manga illustration of Monkey D. Luffy from One Piece", hero)
        self.assertIn("straw hat", hero)
        self.assertIn("full head, hair, and eyes completely inside the frame in the upper third", hero)
        self.assertTrue(p.shots[0].character)  # Beat 1 placement enforced regardless of LLM flags
        for s in p.shots[1:]:
            self.assertFalse(s.character)
            self.assertIn("NO unrelated characters or random human faces", s.image_prompt)
            self.assertIn("environment from One Piece", s.image_prompt)
            self.assertNotIn("Monkey D. Luffy from One Piece, wild", s.image_prompt)

    def test_crop_zoom_defaults_to_upper_third(self):
        import inspect
        self.assertEqual(inspect.signature(factory.crop_zoom).parameters["pan_y"].default, -0.35)
        arr = np.full((200, 100, 3), 255, np.uint8); arr[:60] = (255, 0, 0)
        img = Image.fromarray(arr)
        dflt = np.asarray(factory.crop_zoom(img, 100, 100)).astype(int)
        expl = np.asarray(factory.crop_zoom(img, 100, 100, pan_y=-0.35)).astype(int)
        self.assertTrue(np.array_equal(dflt, expl))

    def test_character_crop_keeps_full_head(self):
        self.assertLessEqual(factory.CHARACTER_CROP[1], -0.8)
        arr = np.full((200, 100, 3), 255, np.uint8); arr[:40] = (255, 0, 0)  # hair band at very top
        img = Image.fromarray(arr)
        out = np.asarray(factory.crop_zoom(img, 100, 60, *factory.CHARACTER_CROP)).astype(int)
        red_top = float(((out[:5, :, 0] > 200) & (out[:5, :, 1] < 100)).mean())
        self.assertGreater(red_top, 0.5)  # head/hair zone survives the landscape hero crop

    def test_audit_pronunciation_pacing_and_canon(self):
        out = factory._phonetic("Mahito healed Mechamaru, Kokichi Muta, before Shibuya; Gege wrote it.")
        for want in ("Mah-hee-toh", "Meh-kah-mah-roo", "Koh-kee-chee", "Moo-tah", "Shee-boo-yah", "Geh-geh"):
            self.assertIn(want, out)
        self.assertNotIn("Mahito", out)
        self.assertLessEqual(factory.PAUSE_S, 0.15)  # trimmed inter-beat silence (160-175 WPM target)
        self.assertTrue(1.05 <= factory.TTS_SPEED <= 1.15)  # 1.2x sounded rushed/robotic (listener test)
        self.assertLessEqual(factory.EDGE_RATE_PCT, 15)  # +35% Edge also too fast (listener test)
        from reddit_theories import CURATED_THEORIES
        mahito = [t for t in CURATED_THEORIES if "mahito" in t["id"]]
        self.assertTrue(mahito and all("053" not in t["title"] + t["selftext"] for t in CURATED_THEORIES))
        self.assertIn("79", mahito[0]["selftext"])
        self.assertIn("Binding Vow", mahito[0]["selftext"])  # corrected Ch.79-80 canon, not Ch.53
        self.assertIn("CANON GROUNDING", factory.PROMPT)

    def test_dynamic_pronunciation_map_tts_only(self):
        p = self._generic_plan()
        self.assertEqual(p.tts_pronunciation_map["Megumi"], "Meh-goo-mee")
        out = factory._phonetic("Megumi met Luffy, then Sukuna laughed.", p.tts_pronunciation_map)
        self.assertIn("Meh-goo-mee", out); self.assertIn("Loo-fee", out); self.assertIn("Soo-koo-nah", out)
        self.assertEqual(p.shots[0].narration, "Luffy was never just a pirate in Chapter 1.")

    def test_prompt_asks_for_visual_subject_and_pronunciation(self):
        self.assertIn("visual_subject", factory.PROMPT)
        self.assertIn("tts_pronunciation_map", factory.PROMPT)
        self.assertIn("Original seinen manga illustration of", factory.PROMPT)


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


if __name__ == "__main__":
    unittest.main()
