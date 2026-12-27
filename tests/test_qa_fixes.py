"""QA-fix regression tests (canon lock, frame-1 iris removal, safe zones, phonetics, -14 LUFS).
Run from repo root: python -m pytest tests/ -q"""
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw
import factory

CANON_FACTS = {
    "forbidden_continuity_breaks": ["two normal bandaged hands in the final shot"],
}


class TestCanonLock(unittest.TestCase):
    def test_robotic_prosthetic_blocked(self):
        shot = factory.Shot("Todo swaps with a robotic prosthetic hand", "robot hand", False)
        with self.assertRaises(RuntimeError):
            factory._validate_canon_lock([shot], CANON_FACTS, "t")

    def test_forbidden_continuity_break_blocked(self):
        shot = factory.Shot("Two normal bandaged hands in the final shot", "hands", False)
        with self.assertRaises(RuntimeError):
            factory._validate_canon_lock([shot], CANON_FACTS, "t")

    def test_canon_shot_passes(self):
        shot = factory.Shot("Todo claps the wooden Vibraslap in Shinjuku.", "vibraslap panel", False)
        factory._validate_canon_lock([shot], CANON_FACTS, "t")  # must not raise

    def test_parse_plan_runs_canon_lock(self):
        src = inspect.getsource(factory.parse_plan)
        self.assertIn("_validate_canon_lock", src)

    def _plan_payload(self, title, shots):
        return json.dumps({
            "title": title, "genre": "Mystery", "hook_card": "NEVER ONE PERSON",
            "character": "a marked sorcerer", "shots": shots,
        })

    @staticmethod
    def _valid_shots():
        # 12 shots x 6 words = 72, inside the 26-30s spoken band
        return [{"narration": "Chapter 1 hides named scar clue.", "image_prompt": f"panel {i}"}
                for i in range(12)]

    def test_parse_plan_rejects_title_over_40_chars(self):
        with self.assertRaises(ValueError):
            factory.parse_plan(self._plan_payload(
                "Luffy Was NEVER Conquering The Sea Before Chapter 1", self._valid_shots()))

    def test_parse_plan_keeps_title_at_40_chars(self):
        title = "Mahito Was NEVER Healing Souls Today 79!"  # exactly 40
        self.assertEqual(len(title), 40)
        plan = factory.parse_plan(self._plan_payload(title, self._valid_shots()))
        self.assertEqual(plan.title, title)

    def test_parse_plan_rejects_script_outside_65_75_words(self):
        short = [{"narration": "Beat names Chapter 1.", "image_prompt": "panel"} for _ in range(3)]
        with self.assertRaises(ValueError):
            factory.parse_plan(self._plan_payload("Sukuna Was NEVER One Person", short))
        long = [{"narration": " ".join(["word"] * 20), "image_prompt": "panel"} for _ in range(4)]
        with self.assertRaises(ValueError):
            factory.parse_plan(self._plan_payload("Sukuna Was NEVER One Person", long))

    def test_parse_plan_accepts_script_inside_65_75_words(self):
        plan = factory.parse_plan(self._plan_payload("Sukuna Was NEVER One Person", self._valid_shots()))
        words = sum(len(s.narration.split()) for s in plan.shots)
        self.assertTrue(65 <= words <= 75, words)

    def test_canon_facts_file_loads(self):
        facts = factory._load_canon_facts()
        self.assertIsNotNone(facts, "canon_facts.json must exist and parse at repo root")
        self.assertIn("forbidden_continuity_breaks", facts)
        phrase = "bandaged left stump with wooden vibraslap strapped on, never two normal hands"
        self.assertIn(phrase, facts["characters"]["Todo"]["visual_spec"])
        ch260 = [r for r in facts["props"]["Vibraslap"]["scene_refs"] if r["chapter"] == "260"]
        self.assertTrue(ch260 and phrase in ch260[0]["description"],
                        "Todo Ch. 260 canon ref must keep the single bandaged left stump + wooden Vibraslap")


class TestFrameOneScrollStop(unittest.TestCase):
    """Frame 1 must open 100% full-bleed: no shutter iris, no spoiler banner."""

    def test_no_iris_at_frame_zero(self):
        src = inspect.getsource(factory.render_video)
        self.assertNotIn("_draw_shutter_iris(frame, main_rect", src,
                          "render_video must not draw the iris over frame 1")
        self.assertNotIn("f / fps < 0.42", src,
                         "the 0.42s frame-0 iris block must be gone")

    def test_iris_still_exists_for_midvideo(self):
        self.assertTrue(callable(factory._draw_shutter_iris),
                        "iris helper must survive for mid-video beat transitions")

    def test_no_hook_card_flash_on_frame_one(self):
        src = inspect.getsource(factory.render_video)
        self.assertNotIn("_hook_card(draw, hook_text", src,
                          "frame-1 spoiler banner (hook card flash) must be removed")


class TestInkCoverageGate(unittest.TestCase):
    def _img(self, ink_frac: float) -> "Image.Image":
        from PIL import Image
        arr = np.full((100, 100, 3), factory.PAPER_CREAM, dtype=np.uint8)
        arr[: int(100 * ink_frac), :, :] = 16  # near-black ink
        return Image.fromarray(arr, "RGB")

    def test_coverage_measure(self):
        self.assertAlmostEqual(factory._ink_coverage(self._img(0.8)), 0.8, places=2)
        self.assertAlmostEqual(factory._ink_coverage(self._img(0.5)), 0.5, places=2)

    def test_enforce_accepts_dense_panel(self):
        img = self._img(0.8)
        self.assertIs(factory._enforce_ink_coverage(img, 1), img,
                      "dense panels must be returned unchanged")

    def test_auto_scale_recovery(self):
        img = self._img(0.6)
        recovered = factory._enforce_ink_coverage(img, 1)
        self.assertIsNot(recovered, img)
        self.assertGreaterEqual(factory._ink_coverage(recovered), 0.75)

    def test_auto_scale_failure(self):
        with self.assertRaisesRegex(RuntimeError, "auto-scale/crop failed"):
            factory._enforce_ink_coverage(self._img(0.3), 1)


class TestCaptionSafeZones(unittest.TestCase):
    """Captions must land inside y=14%..74%, x=8%..82% of the frame."""

    def _captured_rect(self, Wd=1080, Hd=1920, y=1200):
        from PIL import Image, ImageDraw
        frame = Image.new("RGB", (Wd, Hd), factory.PAPER)
        draw = ImageDraw.Draw(frame)
        rects = []
        orig_rect = ImageDraw.ImageDraw.rectangle

        def spy(d, box, **kw):
            rects.append(box)
            return orig_rect(d, box, **kw)

        ImageDraw.ImageDraw.rectangle = spy
        try:
            factory._impact_caption(draw, "Boogie Woogie swapped them", y, Wd, Hd, progress=0.5,
                                    spot=(218, 41, 28))
        finally:
            ImageDraw.ImageDraw.rectangle = orig_rect
        return rects

    def test_caption_inside_safe_zone(self):
        rects = self._captured_rect()
        self.assertTrue(rects, "caption must draw at least one ink box")
        Wd, Hd = 1080, 1920
        for x0, y0, x1, y1 in rects:
            self.assertGreaterEqual(min(x0, y0), 0)
            self.assertLessEqual(max(x1, y1), max(Wd, Hd))
        # main caption box (largest rect) must sit inside the Shorts safe zone
        x0, y0, x1, y1 = max(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
        self.assertGreaterEqual(y0, int(Hd * 0.14) - 2)
        self.assertLessEqual(y1, int(Hd * 0.74) + 2)
        self.assertGreaterEqual(x0, int(Wd * 0.08) - 2)
        self.assertLessEqual(x1, int(Wd * 0.82) + 2)

    def test_render_loop_clamps_caption_y(self):
        src = inspect.getsource(factory.render_video)
        self.assertIn("0.14", src)
        self.assertIn("0.74", src)

    def test_impact_caption_box_covers_full_line_including_last_word(self):
        from PIL import Image, ImageDraw
        Wd, Hd = 1080, 1920
        frame = Image.new("RGB", (Wd, Hd), factory.PAPER)
        draw = ImageDraw.Draw(frame)
        rects, texts = [], []
        orig_rect = ImageDraw.ImageDraw.rectangle
        orig_text = ImageDraw.ImageDraw.text

        def rect_spy(d, box, **kw):
            rects.append(box)
            return orig_rect(d, box, **kw)

        def text_spy(d, xy, text, **kw):
            texts.append((xy, text, kw.get("font")))
            return orig_text(d, xy, text, **kw)

        ImageDraw.ImageDraw.rectangle = rect_spy
        ImageDraw.ImageDraw.text = text_spy
        try:
            factory._impact_caption(
                draw, "Extraordinary Sorcerer Channels Cursed Energy",
                y=1200, Wd=Wd, Hd=Hd, progress=0.0, spot=(218, 41, 28))
        finally:
            ImageDraw.ImageDraw.rectangle = orig_rect
            ImageDraw.ImageDraw.text = orig_text
        self.assertGreaterEqual(len(rects), 2)
        self.assertGreaterEqual(len(texts), 2)
        main_box = rects[-1]  # first rect is the offset shadow, second is the ink box
        right_edges = [xy[0] + draw.textlength(text, font=font) for xy, text, font in texts]
        self.assertLessEqual(max(right_edges), main_box[2],
                             "final highlighted word spills past the black caption box")
        self.assertGreaterEqual(main_box[2] - max(right_edges), 5,
                                "black caption box must include right padding after the last word")


class TestPhraseAwareCaptions(unittest.TestCase):
    def test_named_entity_never_splits(self):
        text = "Todo's Boogie Woogie swapped them across Shinjuku"
        chunks = factory._caption_chunks(text)
        joined = [" ".join(c) for c in chunks]
        for j in joined:
            self.assertNotEqual(j, "BOOGIE", "single half of the named entity must never flash alone")
            self.assertNotEqual(j, "WOOGIE", "single half of the named entity must never flash alone")

    def test_entities_present_exactly_once(self):
        text = "Chapter 260 held 50 swaps"
        flat = [w for c in factory._caption_chunks(text) for w in c]
        self.assertEqual(flat.count("BOOGIE"), 0)  # sanity
        self.assertIn("260", flat)  # number survives chunking
        self.assertIn("50", flat)

    def test_every_word_captured(self):
        text = "the swap never missed once in Shinjuku"
        flat = [w for c in factory._caption_chunks(text) for w in c]
        self.assertEqual(len(flat), len(text.upper().split()))

    def test_chapter_number_never_splits(self):
        chunks = factory._caption_chunks("You've read Todo's Chapter 260 swap backwards.")
        self.assertTrue(any("CHAPTER" in c and "260" in c for c in chunks), chunks)
        self.assertFalse(any("CHAPTER" in c and "260" not in c for c in chunks), chunks)
        self.assertFalse(any("260" in c and "CHAPTER" not in c for c in chunks), chunks)

    def test_character_and_technique_names_never_split(self):
        chunks = factory._caption_chunks(
            "In Shinjuku Showdown, Aoi Todo used Boogie Woogie on Sukuna.")
        for left, right in (("AOI", "TODO"), ("BOOGIE", "WOOGIE")):
            self.assertTrue(any(left in c and right in c for c in chunks), chunks)
            self.assertFalse(any(left in c and right not in c for c in chunks), chunks)
            self.assertFalse(any(right in c and left not in c for c in chunks), chunks)

    def test_locked_phrase_is_case_insensitive(self):
        chunks = factory._caption_chunks("aoi todo and boogie woogie changed chapter 260")
        flat = [" ".join(c) for c in chunks]
        self.assertTrue(any("AOI TODO" in c for c in flat), flat)
        self.assertTrue(any("BOOGIE WOOGIE" in c for c in flat), flat)
        self.assertTrue(any("CHAPTER 260" in c for c in flat), flat)

    def test_initials_and_colon_extended_names_never_split(self):
        cases = (
            ("Watch out for Monkey D. Luffy now.", "MONKEY", "LUFFY"),
            ("Gojo used Cursed Technique Lapse: Blue.", "CURSED TECHNIQUE", "BLUE"),
            ("Sukuna cast Domain Expansion: Malevolent Shrine.", "DOMAIN EXPANSION", "MALEVOLENT"),
        )
        for text, left, right in cases:
            flat = [" ".join(c) for c in factory._caption_chunks(text)]
            self.assertTrue(any(left in c and right in c for c in flat), (text, flat))


class TestPhonetics(unittest.TestCase):
    def test_required_entries(self):
        want = {"Todo": "Toh-doh", "Shibuya": "Shee-boo-yah",
                "Shinjuku": "Sheen-joo-koo", "Gege": "Geh-geh",
                "Vibraslap": "Vy-bruh-slap"}
        for name, respelling in want.items():
            self.assertEqual(factory.BASE_PRONUNCIATION.get(name), respelling)

    def test_phonetic_applies_to_narration(self):
        out = factory._phonetic("Todo claps the Vibraslap in Shinjuku", factory.BASE_PRONUNCIATION)
        self.assertNotIn("Todo", out)          # replaced by respelling
        self.assertIn("Toh-doh", out)
        self.assertIn("Vy-bruh-slap", out)
        self.assertNotIn("Vee-brah-slap", out)


class TestScriptHygieneAndUploadTags(unittest.TestCase):
    def test_double_punctuation_sanitized_in_script_and_captions(self):
        self.assertEqual(
            factory._sanitize_script_text("Did Todo's swap break canon,."),
            "Did Todo's swap break canon,",
        )
        flat = [w for c in factory._caption_chunks("Did Todo's swap break canon,.") for w in c]
        self.assertIn("CANON,", flat)
        self.assertNotIn("CANON,.", flat)

    def test_parse_plan_sanitizes_double_punctuation(self):
        shots = [{"narration": "Did Todo's swap break canon,.", "image_prompt": "panel 1"}]
        shots += [{"narration": "Chapter 1 hides named scar clue.", "image_prompt": f"panel {i}"}
                  for i in range(2, 13)]
        plan = factory.parse_plan(json.dumps({
            "title": "Why Did Todo Swap 50 Times A Second?", "genre": "Mystery",
            "hook_card": "NEVER ONE PERSON", "character": "a marked sorcerer", "shots": shots,
        }))
        self.assertEqual(plan.shots[0].narration, "Did Todo's swap break canon,")

    def test_improve_plan_never_appends_period_after_colon(self):
        src = inspect.getsource(factory.improve_plan)
        self.assertIn('".!?,:;"', src)

    def test_title_case_common_words_not_tagged(self):
        shots = [factory.Shot("Sukuna fired a cursed strike at Todo in Shinjuku.", "x", True),
                 factory.Shot("The blow missed when Todo swapped.", "y", False)]
        plan = factory.Plan("Sukuna Was NEVER One Person", "c", shots, genre="Mystery",
                            visual_subject={"anime_title": "Jujutsu Kaisen",
                                            "character_name": "Sukuna"})
        _, tags = factory.build_upload_text(plan)
        self.assertNotIn("Person", tags)
        self.assertNotIn("NEVER", tags)

    def test_upload_tags_filter_stopwords_and_possessives(self):
        shots = [
            factory.Shot("You've read Todo's Chapter 260 swap backwards.", "vibraslap", True),
            factory.Shot("In Shinjuku Showdown, Aoi Todo didn't clap his bandaged hands at all.", "hands", False),
            factory.Shot("He rattled a Vibraslap.", "vibraslap", False),
            factory.Shot("Boogie Woogie trades positions within 20 meters, and every target keeps its momentum.", "swap", False),
            factory.Shot("The Vibraslap's tang doesn't stop.", "rattle", False),
            factory.Shot("One shake fires 50 swaps per second.", "vibraslap", False),
            factory.Shot("So Sukuna can't track where any strike actually lands.", "sukuna", False),
            factory.Shot("Hands never clap.", "hands", False),
            factory.Shot("Velocity carries over.", "arrows", False),
            factory.Shot("The beat wins.", "beat", False),
            factory.Shot("Did Todo's swap break canon,.", "canon", False),
            factory.Shot("or outsmart Sukuna?", "eyes", False),
        ]
        plan = factory.Plan(
            "Why Did Todo Swap 50 Times A Second?", "bandaged sorcerer", shots,
            genre="Mystery",
            visual_subject={"anime_title": "Jujutsu Kaisen", "character_name": "Aoi Todo"},
        )
        desc, tags = factory.build_upload_text(plan)
        self.assertEqual(len(tags), 12)
        lowered = {t.lower() for t in tags}
        for bad in ("did", "times", "second", "todo's", "chapter", "swap"):
            self.assertNotIn(bad, lowered, tags)
        self.assertTrue(all("'" not in t and "’" not in t for t in tags), tags)
        self.assertIn("Jujutsu Kaisen", tags)
        self.assertIn("Vibraslap", tags)
        self.assertNotIn("canon,.", desc)


class TestTrimSilenceMargin(unittest.TestCase):
    def test_default_margin_is_20ms(self):
        sig = inspect.signature(factory._trim_silence)
        self.assertEqual(sig.parameters["margin_ms"].default, 20)


class TestTwistSilenceBeat(unittest.TestCase):
    def test_018s_gap_before_last_clip(self):
        sr = factory.SAMPLE_RATE
        clips = [np.full(int(0.5 * sr), 0.5, dtype=np.float32) for _ in range(4)]
        plain, _ = factory.build_track(clips)
        twist, _ = factory.build_track(clips, twist_silence_s=0.18)
        # the designed beat replaces the default PAUSE_S pause before the twist clip,
        # so the track grows by (0.18s - PAUSE_S)
        self.assertEqual(len(twist) - len(plain),
                         int(0.18 * sr) - int(factory.PAUSE_S * sr))
        # and the total gap before the last clip is 0.18s of silence:
        # last clip starts at len(twist) - len(last clip)
        last_clip_len = len(clips[-1])
        gap_end = len(twist) - last_clip_len
        # find where silence begins before it: walk back over zeros
        arr = np.abs(twist[:gap_end])
        nz = np.flatnonzero(arr > 1e-4)
        gap_start = int(nz[-1]) + 1 if nz.size else 0
        measured_gap = (gap_end - gap_start) / sr
        self.assertAlmostEqual(measured_gap, 0.18, delta=0.005)


class TestLoudnormMastering(unittest.TestCase):
    def test_two_pass_loudnorm_reaches_target(self):
        import soundfile as sf
        sr = factory.SAMPLE_RATE
        t = np.arange(int(3.0 * sr)) / sr
        quiet = 0.05 * np.sin(2 * np.pi * 220.0 * t)  # ~-26 LUFS sine, quiet like the QA report
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw.wav"
            norm = tmp / "norm.wav"
            sf.write(str(raw), quiet, sr, subtype="PCM_16")
            factory._loudnorm_wav(raw, norm)
            self.assertTrue(norm.exists())
            measure = subprocess.run(
                ["ffmpeg", "-i", str(norm), "-af",
                 "loudnorm=I=-14:TP=-1.0:LRA=7:print_format=json", "-f", "null", "-"],
                capture_output=True, text=True).stderr
            m = None
            buf, collecting = [], False
            for line in measure.splitlines():
                s = line.strip()
                if s.startswith("{") and not collecting:
                    collecting, buf = True, [s]
                elif collecting:
                    buf.append(s)
                    if s.endswith("}"):
                        m = json.loads("\n".join(buf))
                        break
            self.assertIsNotNone(m, f"could not parse loudnorm JSON:\n{measure[-400:]}")
            lufs = float(m["input_i"])
            self.assertLess(abs(lufs - (-14.0)), 2.0,
                            f"normalized loudness {lufs} LUFS is not within 2 LU of -14")
            self.assertLessEqual(float(m["input_tp"]), -1.0,
                                 f"normalized true peak {m['input_tp']} dBTP exceeds -1.0")

    def test_loudnorm_true_peak_stays_safe_after_aac(self):
        import soundfile as sf
        sr = factory.SAMPLE_RATE
        t = np.arange(int(2.5 * sr)) / sr
        audio = 0.06 * np.sin(2 * np.pi * 220.0 * t) + 0.03 * np.sin(2 * np.pi * 1320.0 * t)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw, norm, aac = tmp / "raw.wav", tmp / "norm.wav", tmp / "clip.m4a"
            sf.write(str(raw), audio, sr, subtype="PCM_16")
            factory._loudnorm_wav(raw, norm)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(norm),
                            "-c:a", "aac", "-b:a", "192k", str(aac)], check=True)
            measure = subprocess.run(
                ["ffmpeg", "-hide_banner", "-nostats", "-i", str(aac), "-af",
                 "loudnorm=I=-14:TP=-1.0:LRA=7:print_format=json", "-f", "null", "-"],
                capture_output=True, text=True).stderr
            m = json.loads(measure[measure.find("{"):measure.rfind("}") + 1])
            self.assertLessEqual(float(m["input_tp"]), -1.0,
                                 f"AAC true peak {m['input_tp']} dBTP exceeds -1.0")

    def test_render_video_uses_2pass_loudnorm(self):
        src = inspect.getsource(factory.render_video)
        self.assertIn("_loudnorm_wav", src,
                      "render_video must run the 2-pass loudnorm helper before muxing")

    def test_render_video_encodes_crf18_medium(self):
        src = inspect.getsource(factory.render_video)
        self.assertIn('"-crf", "18"', src)
        self.assertIn('"-preset", "medium"', src)


class TestTransitionsAndEndBanner(unittest.TestCase):
    def _grab_frame(self, mp4: Path, frame_idx: int, dest: Path) -> "np.ndarray":
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(mp4),
             "-vf", f"select=eq(n\\,{frame_idx})", "-frames:v", "1", str(dest)],
            check=True)
        return np.asarray(Image.open(dest).convert("RGB")).astype(int)

    def test_final_split_never_blanks_and_end_banner_stays_above_dead_zone(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plan = factory.Plan("Sukuna Was NEVER One Person", "c", [
                factory.Shot("First beat stays bright here.", "x", True),
                factory.Shot("or outsmart Sukuna?", "y", False),
            ], genre="Mystery", hook_card="X")
            frames = []
            for j in range(2):
                p = tmp / f"s{j}.png"
                Image.new("RGB", (270, 480), (20, 20, 20)).save(p)
                frames.append(p)
            out = tmp / "c.mp4"
            # 0.5s shot 0 + 1.0s final shot at 10fps => final shot starts on frame 5
            factory.render_video(plan, frames, np.zeros(factory.SAMPLE_RATE * 2, dtype=np.float32),
                                 [0.5, 1.0], out, size=(270, 480), fps=10)
            h, w = 480, 270
            first_final = self._grab_frame(out, 5, tmp / "f5.png")
            panel_zone = first_final[int(h * 0.12):int(h * 0.55), int(w * 0.1):int(w * 0.9)]
            dark_frac = float((panel_zone.mean(axis=2) < 120).mean())
            self.assertGreater(dark_frac, 0.15,
                               f"final split opens on a blank beige frame (dark frac {dark_frac:.2f})")
            late = self._grab_frame(out, 13, tmp / "f13.png")
            red = np.abs(late - np.array(factory.VERMILION)).max(axis=2) < 30
            self.assertGreater(float(red[int(h * 0.68):int(h * 0.74), int(w * 0.1):int(w * 0.9)].mean()),
                               0.1, "TO BE CONTINUED bar should sit above the y=0.74 dead zone")
            self.assertLess(float(red[int(h * 0.94):int(h * 0.99), int(w * 0.1):int(w * 0.9)].mean()),
                            0.05, "TO BE CONTINUED bar must stay out of the bottom Shorts UI dead zone")


class TestDirectionPlan(unittest.TestCase):
    def test_four_pillars_present(self):
        plan = factory.Plan("t", "c", [factory.Shot(f"beat {i}", f"img {i}") for i in range(12)])
        entries = factory._direction_plan(plan, 28.0)
        pillars = {e["pillar"] for e in entries}
        self.assertTrue({"movement", "light", "camera", "sound"} <= pillars,
                        f"direction plan must cover all 4 pillars, got {pillars}")

    def test_moves_every_window(self):
        plan = factory.Plan("t", "c", [factory.Shot(f"beat {i}", f"img {i}") for i in range(12)])
        entries = factory._direction_plan(plan, 28.0)
        for e in entries:
            self.assertGreaterEqual(e["moves"], 1)
            self.assertLessEqual(e["segment_dur"], 2.3,
                                 "no segment may exceed the 2.2s no-linear-slide window")

    def test_camera_moves_vary(self):
        plan = factory.Plan("t", "c", [factory.Shot(f"beat {i}", f"img {i}") for i in range(12)])
        entries = factory._direction_plan(plan, 28.0)
        directions = {e["direction"] for e in entries}
        self.assertTrue({"punch_in", "pan", "pullback"} <= directions,
                        f"camera moves must vary, got {directions}")


class TestDirectionPlanWiring(unittest.TestCase):
    """Eased camera motion: the 4-pillar direction plan must drive per-frame
    transforms inside render_video (no static holds, no linear slides)."""

    def test_ease_in_out_cubic_is_not_linear(self):
        e = factory._ease_in_out_cubic
        self.assertAlmostEqual(e(0.0), 0.0, places=5)
        self.assertAlmostEqual(e(1.0), 1.0, places=5)
        self.assertAlmostEqual(e(0.5), 0.5, places=5)
        # quarter points must deviate from the linear line (slow start / slow end)
        self.assertLess(e(0.25), 0.25, "ease must start slow (below the linear line)")
        self.assertGreater(e(0.75), 0.75, "ease must end slow (above the linear line)")
        # clamps out-of-range input instead of overshooting
        self.assertEqual(e(-1.0), 0.0)
        self.assertEqual(e(2.0), 1.0)

    def test_render_video_wires_direction_plan(self):
        src = inspect.getsource(factory.render_video)
        self.assertIn("_direction_plan", src,
                      "render_video must compute the direction plan")
        self.assertIn("active_segment", src,
                      "render_video must map global time to an active segment")
        self.assertNotIn("cx_off = int((zwc - rw) * (t if i % 2 == 0 else 1 - t))", src,
                         "the old linear slide must be gone")
        self.assertIn("cam_zoom", src, "camera segment must punch in (zoom)")
        self.assertIn("cam_pan", src, "pan segments must shift the window")

    def test_rendered_frames_exhibit_camera_motion(self):
        """A >3s single shot must show eased per-frame transform motion in the
        rendered output (frames 1s/2s/3s apart differ in the panel interior)."""
        import subprocess as sp
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plan = factory.Plan("T", "c", [factory.Shot("One long held beat.", "grid", False)],
                                genre="Mystery", hook_card="X")
            # 8px grid on BOTH axes so horizontal AND vertical window shifts
            # change the pixels; a single-image plan so every panel is the same source
            base = np.tile((np.arange(270, dtype=np.int16) % 256).astype(np.uint8), (480, 1))
            arr = np.stack([base, base, base], axis=2)
            src_img = Image.fromarray(arr, "RGB")
            draw = ImageDraw.Draw(src_img)
            for i in range(0, 270, 8):
                draw.line([(i, 0), (i, 480)], fill=factory.INK, width=2)
            for j in range(0, 480, 8):
                draw.line([(0, j), (270, j)], fill=factory.INK, width=2)
            (tmp / "s0.png").write_bytes(_png_bytes(src_img))
            frames = [tmp / "s0.png"]
            track = np.zeros(factory.SAMPLE_RATE * 4, dtype=np.float32)
            out = tmp / "clip.mp4"
            factory.render_video(plan, frames, track, [4.0], out, size=(270, 480), fps=8)
            grabs = {}
            for at in ("1.0", "2.0", "3.0"):
                p = tmp / f"f{at}.png"
                sp.run(["ffmpeg", "-y", "-v", "error", "-ss", at, "-i", str(out),
                        "-frames:v", "1", str(p)], check=True)
                grabs[at] = np.asarray(Image.open(p).convert("L"), dtype=np.int16)
            # panel interior only (skip paper margins/borders/caption zone)
            inter = (slice(100, 300), slice(60, 210))
            d_12 = float(np.abs(grabs["1.0"][inter] - grabs["2.0"][inter]).mean())
            d_23 = float(np.abs(grabs["2.0"][inter] - grabs["3.0"][inter]).mean())
            d_13 = float(np.abs(grabs["1.0"][inter] - grabs["3.0"][inter]).mean())
            self.assertGreater(max(d_12, d_23, d_13), 5.0,
                               f"frames across a 4s shot are static (max interior MAD {max(d_12, d_23, d_13):.2f}); "
                               "eased camera moves must move the window")


def _png_bytes(img: "Image.Image") -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


if __name__ == "__main__":
    unittest.main()
