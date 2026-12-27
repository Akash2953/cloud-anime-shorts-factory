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


class TestPhonetics(unittest.TestCase):
    def test_required_entries(self):
        want = {"Todo": "Toh-doh", "Shibuya": "Shee-boo-yah",
                "Shinjuku": "Sheen-joo-koo", "Gege": "Geh-geh",
                "Vibraslap": "Vee-brah-slap"}
        for name, respelling in want.items():
            self.assertEqual(factory.BASE_PRONUNCIATION.get(name), respelling)

    def test_phonetic_applies_to_narration(self):
        out = factory._phonetic("Todo claps the Vibraslap in Shinjuku", factory.BASE_PRONUNCIATION)
        self.assertNotIn("Todo", out)          # replaced by respelling
        self.assertIn("Toh-doh", out)
        self.assertIn("Vee-brah-slap", out)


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

    def test_render_video_uses_2pass_loudnorm(self):
        src = inspect.getsource(factory.render_video)
        self.assertIn("_loudnorm_wav", src,
                      "render_video must run the 2-pass loudnorm helper before muxing")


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
