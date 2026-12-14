"""Reddit theory pivot: fetcher/filter/dedup, hybrid prompts, halftone,
KOMA layouts, 124 BPM sidechain mix. Offline only. Run: python -m pytest tests/ -q"""
import json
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
                {"narration": "Step one, the name was spoken like a title.",
                 "image_prompt": "hands holding a split mask", "character": False},
                {"narration": "Step two, the vessel reacts to a second voice.",
                 "image_prompt": "two shadows on a wall diagram", "character": False},
                {"narration": "Did Gege plan this from Chapter 1, or is this a reach?",
                 "image_prompt": "open manga book with spine", "character": False},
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
        self.assertIn("preview", kinds)       # dashed ... box, page2
        kinds10 = {k for i in range(10) for k, _r, _o in factory._panel_layouts(i, 10, 1080, 1920)}
        self.assertIn("preview", kinds10)     # preview beat exists at 10 shots too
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

    def test_124bpm_pulse_on_grid(self):
        bed = factory.synth_bed("theory", 2.0).astype(np.float64)
        sr = factory.SAMPLE_RATE
        beat = 60.0 / 124.0
        def rms_at(t0):
            seg = bed[int(t0 * sr):int(t0 * sr) + sr // 20]
            return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        on = [rms_at(k * beat) for k in range(4)]
        off = [rms_at(k * beat + beat / 2) for k in range(3)]
        self.assertGreater(np.mean(on), np.mean(off) * 1.15, (on, off))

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


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


if __name__ == "__main__":
    unittest.main()
