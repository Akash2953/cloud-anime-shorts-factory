"""yt-skills integration: hookscore + title lint (story_scorer), yt-seo upload text,
research seeds injection (factory), yt-viral ranking + rea-video seed extraction (tools/research.py).
Offline: fake yt-dlp JSON and fake rea-video package dirs. Run: python -m pytest tests/ -q"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory  # noqa: E402
from story_scorer import hook_score, score_plan  # noqa: E402

_spec = importlib.util.spec_from_file_location("research_tool", Path(__file__).resolve().parent.parent / "tools" / "research.py")
research = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(research)


class TestHookscoreIntegration(unittest.TestCase):
    def test_hookscore_separates_creator_hook_from_summary(self):
        strong = hook_score("Why will you lose everything you saved if you miss these 97 hidden details?")
        weak = hook_score("Today in this video we will explore the amazing incredible secret history")
        self.assertEqual(set(strong["properties"]), {"SPECIFICITY", "ADDRESS", "STAKES", "CURIOSITY", "BREVITY"})
        self.assertGreater(strong["verdict"], weak["verdict"] + 15)
        self.assertIn(strong["band"], ("STRONG", "WORKABLE", "WEAK"))
        self.assertTrue(strong["weakest"])

    def test_beat1_template_clears_weak_band(self):
        # The shipped video's declarative hook scored 36 WEAK (ADDRESS/CURIOSITY floors);
        # the PROMPT's new direct-address shape must score WORKABLE.
        old = hook_score("Sukuna was never just one single cursed sorcerer.")
        new = hook_score("You missed why Sukuna was never one person in Chapter 1?")
        self.assertEqual(old["verdict"], 36)
        self.assertGreaterEqual(new["verdict"], 55)
        self.assertIn("You missed why", factory.PROMPT)

    def test_hooksscore_panel_shows_in_hook_detail(self):
        r = score_plan("Mahito Was NEVER Healing Souls",
                       ["Never believe Mahito healed Mechamaru in Chapter 79.",
                        "Kokichi Muta made a Binding Vow for a healthy body in Chapter 79."])
        self.assertIn("hookscore", r["dimensions"]["HOOK"]["detail"])


class TestTitleLint(unittest.TestCase):
    def test_mobile_and_vague_penalties(self):
        clean = score_plan("Mahito Was NEVER Healing Souls", ["Never believe Mahito healed Mechamaru in Chapter 79."])
        messy = score_plan("The Amazing Epic Tale Of Mahito Healing Souls In Chapter 79",
                           ["Never believe Mahito healed Mechamaru in Chapter 79."])
        d = messy["dimensions"]["PACKAGING"]["detail"]
        self.assertIn(">40", d)
        self.assertIn("vague", d)
        self.assertLess(messy["dimensions"]["PACKAGING"]["score"], clean["dimensions"]["PACKAGING"]["score"])


class TestSeoUploadText(unittest.TestCase):
    def test_snippet_first_description_and_disambiguation_tags(self):
        shots = [factory.Shot("Never believe Mahito healed Mechamaru in Chapter 79.", "hand", True),
                 factory.Shot("Kokichi Muta made a Binding Vow in Shibuya's underground.", "seal", False)]
        shots += [factory.Shot(f"Panel {i} hides scar clue.", f"panel {i}", False)
                  for i in range(2, 12)]  # 68 spoken words total
        plan = factory.Plan("Mahito Was NEVER Healing Souls", "patchwork sorcerer", shots,
                            visual_subject={"anime_title": "Jujutsu Kaisen", "character_name": "Mahito",
                                            "character_visual_spec": "patchwork face scars"})
        desc, tags = factory.build_upload_text(plan)
        lines = [ln for ln in desc.splitlines() if ln.strip()]
        self.assertEqual(lines[0], "Never believe Mahito healed Mechamaru in Chapter 79.")
        self.assertIn("Binding Vow", lines[1])  # evidence beat is the snippet's second line
        self.assertEqual(len(lines), 3, "description is two search lines + one hashtag line only")
        self.assertNotIn("Panel 2", desc, "full script must not be pasted again")
        hashtags = lines[2].split()
        self.assertTrue(all(h.startswith("#") for h in hashtags), hashtags)
        self.assertTrue(5 <= len(hashtags) <= 6, hashtags)
        self.assertNotIn("#shorts", desc)
        self.assertEqual(len(tags), 12)
        self.assertEqual(len(tags), len({t.lower() for t in tags}))
        self.assertIn("Jujutsu Kaisen", tags)
        self.assertNotIn("shorts", tags)  # generic filler is not a targeted tag


class TestResearchSeedsBlock(unittest.TestCase):
    def test_block_from_file_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "seeds.json"
            self.assertEqual(factory._research_seeds_block(p), "")
            p.write_text(json.dumps({"guidance": ["cut every 2s"],
                                     "winners": [{"multiple": 12.5, "formula": "The Question", "title": "Why X?"}]}))
            block = factory._research_seeds_block(p)
            self.assertIn("cut every 2s", block)
            self.assertIn("12.5x winner (The Question)", block)


class TestResearchTool(unittest.TestCase):
    def test_rank_videos_multiple_and_thin_skip(self):
        rows = ([{"channel": "A", "title": "Why did Gojo hide his eyes?", "views": v, "url": f"u{v}"}
                 for v in (100, 100, 100, 100, 1000)]
                + [{"channel": "B", "title": "x", "views": v, "url": f"b{v}"} for v in (50, 5000)])
        out, thin = research.rank_videos(rows, min_multiple=2.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["multiple"], 10.0)
        self.assertEqual(thin, [("B", 2)])

    def test_rows_from_yt_dlp(self):
        rows = research.rows_from_yt_dlp(
            {"entries": [{"id": "abc", "title": "T", "view_count": 42, "duration": 40, "channel": "AniPunch"},
                         {"no_id": True}]}, "fallback")
        self.assertEqual(rows, [{"channel": "AniPunch", "title": "T", "views": 42,
                                 "url": "https://www.youtube.com/watch?v=abc", "duration": 40}])

    def test_cookie_args_precedence(self):
        self.assertEqual(research.cookie_args(env={}), [])
        self.assertEqual(research.cookie_args(cookies="c.txt", env={}), ["--cookies", "c.txt"])
        self.assertEqual(research.cookie_args(cookies="c.txt", cookies_from_browser="chrome", env={}),
                         ["--cookies-from-browser", "chrome"])
        self.assertEqual(research.cookie_args(env={"YTDLP_COOKIES": "env.txt"}), ["--cookies", "env.txt"])

    def test_extract_seeds_from_fake_rea_package(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "packaging").mkdir()
            (root / "packaging" / "subtitles.srt").write_text(
                "1\n00:00:00,500 --> 00:00:02,000\nNever believe Mahito healed him\n\n"
                "2\n00:00:02,000 --> 00:00:04,000\nChapter 79 was a Binding Vow trap today\n")
            (root / "video").mkdir()
            (root / "video" / "rhythm.md").write_text("Pace: 18.0 cuts per minute, median shot length 2.8 seconds.\n")
            (root / "VIDEO.md").write_text("made_mix: code/template render 80% + still pan/zoom 20%\n")
            seeds = research.extract_seeds(root, {"title": "W", "formula": "The Question", "multiple": 9.0})
            self.assertEqual(seeds["first_cue_at"], 0.5)
            self.assertEqual(seeds["cue_count"], 2)
            self.assertEqual(seeds["cuts_per_minute"], 18.0)
            self.assertEqual(seeds["typical_shot_seconds"], 2.8)
            self.assertIn("code/template", seeds["made_mix"])
            guidance = research.build_guidance([seeds])
            self.assertTrue(any("18x/min" in g for g in guidance))
            self.assertTrue(any("Question" in g for g in guidance))


class TestEdgeTts(unittest.TestCase):
    def _fake_edge(self, captured, fail=False):
        import types
        import numpy as np
        import soundfile as sf

        class Communicate:
            def __init__(self, text, voice, rate=None, **kw):
                captured.update(text=text, voice=voice, rate=rate)

            async def save(self, path):
                if fail:
                    raise RuntimeError("throttled")
                t = np.arange(factory.SAMPLE_RATE // 2) / factory.SAMPLE_RATE
                sf.write(path, (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32"), factory.SAMPLE_RATE)

        fake = types.ModuleType("edge_tts")
        fake.Communicate = Communicate
        return fake

    def test_edge_voice_mapping_and_passthrough(self):
        self.assertEqual(factory._edge_voice("bm_george"), "en-GB-RyanNeural")
        self.assertEqual(factory._edge_voice("af_heart"), "en-US-EmmaNeural")
        self.assertEqual(factory._edge_voice("en-GB-SoniaNeural"), "en-GB-SoniaNeural")
        self.assertEqual(factory._edge_voice("unknown"), "en-US-ChristopherNeural")

    def test_narrate_edge_sends_phonetic_text_and_rate(self):
        import os
        import unittest.mock as mock
        captured = {}
        with mock.patch.dict(sys.modules, {"edge_tts": self._fake_edge(captured)}), \
                mock.patch.dict(os.environ, {"TTS_BACKEND": "edge"}):
            clips = factory.narrate(["Never believe Mahito healed Mechamaru in Chapter 79."], "bm_george")
        self.assertEqual(captured["voice"], "en-GB-RyanNeural")
        self.assertEqual(captured["rate"], f"+{factory.EDGE_RATE_PCT}%")
        self.assertIn("Mah-hee-toh", captured["text"])
        self.assertGreaterEqual(len(clips[0]), factory.SAMPLE_RATE // 2)

    def test_trim_silence_strips_padding(self):
        import numpy as np
        speech = (0.3 * np.sin(np.arange(factory.SAMPLE_RATE) / factory.SAMPLE_RATE * 220)).astype(np.float32)
        padded = np.concatenate([np.zeros(factory.SAMPLE_RATE // 2, dtype=np.float32), speech,
                                 np.zeros(factory.SAMPLE_RATE // 2, dtype=np.float32)])
        trimmed = factory._trim_silence(padded)
        self.assertLess(len(trimmed), len(speech) + factory.SAMPLE_RATE * 0.1)  # ~0.5s padding gone each side
        self.assertGreater(len(trimmed), len(speech) * 0.9)
        self.assertEqual(factory._trim_silence(np.zeros(100, dtype=np.float32)).size, 100)  # all-silent untouched

    def test_narrate_edge_falls_back_to_kokoro(self):
        import os
        import unittest.mock as mock
        import numpy as np
        sentinel = [np.zeros(factory.SAMPLE_RATE, dtype=np.float32)]
        with mock.patch.dict(sys.modules, {"edge_tts": self._fake_edge({}, fail=True)}), \
                mock.patch.dict(os.environ, {"TTS_BACKEND": "edge"}), \
                mock.patch.object(factory, "_narrate_kokoro", return_value=sentinel) as kok:
            out = factory.narrate(["Never believe Mahito healed him."], "en-GB-RyanNeural")
        self.assertIs(out, sentinel)
        self.assertEqual(kok.call_args[0][1], "bm_george")  # Edge name mapped back for Kokoro


class TestAgModelListing(unittest.TestCase):
    def test_extract_image_models_from_quota_and_catalog(self):
        spec = importlib.util.spec_from_file_location(
            "list_ag", Path(__file__).resolve().parent.parent / "tools" / "list_ag_models.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        quota = {"buckets": [{"modelId": "gemini-3-flash"}, {"modelId": "gemini-nano-banana-3"},
                             {"modelId": "gemini-3.1-flash-image"}]}
        self.assertEqual(mod.extract_image_models(quota), ["gemini-nano-banana-3", "gemini-3.1-flash-image"])
        catalog = {"models": {"gemini-3-pro-image": {}, "gemini-2.5-flash": {}, "imagen-4.0": {}}}
        self.assertEqual(mod.extract_image_models(catalog), ["gemini-3-pro-image", "imagen-4.0"])

    def test_ag_fallback_model_on_error_and_quota(self):
        import io as _io
        import unittest.mock as mock
        from PIL import Image as _Image
        buf = _io.BytesIO(); _Image.new("RGB", (8, 8)).save(buf, "PNG")
        png = buf.getvalue()
        seen = []

        def fake_ag(cfg, prompt, ref):
            seen.append(cfg.ag_image_model)
            if cfg.ag_image_model == "gemini-nano-banana-3":
                raise RuntimeError("404 model not found")
            return png

        cfg = factory.Config(ag_image_model="gemini-nano-banana-3",
                             ag_image_fallback_model="gemini-3.1-flash-image")
        with mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                mock.patch.object(factory, "_sleep", lambda s: None):
            self.assertEqual(factory._ag_image_chain(cfg, "p", None), png)
        self.assertEqual(seen, ["gemini-nano-banana-3", "gemini-3.1-flash-image"])
        seen.clear()

        # Quota is per-model (429 "on this model"): fallback rescues a long-window exhausted primary.
        def fake_quota_primary(cfg, prompt, ref):
            seen.append(cfg.ag_image_model)
            if cfg.ag_image_model == "gemini-nano-banana-3":
                raise RuntimeError("429 RESOURCE_EXHAUSTED exhausted your capacity on this model. "
                                   "Your quota will reset after 1h13m32s.")
            return png

        with mock.patch.object(factory, "_ag_image", side_effect=fake_quota_primary), \
                mock.patch.object(factory, "_sleep", lambda s: None):
            self.assertEqual(factory._ag_image_chain(cfg, "p", None), png)
        self.assertEqual(seen, ["gemini-nano-banana-3", "gemini-3.1-flash-image"])
        seen.clear()

        def fake_quota_both(cfg, prompt, ref):
            seen.append(cfg.ag_image_model)
            raise RuntimeError("quota exhausted your capacity reset after 42m35s")

        with mock.patch.object(factory, "_ag_image", side_effect=fake_quota_both), \
                mock.patch.object(factory, "_sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                factory._ag_image_chain(cfg, "p", None)
        self.assertEqual(seen, ["gemini-nano-banana-3"] * 3 + ["gemini-3.1-flash-image"] * 3)

    def test_ag_chain_tries_every_image_model_in_order(self):
        import io as _io
        import unittest.mock as mock
        from PIL import Image as _Image
        buf = _io.BytesIO(); _Image.new("RGB", (8, 8)).save(buf, "PNG")
        png = buf.getvalue()
        seen = []

        def fake_ag(cfg, prompt, ref):
            seen.append(cfg.ag_image_model)
            if cfg.ag_image_model != "gemini-3-pro-image":
                raise RuntimeError("429 exhausted your capacity on this model; reset after 2h")
            return png

        cfg = factory.Config(ag_image_model="gemini-nano-banana-3",
                             ag_image_models=("gemini-nano-banana-3", "gemini-3.1-flash-image",
                                              "gemini-3-pro-image"))
        with mock.patch.object(factory, "_ag_image", side_effect=fake_ag), \
                mock.patch.object(factory, "_sleep", lambda s: None):
            self.assertEqual(factory._ag_image_chain(cfg, "p", None), png)
        self.assertEqual(seen, ["gemini-nano-banana-3", "gemini-3.1-flash-image", "gemini-3-pro-image"])


if __name__ == "__main__":
    unittest.main()
