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
        self.assertIn("mobile", d)
        self.assertIn("vague", d)
        self.assertLess(messy["dimensions"]["PACKAGING"]["score"], clean["dimensions"]["PACKAGING"]["score"])


class TestSeoUploadText(unittest.TestCase):
    def test_snippet_first_description_and_disambiguation_tags(self):
        plan = factory.Plan("Mahito Was NEVER Healing Souls", "patchwork sorcerer",
                            [factory.Shot("Never believe Mahito healed Mechamaru in Chapter 79.", "hand", True),
                             factory.Shot("Kokichi Muta made a Binding Vow in Shibuya's underground.", "seal", False)],
                            visual_subject={"anime_title": "Jujutsu Kaisen", "character_name": "Mahito",
                                            "character_visual_spec": "patchwork face scars"})
        desc, tags = factory.build_upload_text(plan)
        lines = desc.splitlines()
        self.assertEqual(lines[0], "Never believe Mahito healed Mechamaru in Chapter 79.")
        self.assertIn("Binding Vow", lines[1])  # evidence beat is the snippet's second line
        self.assertLessEqual(len(tags), 15)
        self.assertEqual(len(tags), len({t.lower() for t in tags}))
        self.assertIn("Jujutsu Kaisen", tags)
        self.assertIn("shorts", tags)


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


if __name__ == "__main__":
    unittest.main()
