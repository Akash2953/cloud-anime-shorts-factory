"""story_scorer + planner wiring tests. Run from repo root: python -m pytest tests/ -q"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import factory
from story_scorer import format_scorecard, score_plan, score_script

# The old uniform-AI-prose style: long even sentences, greeting preamble, clichés, POV drift.
WEAK_TITLE = "The Glass Ledger"
WEAK_BEATS = [
    "Today, in this video, we will explore the impossible truth about the mysterious ledger that nobody could ever explain to anyone at all.",
    "She walked slowly into the dark room and felt a presence watching her from somewhere that she could not quite identify at the time.",
    "The impossible truth was something moving behind the glass while she stood completely still and held her breath in the silence.",
    "He told her that a presence was there and that unspeakable things happened whenever the ledger opened itself during the night hours.",
    "Something moving slowly across the glass made her understand the impossible truth that she had been avoiding for all of these years.",
    "She whispered that the presence knew her name and that something moving in the dark was coming closer with every single second now.",
    "In a world of shadows and secrets the unspeakable truth about the ledger finally revealed itself to her in the most terrifying way.",
    "And so she learned the impossible truth that a presence had been waiting behind the glass for her the entire time she was reading.",
]

STRONG_TITLE = "The Voice She Sold"
STRONG_BEATS = [
    "Mina sold her voice for 12 letters.",
    "At 3am the brass box on Harrow Lane clicked shut by itself.",
    "It held 12 only.",
    "Every letter bore her name in dark blue ink that morning before sunrise.",
    "None at all.",
    "Tomorrow she woke with no voice left at all that cold morning.",
    "She couldn't speak.",
    "Mina knocked 9 times on Harrow Lane's heavy brass door.",
    "The 9th knock opened it.",
    "Inside, 12 letters waited beside a knotted red ribbon.",
    "She burned the ribbon, kept the letters, and couldn't speak her name.",
    "Now Mina writes, and her voice lives in every letter she saved.",
]


def _plan(title, beats):
    return factory.Plan(title, "a girl in a red coat",
                        [factory.Shot(b, f"scene {i}", False) for i, b in enumerate(beats)])


class TestFixtures(unittest.TestCase):
    def test_glass_ledger_style_scores_weak(self):
        r = score_plan(WEAK_TITLE, WEAK_BEATS)
        self.assertLess(r["overall"], 45, format_scorecard(r, WEAK_BEATS))
        self.assertEqual(r["verdict"], "WEAK")

    def test_tight_bursty_fixture_scores_strong(self):
        r = score_plan(STRONG_TITLE, STRONG_BEATS)
        self.assertGreaterEqual(r["overall"], 75, format_scorecard(r, STRONG_BEATS))
        self.assertEqual(r["verdict"], "STRONG")

    def test_result_shape_and_weakest_link_math(self):
        r = score_plan(STRONG_TITLE, STRONG_BEATS)
        self.assertEqual(set(r["dimensions"]), {"HOOK", "PACING", "BURSTINESS", "SPECIFICITY", "PACKAGING"})
        for d in r["dimensions"].values():
            self.assertTrue(0 <= d["score"] <= 100 and d["detail"] and d["fix_hint"])
        scores = [d["score"] for d in r["dimensions"].values()]
        self.assertAlmostEqual(r["overall"], round(0.6 * sum(scores) / 5 + 0.4 * min(scores), 1))
        self.assertEqual(r["weakest"], min(r["dimensions"], key=lambda k: r["dimensions"][k]["score"]))

    def test_deterministic(self):
        self.assertEqual(score_plan(STRONG_TITLE, STRONG_BEATS), score_plan(STRONG_TITLE, STRONG_BEATS))

    def test_score_script_accepts_plan_object(self):
        r = score_script(_plan(STRONG_TITLE, STRONG_BEATS))
        self.assertEqual(r["verdict"], "STRONG")


class TestPlannerWiring(unittest.TestCase):
    def test_best_of_n_picks_highest_scoring(self):
        plans = iter([_plan(WEAK_TITLE, WEAK_BEATS), _plan(STRONG_TITLE, STRONG_BEATS)])
        cfg = factory.Config(plan_candidates=2)
        plan, score = factory.improve_plan(cfg, gen_fn=lambda prompt, temp: next(plans))
        self.assertEqual(plan.title, STRONG_TITLE)
        self.assertGreaterEqual(score["overall"], 75)

    def test_repair_prompt_carries_weakest_detail_and_fix(self):
        seen = []
        def gen(prompt, temp):
            seen.append(prompt)
            return _plan(WEAK_TITLE, WEAK_BEATS) if len(seen) == 1 else _plan(STRONG_TITLE, STRONG_BEATS)
        cfg = factory.Config(plan_candidates=1)
        plan, _ = factory.improve_plan(cfg, gen_fn=gen)
        self.assertEqual(plan.title, STRONG_TITLE)
        repair = seen[1]
        self.assertIn("WEAKEST:", repair)
        self.assertTrue(any(name in repair for name in ("HOOK", "PACING", "BURSTINESS", "SPECIFICITY", "PACKAGING")))

    def test_hard_gate_blocks_weak_before_generation(self):
        weak = _plan(WEAK_TITLE, WEAK_BEATS)
        with self.assertRaises(RuntimeError) as ctx:
            factory.enforce_gate(weak, score_script(weak))
        self.assertIn("gate failed", str(ctx.exception))
        self.assertIn("STORY SCORE", str(ctx.exception))

    def test_strong_passes_gate(self):
        strong = _plan(STRONG_TITLE, STRONG_BEATS)
        factory.enforce_gate(strong, score_script(strong))  # no raise




class TestAuditUpgrades(unittest.TestCase):
    def test_clean_text_catches_dangling_truncation_and_bad_punct(self):
        from story_scorer import clean_text_issues
        bad_beats = [
            "During the Shinjuku Showdown, the heavy stone wheel turned once for every.",
            "It only needed to take a hit once to find the absolute.",
            "It remembered  .",
        ]
        import story_scorer
        issues = story_scorer.clean_text_issues("Why Did Mahoraga's Wheel Keep Turning?", bad_beats)
        self.assertGreaterEqual(len(issues), 3, issues)

    def test_improve_plan_never_chops_13_word_beat_or_pads_spaces(self):
        beats = [
            "You read Mahoraga's wheel backwards during Shinjuku.",
            "Every time Gojo landed a hit, the eight-handled dharma wheel clicked forward once.",
            "It was running a live countdown.",
            "Did Gege plan Mahoraga's wheel from Chapter 1, or is this a reach?",
        ]
        p = _plan("Why Did Mahoraga's Wheel Keep Turning?", beats)
        cfg = factory.Config(plan_candidates=1)
        out_plan, _ = factory.improve_plan(cfg, gen_fn=lambda prompt, temp: p)
        self.assertEqual(out_plan.shots[1].narration, beats[1])
        self.assertNotIn(" .", out_plan.shots[2].narration)

    def test_render_from_plan_offline_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plan = _plan(STRONG_TITLE, STRONG_BEATS[:4])
            plan_path = factory.save_plan(plan, tmp / "plan.json")
            out_mp4 = tmp / "offline.mp4"
            factory.render_from_plan(
                plan_path,
                frames_dir=tmp / "frames",
                out=out_mp4,
                tts_backend="synthetic",
                size=(270, 480),
                fps=8,
                foley=True,
            )
            self.assertTrue(out_mp4.exists() and out_mp4.stat().st_size > 1000)

    def test_voice_and_pronunciation_upgrades(self):
        import factory
        plan = factory.Plan("Why Did Gojo Let The Prison Realm Close?", "Gojo", "Mystery", [], protagonist_gender="male")
        self.assertEqual(factory.voice_for_plan(plan, factory.Config()), "am_michael")
        self.assertEqual(factory._edge_voice("am_michael"), "en-US-AndrewNeural")
        self.assertIn("Shee-boo-yah", factory._phonetic("Shibuya"))
        self.assertIn("Geh-geh", factory._phonetic("Gege"))

    def test_evidence_lock_capped_and_template_opener_flagged(self):
        import factory
        import story_scorer
        issues = story_scorer.clean_text_issues(
            "Why Did Gojo Let The Prison Realm Close?",
            ["You missed why Gojo didn't stop the Prison Realm in Shibuya.",
             "Seeing Geto's face triggered three years of memories in an instant.",
             "You missed why Gojo didn't stop it."],
        )
        self.assertTrue(any("You missed why" in x for x in issues))
        self.assertTrue(any("redundant copy" in x for x in issues))
        vs = {"anime_title": "JJK", "character_name": "Gojo", "character_visual_spec": "white hair",
              "evidence_visual_spec": "fleshy stone cube with one eye per face"}
        p_locked = factory._safe_panel_prompt("cube opening", hero=False, visual_subject=vs, use_evidence_lock=True)
        p_free = factory._safe_panel_prompt("subway platform shattering", hero=False, visual_subject=vs, use_evidence_lock=False)
        self.assertIn("fleshy stone cube", p_locked)
        self.assertNotIn("fleshy stone cube", p_free)


class TestOfflinePlanInputs(unittest.TestCase):
    def test_load_plan_rejects_malformed_and_unsupported_plans(self):
        import json
        import tempfile

        valid_shots = [{"narration": f"Beat {i} ends."} for i in range(3)]
        cases = [
            [],
            {"title": " ", "shots": valid_shots},
            {"title": "Valid", "shots": [None, *valid_shots]},
            {"title": "Valid", "shots": valid_shots * 7},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad-plan.json"
            for data in cases:
                with self.subTest(data=data):
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        factory.load_plan(path)

    def test_missing_voice_wav_fails_instead_of_falling_back(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plan_path = factory.save_plan(_plan(STRONG_TITLE, STRONG_BEATS[:4]), tmp / "plan.json")
            with mock.patch.object(factory, "_procedural_fallback_frames", return_value=[tmp / "frame.png"] * 4), \
                    mock.patch.object(factory, "build_mix", return_value=(factory.np.zeros(1), [1.0] * 4)), \
                    mock.patch.object(factory, "render_video"):
                with self.assertRaises(FileNotFoundError):
                    factory.render_from_plan(
                        plan_path,
                        frames_dir=tmp / "frames",
                        voice_wav=tmp / "missing.wav",
                        tts_backend="synthetic",
                    )

    def test_render_from_plan_preserves_voice_override(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plan_path = factory.save_plan(_plan(STRONG_TITLE, STRONG_BEATS[:4]), tmp / "plan.json")
            selected_voices = []

            def fake_narrate(beats, voice, pronunciation_map):
                selected_voices.append(voice)
                return []

            with mock.patch.object(factory, "_procedural_fallback_frames", return_value=[tmp / "frame.png"] * 4), \
                    mock.patch.object(factory, "load_config", return_value=factory.Config()), \
                    mock.patch.object(factory, "voice_for_plan", return_value="default-voice"), \
                    mock.patch.object(factory, "narrate", side_effect=fake_narrate), \
                    mock.patch.object(factory, "build_mix", return_value=(factory.np.zeros(1), [1.0] * 4)), \
                    mock.patch.object(factory, "render_video"):
                factory.render_from_plan(
                    plan_path,
                    frames_dir=tmp / "frames",
                    tts_backend="edge",
                    voice="chosen-voice",
                )
            self.assertEqual(selected_voices, ["chosen-voice"])

    def test_cli_forwards_voice_override(self):
        import runpy
        import sys
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(factory, "render_from_plan") as render, \
                    mock.patch.object(sys, "argv", ["main.py", "--from-plan", f"{d}/plan.json", "--voice", "chosen-voice"]):
                runpy.run_path(str(Path(__file__).resolve().parent.parent / "main.py"), run_name="__main__")
            self.assertEqual(render.call_args.kwargs["voice"], "chosen-voice")


if __name__ == "__main__":
    unittest.main()
