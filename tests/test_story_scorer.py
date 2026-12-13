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


if __name__ == "__main__":
    unittest.main()
