"""New per-shot layout and sfx fields (the accent field is deprecated): schema, parsing and
defaults.

Layout and sfx are what the manga-panels renderer consumes. They must be optional everywhere:
an old state.json (a Shot dict without the keys, or with a pre-rebuild layout name) still loads,
and a detailed-prompt block that omits the lines still parses with defaults. The plan LLM is told
to write them, but it is never trusted to. ACCENT_PALETTE/next_accent were deleted in the STYLE.md
rebuild — the one video accent is fixed by the renderer — so the accent helpers are not tested
here any more.
"""

import unittest

from scenes import (
    LAYOUTS, Shot, default_layout, parse_detailed_response,
)


class TestLayoutHelpers(unittest.TestCase):
    def test_layouts_tuple_lists_every_layout(self):
        self.assertEqual(LAYOUTS, ("intro_montage", "title_hero_split", "pip_inset",
                                   "sequential_triptych", "asymmetric_split",
                                   "speedline_eye_strip", "impact_beam_cut", "silent_beat",
                                   "book_spread_finale", "panel"))

    def test_default_layout_maps_role(self):
        self.assertEqual(default_layout("establish_context"), "title_hero_split")
        self.assertEqual(default_layout("emotional_beat"), "silent_beat")
        self.assertEqual(default_layout("deliver_payload"), "impact_beam_cut")
        self.assertEqual(default_layout("resolution"), "book_spread_finale")
        self.assertEqual(default_layout("call_to_action"), "book_spread_finale")
        self.assertEqual(default_layout("introduce_subject"), "pip_inset")
        self.assertEqual(default_layout("build_tension"), "asymmetric_split")
        self.assertEqual(default_layout("evidence"), "sequential_triptych")
        self.assertEqual(default_layout(""), "panel")


class TestShotFields(unittest.TestCase):
    def test_defaults(self):
        shot = Shot(narration="x.", shot_size="medium", place="a street", action="she waits",
                    story_object="no object", narrative_role="build_tension")
        self.assertEqual(shot.layout, "panel")
        self.assertEqual(shot.sfx_text, "")
        self.assertEqual(shot.accent_color, "")

    def test_round_trip_with_new_fields(self):
        shot = Shot(narration="x.", shot_size="medium", place="a street", action="she waits",
                    story_object="no object", narrative_role="build_tension",
                    layout="asymmetric_split", sfx_text="ドンッ", accent_color="#E0405A")
        restored = Shot.from_dict(shot.as_dict())
        self.assertEqual(restored.layout, "asymmetric_split")
        self.assertEqual(restored.sfx_text, "ドンッ")
        self.assertEqual(restored.accent_color, "#E0405A")

    def test_from_dict_tolerates_missing_new_keys(self):
        d = {"narration": "x.", "shot_size": "medium", "place": "a street",
             "action": "she waits", "story_object": "no object",
             "narrative_role": "build_tension"}
        shot = Shot.from_dict(d)
        self.assertEqual(shot.layout, "panel")
        self.assertEqual(shot.sfx_text, "")
        self.assertEqual(shot.accent_color, "")


BLOCK = """Short 1: 2 shots, 2 images.
Title: The Lantern She Left Burning
Hook: "She sold her memories to buy one more winter for her sister."

Shot 1:
- Duration: 4.0
- Shot type: medium
- Character on screen: yes
- Camera movement: slow push-in
- Place: a flooded brick alley
- Story object: paper lantern
- Narrative role: build_tension
- Visual description: rain and neon reflections
- Action: she runs through the water
- Narration: "She sold her memories to buy one more winter for her sister, and the price is already due."
- Audio notes: "rain, low strings"
- Transition: cut
- Layout: split_slant
- SFX text: ドンッ
- Accent color: #E0405A
- Image prompt ref: 1

Shot 2:
- Duration: 4.0
- Shot type: wide
- Character on screen: no
- Camera movement: static
- Place: the rooftop garden
- Story object: no object
- Narrative role: resolution
- Visual description: hundreds of lanterns rise
- Action: lanterns rise into the mist
- Narration: "The lanterns rise together, and she lets go."
- Audio notes: "wind"
- Transition: dissolve
- Image prompt ref: 2
"""


class TestParseDetailedLayout(unittest.TestCase):
    def test_reads_layout_sfx_accent_lines(self):
        shots, _ = parse_detailed_response(BLOCK)
        self.assertEqual(len(shots), 2)
        self.assertEqual(shots[0].layout, "asymmetric_split")
        self.assertEqual(shots[0].sfx_text, "ドンッ")
        # The "- Accent color:" line is parse-and-ignore since the rebuild (one video
        # accent is fixed by the renderer), so a written value never lands on the shot.
        self.assertEqual(shots[0].accent_color, "")

    def test_block_without_lines_gets_defaults(self):
        shots, _ = parse_detailed_response(BLOCK)
        self.assertEqual(shots[1].layout, "book_spread_finale")  # resolution -> book_spread_finale
        self.assertEqual(shots[1].sfx_text, "")
        self.assertEqual(shots[1].accent_color, "")

    def test_invalid_layout_falls_back_to_role_default(self):
        text = BLOCK.replace("- Layout: split_slant", "- Layout: diagonal_wipe")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].layout, "asymmetric_split")  # build_tension -> asymmetric_split

    def test_invalid_accent_color_dropped(self):
        # The parser ignores the accent line entirely now, so any value (valid or not)
        # leaves accent_color at its "" default.
        text = BLOCK.replace("- Accent color: #E0405A", "- Accent color: red")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].accent_color, "")

    def test_layout_label_with_space_before_colon(self):
        text = BLOCK.replace("- Layout: split_slant", "- Layout : sequential_triptych")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].layout, "sequential_triptych")

    def test_sfx_none_sentinel_normalizes_to_empty(self):
        text = BLOCK.replace("- SFX text: ドンッ", "- SFX text: none")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].sfx_text, "")


class TestPromptContract(unittest.TestCase):
    def test_detailed_prompt_mentions_new_lines(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        self.assertIn("- Layout:", PLAN_SYSTEM_PROMPT_DETAILED)
        self.assertIn("- SFX text:", PLAN_SYSTEM_PROMPT_DETAILED)
        # The "- Accent color:" field was removed in the STYLE.md rebuild: one video
        # accent is fixed by the renderer, never a per-shot planner field.
        self.assertNotIn("- Accent color:", PLAN_SYSTEM_PROMPT_DETAILED)

    def test_detailed_prompt_carries_retention_rules(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        self.assertIn("2.5", PLAN_SYSTEM_PROMPT_DETAILED)   # in-medias-res hook window
        self.assertIn("8-10", PLAN_SYSTEM_PROMPT_DETAILED)  # escalating tension cadence
        # The rebuild replaced "the final 3 shots pay the hook off" with a plain never-
        # repeat-the-opener rule on the closing beat (the phrase wraps onto the next line
        # in the prompt source, so pin the words each side of the wrap).
        self.assertIn("never repeat the opening\n  line in the outro", PLAN_SYSTEM_PROMPT_DETAILED)

    def test_shot_fields_cover_new_lines(self):
        from scenes import _SHOT_FIELDS
        names = {name for name, _ in _SHOT_FIELDS}
        self.assertIn("Layout", names)
        self.assertIn("SFX text", names)
        self.assertNotIn("Accent color", names)

    def test_prompt_states_the_four_part_arc(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        low = PLAN_SYSTEM_PROMPT_DETAILED.lower()
        for phrase in ("hook", "clue", "reveal", "twist"):
            self.assertIn(phrase, low)
        self.assertIn("POV:", PLAN_SYSTEM_PROMPT_DETAILED)

    def test_prompt_forbids_colour_in_image_prompts(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        low = PLAN_SYSTEM_PROMPT_DETAILED.lower()
        self.assertIn("no colour", low)
        self.assertIn("black ink", low)


if __name__ == "__main__":
    unittest.main()
