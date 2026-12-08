"""New per-shot layout, sfx and accent fields: schema, parsing, defaults and round-trip.

These three fields are what the manga-panels renderer (later task) consumes. They must be
optional everywhere: an old state.json (a Shot dict without the keys) still loads, and a
detailed-prompt block that omits the lines still parses with defaults. The plan LLM is told to
write them, but it is never trusted to.
"""

import unittest

from scenes import (
    LAYOUTS, Shot, default_layout, next_accent, parse_detailed_response,
)


class TestLayoutHelpers(unittest.TestCase):
    def test_layouts_tuple_lists_every_layout(self):
        self.assertEqual(LAYOUTS, ("cold_open", "split_slant", "triptych", "eye_insert",
                                   "quiet_ma", "climax_burst", "finale", "panel"))

    def test_default_layout_maps_role(self):
        self.assertEqual(default_layout("establish_context"), "cold_open")
        self.assertEqual(default_layout("emotional_beat"), "quiet_ma")
        self.assertEqual(default_layout("deliver_payload"), "climax_burst")
        self.assertEqual(default_layout("resolution"), "finale")
        self.assertEqual(default_layout("call_to_action"), "finale")
        self.assertEqual(default_layout("introduce_subject"), "panel")
        self.assertEqual(default_layout("build_tension"), "panel")
        self.assertEqual(default_layout("evidence"), "panel")
        self.assertEqual(default_layout(""), "panel")

    def test_next_accent_is_deterministic_and_hex(self):
        first = next_accent("arc-42")
        self.assertEqual(next_accent("arc-42"), first)
        self.assertNotEqual(next_accent("arc-43"), first)
        import re
        self.assertRegex(first, r"^#[0-9A-Fa-f]{6}$")

    def test_next_accent_picks_from_palette(self):
        from scenes import ACCENT_PALETTE
        for seed in ("a", "b", "arc-1", "arc-2", "x", "y", "z", "0", "1", "2", "3", "4"):
            self.assertIn(next_accent(seed), ACCENT_PALETTE)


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
                    layout="split_slant", sfx_text="ドンッ", accent_color="#E0405A")
        restored = Shot.from_dict(shot.as_dict())
        self.assertEqual(restored.layout, "split_slant")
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
        self.assertEqual(shots[0].layout, "split_slant")
        self.assertEqual(shots[0].sfx_text, "ドンッ")
        self.assertEqual(shots[0].accent_color, "#E0405A")

    def test_block_without_lines_gets_defaults(self):
        shots, _ = parse_detailed_response(BLOCK)
        self.assertEqual(shots[1].layout, "finale")  # resolution -> finale
        self.assertEqual(shots[1].sfx_text, "")
        self.assertEqual(shots[1].accent_color, "")

    def test_invalid_layout_falls_back_to_role_default(self):
        text = BLOCK.replace("- Layout: split_slant", "- Layout: diagonal_wipe")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].layout, "panel")  # build_tension -> panel

    def test_invalid_accent_color_dropped(self):
        text = BLOCK.replace("- Accent color: #E0405A", "- Accent color: red")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].accent_color, "")

    def test_layout_label_with_space_before_colon(self):
        text = BLOCK.replace("- Layout: split_slant", "- Layout : triptych")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].layout, "triptych")

    def test_sfx_none_sentinel_normalizes_to_empty(self):
        text = BLOCK.replace("- SFX text: ドンッ", "- SFX text: none")
        shots, _ = parse_detailed_response(text)
        self.assertEqual(shots[0].sfx_text, "")


class TestPromptContract(unittest.TestCase):
    def test_detailed_prompt_mentions_new_lines(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        self.assertIn("- Layout:", PLAN_SYSTEM_PROMPT_DETAILED)
        self.assertIn("- SFX text:", PLAN_SYSTEM_PROMPT_DETAILED)
        self.assertIn("- Accent color:", PLAN_SYSTEM_PROMPT_DETAILED)

    def test_detailed_prompt_carries_retention_rules(self):
        from scenes import PLAN_SYSTEM_PROMPT_DETAILED
        self.assertIn("2.5", PLAN_SYSTEM_PROMPT_DETAILED)   # in-medias-res hook window
        self.assertIn("8-10", PLAN_SYSTEM_PROMPT_DETAILED)  # escalating tension cadence
        self.assertIn("final 3", PLAN_SYSTEM_PROMPT_DETAILED)  # payoff window

    def test_shot_fields_cover_new_lines(self):
        from scenes import _SHOT_FIELDS
        names = {name for name, _ in _SHOT_FIELDS}
        self.assertIn("Layout", names)
        self.assertIn("SFX text", names)
        self.assertIn("Accent color", names)


if __name__ == "__main__":
    unittest.main()
