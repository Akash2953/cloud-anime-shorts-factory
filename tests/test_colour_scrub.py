"""Colour words must never reach an image model.

The artwork is pure black ink on cream paper; the one accent colour is a renderer-side UI
overlay. Every prompt that leaves this pipeline goes through this module first.
"""

import unittest

from colour_scrub import find_colour_terms, is_clean, strip_colour_clauses


class TestFindColourTerms(unittest.TestCase):
    def test_finds_a_colour_word_and_ignores_the_paper_hex(self):
        self.assertIn("red", find_colour_terms("a red trench coat"))
        self.assertIn("blue", find_colour_terms("cold blue night light"))
        self.assertEqual(find_colour_terms("warm cream paper #F4F0E6"), [])

    def test_every_banned_term_the_spec_names_is_found(self):
        for phrase in ("red", "blue", "azure", "crimson", "scarlet", "golden", "yellow",
                       "green", "purple", "pink", "orange", "violet", "cyan", "magenta",
                       "brown", "#FF0000", "spot-colour", "spot-color", "night light",
                       "cold blue", "warm amber"):
            self.assertTrue(find_colour_terms(f"a scene with {phrase} in it"), phrase)

    def test_a_colour_word_inside_a_word_is_not_a_colour_word(self):
        self.assertEqual(find_colour_terms("the reading room is empty"), [])
        self.assertEqual(find_colour_terms("a predetermined outcome"), [])

    def test_grey_is_allowed_only_in_the_wash_phrases(self):
        self.assertEqual(find_colour_terms("flat light-grey wash"), [])
        self.assertEqual(find_colour_terms("a flat light grey area"), [])
        self.assertIn("grey", find_colour_terms("a grey coat"))

    def test_terms_come_back_once_in_first_seen_order(self):
        self.assertEqual(find_colour_terms("red and blue and red"),
                         ["red", "blue"])


class TestStripColourClauses(unittest.TestCase):
    def test_removes_only_the_colour_clause(self):
        text = ("stands in a dark hallway, cold blue night light cutting across, "
                "his hand grips the railing tightly")
        out = strip_colour_clauses(text)
        self.assertNotIn("cold blue", out.lower())
        self.assertIn("grips the railing", out)
        self.assertIn("stands in a dark hallway", out)

    def test_never_empties_a_prompt(self):
        self.assertNotEqual(strip_colour_clauses("red").strip(), "")

    def test_leaves_a_clean_prompt_untouched(self):
        text = "black ink on warm cream paper, flat light-grey washes"
        self.assertEqual(strip_colour_clauses(text), text)


class TestIsClean(unittest.TestCase):
    def test_true_for_a_black_and_white_prompt(self):
        self.assertTrue(is_clean("black ink on warm cream paper, flat light-grey washes"))

    def test_false_for_a_prompt_with_a_colour(self):
        self.assertFalse(is_clean("a red coat"))


if __name__ == "__main__":
    unittest.main()
