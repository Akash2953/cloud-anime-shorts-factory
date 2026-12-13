# Cinematic Story Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the daily short into a coherent 9–10 beat vertical manga story (~45–55 s) with a locked POV, pure B&W ink artwork, no blank climax pages, and no cloned panels — and prove it by printing the approved script before any image is generated.

**Architecture:** Approach A — tighten the existing planner and enforce the rules in `_plan_gaps` (the existing repair loop). A shared colour-scrub module backs both the validator and the deterministic `anchor_prompt` strip. The orchestrator stops truncating panels and instead collapses multi-panel beats by narrative priority; a hard pre-render gate refuses to render anything that is not a real, distinct image. Frames live in per-run directories with a manifest. `--plan-only` exports `build/pending_plan.json`; `--from-plan` renders exactly that approved plan.

**Tech Stack:** Python 3.11, pytest/unittest, Pillow, NumPy, FFmpeg, dataclasses.

**Spec:** `docs/superpowers/specs/2026-12-11-cinematic-story-pipeline-design.md`

## Global Constraints

- Artwork is pure black ink on warm cream paper (#F4F0E6) with flat light-grey washes. No colour words in any image prompt.
- The spot accent colour stays UI/FX-only (header bar, narration drop-shadow, Katakana SFX, speaker pills, end-card bar, particles).
- 9–10 beats, ~45–55 s, one complete sentence per beat, spoken at 1.0x, `BEAT_GAP = 0.30`, ambient bed at -26 dB.
- Every rendered panel has its own valid image; a missing one aborts the run instead of drawing a blank page.
- If any plan gap survives the repair rounds, the run aborts (no render).
- `state.json` is never written by `--plan-only`.

## Review Focus

1. **POV false positives** — a first-person line that mentions another character ("my mother called him") must not be flagged as a POV switch.
2. **Colour strip keeps the subject** — stripping "in cold blue light" must not remove "grips the railing".
3. **Climax survives collapse** — `deliver_payload` / `resolution` / `call_to_action` beats are never collapsed to single-panel when the panel budget is tight.
4. **Blank frame refused** — a solid-cream PNG (luma stddev below the floor) fails the gate and aborts; it never renders as a blank page.
5. **Approved plan is honoured** — `--from-plan build/pending_plan.json` renders those exact lines and prompts; `--plan-only` leaves `state.json` byte-identical.

---

### Task 1: Colour vocabulary module

**Files:**
- Create: `colour_scrub.py`
- Test: `tests/test_colour_scrub.py`

**Interfaces:**
- Produces: `BANNED_COLOUR_TERMS: tuple[str, ...]`, `find_colour_terms(text: str) -> list[str]`, `strip_colour_clauses(text: str) -> str`, `is_clean(text: str) -> bool`.
- `find_colour_terms` is case-insensitive, word-boundary, and returns each offending term once, in first-seen order.
- Allowed: the phrases `flat light-grey`, `flat light grey`, `light-grey wash`, `light grey wash`, and the hex `#F4F0E6` (paper). Everything else colour-bearing is banned.
- `strip_colour_clauses` removes the minimal comma/semicolon-delimited clause that contains a banned term, leaves the rest of the sentence intact, and never empties the text.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_colour_scrub.py
from colour_scrub import find_colour_terms, is_clean, strip_colour_clauses


def test_finds_a_colour_word_and_ignores_the_paper_hex():
    assert "red" in find_colour_terms("a red trench coat")
    assert "blue" in find_colour_terms("cold blue night light")
    assert find_colour_terms("warm cream paper #F4F0E6") == []


def test_all_the_banned_terms_the_spec_names_are_found():
    for phrase in ("red", "blue", "azure", "crimson", "scarlet", "golden", "yellow",
                   "green", "purple", "pink", "orange", "violet", "cyan", "magenta",
                   "brown", "#FF0000", "spot-colour", "spot-color", "night light",
                   "cold blue", "warm amber"):
        assert find_colour_terms(f"a scene with {phrase} in it"), phrase


def test_grey_is_allowed_only_in_the_wash_phrases():
    assert find_colour_terms("flat light-grey wash") == []
    assert "grey" in find_colour_terms("a grey coat")


def test_strip_removes_only_the_colour_clause():
    text = ("stands in a dark hallway, cold blue night light cutting across, "
            "his hand grips the railing tightly")
    out = strip_colour_clauses(text)
    assert "cold blue" not in out.lower()
    assert "grips the railing" in out
    assert "stands in a dark hallway" in out


def test_strip_never_empties_a_prompt():
    assert strip_colour_clauses("red").strip() != ""


def test_is_clean_is_true_for_a_black_and_white_prompt():
    assert is_clean("black ink on warm cream paper, flat light-grey washes")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_colour_scrub.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'colour_scrub'`

- [ ] **Step 3: Implement `colour_scrub.py`**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_colour_scrub.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add colour_scrub.py tests/test_colour_scrub.py
git commit -m "feat(colour): add shared colour-term scrub module"
```

---

### Task 2: Pure B&W style suffix, STYLE.md, and the character sheet

**Files:**
- Modify: `scenes.py:126-136` (`STYLE`), `scenes.py:219-236` (`_CHARACTER_POOL`), `scenes.py:250-262` (`character_sheet`), `scenes.py:153-193` (`GENRES` look strings)
- Modify: `STYLE.md:111,120,122`
- Test: `tests/test_style_rebuild.py`, `tests/test_manga_five_bugs.py`

**Interfaces:**
- `STYLE` keeps its name and position (first sentence unchanged, so `anchor_prompt`'s idempotence check on `STYLE[:40]` still works).
- `character_sheet(signature, genre_name)` returns a sheet with no colour word in it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_style_rebuild.py (new class)
class TestPureBlackAndWhite:
    def test_style_suffix_states_no_colour_and_renderer_only_accent(self):
        from scenes import STYLE
        low = STYLE.lower()
        self.assertNotIn("spot-colour", low)
        self.assertNotIn("spot-color", low)
        self.assertNotIn("pure red", low)
        self.assertIn("no colour", low)
        self.assertIn("renderer", low)

    def test_the_character_sheet_carries_no_colour_word(self):
        from scenes import character_sheet, make_character
        for seed in ("arc-1", "arc-2", "2026-12-11"):
            sheet = character_sheet(make_character(seed), "").lower()
            for word in ("red", "blue", "grey", "green", "pink", "purple", "brown",
                         "navy", "crimson"):
                self.assertNotIn(word, sheet, (seed, word))

    def test_no_genre_look_names_a_colour(self):
        from scenes import GENRES
        from colour_scrub import find_colour_terms
        for g in GENRES:
            self.assertEqual(find_colour_terms(g.look), [], (g.name, g.look))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_style_rebuild.py::TestPureBlackAndWhite -v`
Expected: FAIL (STYLE still names the spot-colour prop; the pool still has "a red trench coat")

- [ ] **Step 3: Implement**

- Replace the `STYLE` colour clause with: "No colour whatsoever in the artwork: pure black ink, warm cream paper and flat light-grey washes only. The video's spot accent colour is applied by the renderer as UI and lettering overlays only; it never appears in the artwork."
- Replace the colour words in `_CHARACTER_POOL` with ink-neutral ones ("a charcoal trench coat", "with a pale scarf", "a slate hooded poncho", "a school blazer" stays, "a green hooded jacket" -> "an olive hooded jacket" is still a colour word -> use "a canvas hooded jacket", "a grey hooded poncho" -> "a wool hooded poncho").
- Give `character_sheet` a final scrub: run its own output through `colour_scrub.strip_colour_clauses` so a signature stored in `state.json` (which may still say "red scarf") cannot leak a colour into any prompt.
- Rewrite the twelve `GENRES[..].look` strings without colour words ("cold blue night" -> "cold night light"; "saturated primaries" -> "hard contrast"; "candy palette" -> "soft bloom"; "rich reds and browns" -> "warm deep tones"; "neon night" -> "wet night"; "earth and indigo" -> "earth and slate"; "pastel twilight" -> "pale twilight"; "green and gold" -> "open daylight"; "bright stadium light" -> "flat stadium light"; "muted pastels" -> "soft light"; "warm skin tones" -> "warm light"; "bold saturated colour" -> "bold contrast"; "industrial grey" -> "industrial steel"; "warm kitchen light" stays).
- `STYLE.md`: in §9 step 4 replace the red-subject sentence with the B&W sentence; in the style-suffix blockquote replace "no colour except where explicitly stated" with "no colour whatsoever in the artwork"; in the prompt templates replace the red-material sentences with black-ink wording (keep the green-screen chroma-key sentences for the reference-figure workflow, which never reach a panel prompt).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_style_rebuild.py tests/test_manga_five_bugs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py STYLE.md tests/test_style_rebuild.py tests/test_manga_five_bugs.py
git commit -m "fix(style): pure B&W artwork only, accent stays renderer-only"
```

---

### Task 3: Beat cadence — 5.5 s cuts clamped to 6–10 beats

**Files:**
- Modify: `scenes.py:45` (`SECONDS_PER_CUT`), `scenes.py:1049-1051` (`shots_for_duration`)
- Test: `tests/test_scenes.py:94-107`, `tests/test_style_rebuild.py:86-97`, `tests/test_orchestrator.py:297,321-332`

**Interfaces:**
- `shots_for_duration(duration_seconds: float) -> int` returns `max(6, min(10, int(round(duration / 5.5))))`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_scenes.py (replace TestPacing's two count tests)
def test_shot_count_follows_the_cinematic_arc(self):
    self.assertEqual(shots_for_duration(55), 10)
    self.assertEqual(shots_for_duration(50), 9)
    self.assertEqual(shots_for_duration(45), 8)

def test_short_and_long_windows_stay_inside_the_clamp(self):
    self.assertEqual((shots_for_duration(30), shots_for_duration(120)), (6, 10))
```

```python
# tests/test_style_rebuild.py
def test_seconds_per_cut_is_a_five_second_beat(self):
    from scenes import SECONDS_PER_CUT, shots_for_duration
    self.assertEqual(SECONDS_PER_CUT, 5.5)
    self.assertEqual(shots_for_duration(55), 10)
    self.assertEqual(shots_for_duration(30), 6)
    self.assertLessEqual(shots_for_duration(120), 10)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_scenes.py::TestPacing tests/test_style_rebuild.py::TestPacing -v`
Expected: FAIL (`18 != 10`)

- [ ] **Step 3: Implement**

```python
SECONDS_PER_CUT = 5.5

def shots_for_duration(duration_seconds: float) -> int:
    """9-10 beats for a 45-55s short: ~5.5s per cut, clamped to 6-10 beats."""
    return max(6, min(10, int(round(float(duration_seconds) / SECONDS_PER_CUT))))
```

Also update `tests/test_orchestrator.py:297` (expects `want` 18 -> 10), `:321-323` (the comment and the ceiling assertion: with 10 beats the overhead is `0.30*9 + 0.6 = 3.3 s`, so the ceiling assertion becomes `assertGreaterEqual(ceiling, 170)` still holds — verify by running), and `:332` (expects `want` 20 for a 60 s target -> `shots_for_duration(60)` = 11 -> clamped to 10, so expect 10).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_scenes.py tests/test_style_rebuild.py tests/test_orchestrator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py tests/test_scenes.py tests/test_style_rebuild.py tests/test_orchestrator.py
git commit -m "feat(scenes): remap pacing to 5.5s cuts, 6-10 beats"
```

---

### Task 4: Planner prompt — 4-part arc, POV lock, literal visual match

**Files:**
- Modify: `scenes.py:518-655` (`PLAN_SYSTEM_PROMPT_DETAILED`), `scenes.py:2050-2181` (`plan_shorts_detailed` request blocks)
- Test: `tests/test_scenes_layout.py:140-160`

**Interfaces:**
- `PLAN_SYSTEM_PROMPT_DETAILED` gains a "Story arc" section (slot table), a `POV:` header requirement, a "Panels must match the line" rule, and a "Black and white only" rule for image prompts.
- The genre block in `plan_shorts_detailed` stops asking for a "palette" and asks for tone/contrast instead.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_scenes_layout.py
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_scenes_layout.py -k "four_part_arc or forbids_colour" -v`
Expected: FAIL

- [ ] **Step 3: Implement**

Add to `PLAN_SYSTEM_PROMPT_DETAILED` (before "**Per Shot output format**"):

```
**Story arc (mandatory).** This short is 9-10 beats in four parts, and every beat belongs to one:
- Beats 1-2 — Hook and setup: who this person is, where they are, and the one concrete mystery
  or goal. Beat 1 states the POV (see below); beat 2 sharpens the anomaly with a countable detail.
- Beats 3-5 — Escalation and clues: each clue causes the character's next action. One or two of
  these beats may be a short spoken line instead of narration.
- Beats 6-8 — Reveal and climax: name and show what they find. No placeholders, no vagueness.
- Beats 9-10 — Twist and ending: the twist answers the beat 1 hook directly, and the last beat
  is the button.

**POV (one narrator, locked).** Begin the reply with `POV: first` or `POV: third`. Every
Narration line uses that person for the protagonist, from beat 1 to beat 10. Never switch
mid-story. A first-person story says "I"; a third-person story says "he" or "she".

**The panel shows the line.** Each Image prompt depicts exactly the objects and action its own
Narration line names. If the line counts steps, the frame shows the character counting steps.
If the line says pale fingers grip the door, the frame shows fingers on the doorframe.
```

And in the image-prompt section, add: "Every image prompt is pure black-and-white ink on warm cream paper: no colour words, no named colours, no coloured lighting. Describe tone and contrast, never hue."

In `plan_shorts_detailed`'s genre block, replace "Every image prompt states that time of day, lighting and palette" with "Every image prompt states that time of day and the quality of the light, in black-and-white ink terms only (no colour)".

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_scenes_layout.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py tests/test_scenes_layout.py
git commit -m "feat(scenes): require four-part arc, locked POV and literal panels in the planner"
```

---

### Task 5: New `_plan_gaps` validators (POV, colour, single sentence, vagueness, panel budget)

**Files:**
- Modify: `scenes.py:1162-1229` (`_plan_gaps`)
- Test: `tests/test_plan_repair.py`

**Interfaces:**
- `_plan_gaps(text, shots, image_prompts, *, want=0, need_arc=False, max_words=0) -> list[str]` — same signature; new gap strings appended.
- New helpers in `scenes.py`: `declared_pov(text: str, shots: list[Shot]) -> str` ("first" | "third" | ""), `pov_switch_gaps(shots, text) -> list[str]`, `single_sentence_gaps(shots) -> list[str]`, `vague_phrase_gaps(shots) -> list[str]`, `visual_match_gaps(shots, image_prompts) -> list[str]`, `panel_budget_gaps(shots, max_panels=14) -> list[str]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_plan_repair.py (new class)
class TestNewValidators(unittest.TestCase):
    def shots(self, *lines):
        from scenes import Shot
        return [Shot(narration=n, shot_size="medium", place="a cellar stair",
                     action="counts the steps", story_object="wooden steps",
                     narrative_role="build_tension", seconds=5.0) for n in lines]

    def test_a_pov_switch_is_a_gap(self):
        from scenes import _plan_gaps
        shots = self.shots("I counted fourteen steps down to the cellar.",
                           "He counted fourteen steps down to the cellar.")
        gaps = _plan_gaps("POV: first", shots, {1: "a", 2: "a"}, want=2)
        self.assertTrue(any("POV" in g for g in gaps), gaps)

    def test_a_consistent_first_person_plan_has_no_pov_gap(self):
        from scenes import _plan_gaps
        shots = self.shots("I counted fourteen steps down to the cellar.",
                           "My mother had built those steps herself.")
        gaps = _plan_gaps("POV: first", shots, {1: "a", 2: "a"}, want=2)
        self.assertFalse([g for g in gaps if "POV" in g], gaps)

    def test_a_colour_word_in_an_image_prompt_is_a_gap(self):
        from scenes import _plan_gaps
        shots = self.shots("I counted fourteen steps down to the cellar.")
        gaps = _plan_gaps("", shots, {1: "a man in a red coat under cold blue light"}, want=1)
        self.assertTrue(any("colour" in g.lower() for g in gaps), gaps)

    def test_ellipsis_and_two_sentences_are_a_gap(self):
        from scenes import _plan_gaps
        shots = self.shots("I counted fourteen steps... Then I ran.")
        gaps = _plan_gaps("", shots, {1: "a"}, want=1)
        self.assertTrue(any("sentence" in g.lower() for g in gaps), gaps)

    def test_a_vague_reveal_phrase_is_a_gap(self):
        from scenes import _plan_gaps
        from scenes import Shot
        shots = [Shot(narration="His widened eyes mirrored the impossible truth.",
                      shot_size="close_up", place="the cellar", action="sees the truth",
                      story_object="a pale face", narrative_role="deliver_payload", seconds=5.0)]
        gaps = _plan_gaps("", shots, {1: "a pale face in the cellar"}, want=1)
        self.assertTrue(any("vague" in g.lower() for g in gaps), gaps)

    def test_a_prompt_that_omits_the_story_object_is_a_gap(self):
        from scenes import _plan_gaps
        shots = self.shots("I counted fourteen steps down to the cellar.")
        gaps = _plan_gaps("", shots, {1: "a dark empty room"}, want=1)
        self.assertTrue(any("panel" in g.lower() or "object" in g.lower() for g in gaps), gaps)

    def test_too_many_panels_is_a_gap(self):
        from scenes import _plan_gaps
        from scenes import Shot
        shots = [Shot(narration="I counted fourteen steps down to the cellar.",
                      shot_size="medium", place="a cellar stair", action="counts the steps",
                      story_object="wooden steps", narrative_role="build_tension",
                      layout="sequential_triptych", seconds=5.0) for _ in range(6)]
        gaps = _plan_gaps("", shots, {i: "wooden steps in a cellar stair" for i in range(1, 7)},
                          want=6)
        self.assertTrue(any("panel" in g.lower() for g in gaps), gaps)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_plan_repair.py::TestNewValidators -v`
Expected: FAIL (no POV/colour/sentence/vague gaps exist yet)

- [ ] **Step 3: Implement the validators in `scenes.py`**

- `declared_pov(text, shots)`: read `POV:\s*(first|third)` from the reply text; if absent, infer from the first two narration lines (a line with a first-person pronoun -> "first"; a line with a third-person subject pronoun -> "third"); else "".
- `pov_switch_gaps(shots, text)`: for each line, collect first-person markers (`\b(i|my|me|mine|myself|we|our|us)\b`) and third-person markers (`\b(he|she|his|her|him|hers|himself|herself|they|their|them)\b`). A line's *protagonist* person is the one that appears; a third-person marker inside a possessive phrase that follows a first-person marker (`my mother`, `my sister`) is not a protagonist marker. If a line has both sets and the third-person set appears in a subject position (start of a clause or right after a comma) while the expected person is first -> gap "shot N switches POV". If the expected person is third and a line starts with a first-person marker -> gap.
- `single_sentence_gaps(shots)`: for each narration, count sentence terminators (`.!?`) outside quotes; more than one -> gap; `...` or `…` present -> gap; word count outside 5–16 -> gap.
- `vague_phrase_gaps(shots)`: banned phrases `impossible truth`, `something moving`, `unspeakable`, `indescribable`, `a presence`, `something in the dark`, `the truth of it all`; checked in narration and in the matching image prompt.
- `visual_match_gaps(shots, image_prompts)`: for each shot with a prompt, the head token of `story_object` (longest word, stop words removed) and the first verb of `action` must appear in the prompt (case-insensitive, simple stem match: match if either the token or the token minus a trailing "s"/"ing"/"ed" is present).
- `panel_budget_gaps(shots, max_panels=14)`: sum `len(shot.panels_list())`; if above `max_panels` -> gap naming the count and the beats to collapse.
- Wire all of these into `_plan_gaps` (append to the existing `gaps` list). Keep the existing checks and their exact wording — other tests pin them.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_plan_repair.py -v`
Expected: PASS (existing repair tests included)

- [ ] **Step 5: Commit**

```bash
git add scenes.py tests/test_plan_repair.py
git commit -m "feat(scenes): validate POV, colour, sentence shape, vagueness and panel budget"
```

---

### Task 6: Fail loudly when gaps survive the repair rounds

**Files:**
- Modify: `scenes.py:2204-2226` (`plan_shorts_detailed` repair loop)
- Test: `tests/test_plan_repair.py`

**Interfaces:**
- `plan_shorts_detailed(...)` raises `RuntimeError` when `_plan_gaps` still reports gaps after `PLAN_REPAIR_ROUNDS`, instead of returning the best-effort plan.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_plan_repair.py
def test_a_plan_that_stays_broken_is_refused(self):
    broken = detailed_reply(8).replace(
        "- Narration: \"She crosses", "- Narration: \"She crosses...", 1)
    with patch("scenes.request_title", return_value=""), \
         patch("scenes._openrouter", return_value=broken):
        with self.assertRaises(RuntimeError) as err:
            plan_shorts_detailed(theme="t", api_key="k", want=8)
    self.assertIn("gap", str(err.exception).lower())
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_plan_repair.py -k test_a_plan_that_stays_broken_is_refused -v`
Expected: FAIL (no exception raised)

- [ ] **Step 3: Implement**

In `plan_shorts_detailed`, after the repair loop, recompute `gaps = _plan_gaps(text, shots, image_prompts, ...)`; if `gaps` is non-empty, log them at ERROR level and raise `RuntimeError("The plan still has gaps after N repair rounds: ...")`. The repair loop's "keep the first plan" branch must not bypass this check.

Note: the existing test `test_repair_rounds_are_bounded_and_a_useless_fix_is_discarded` expects `plan_shots_detailed` to return a plan when the repair does not help; that test's fixture (`detailed_reply(8)`) is a *complete* plan except for one missing field, so it must keep returning — update the fixture only if the new validators reject it, and if they do, fix the fixture rather than weakening a validator.

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_plan_repair.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py tests/test_plan_repair.py
git commit -m "feat(scenes): refuse to ship a plan that still has gaps"
```

---

### Task 7: Panel budget — no tail truncation, narrative-priority collapse

**Files:**
- Modify: `orchestrator.py:562-576` (panel cap), `orchestrator.py:630-636` (frame alignment), `scenes.py:768-816` (`Shot.panels_list`)
- Test: `tests/test_orchestrator.py`, `tests/test_style_rebuild.py:445-472`

**Interfaces:**
- New in `scenes.py`: `collapse_to_budget(shots: list[Shot], budget: int) -> list[Shot]` — returns a copy of the shot list with multi-panel beats collapsed to a single hero panel, in the fixed order `establish_context`, `introduce_subject`, `evidence`, `emotional_beat`, `build_tension` (latest beat of a role first). `deliver_payload`, `resolution`, `call_to_action` are never collapsed. If the single-panel beats alone exceed `budget`, the function raises `RuntimeError`.
- `Shot.panels_list()` derivation: a derived page is 1 panel unless the shot's layout is one of `intro_montage`, `sequential_triptych`, `asymmetric_split`, `pip_inset`, `impact_beam_cut` — role-based derivation (`evidence` -> 2, `introduce_subject` -> 2, `deliver_payload` -> 3) is removed.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_orchestrator.py
class TestPanelBudget(unittest.TestCase):
    def test_the_climax_is_never_the_tail_that_gets_cut(self):
        from scenes import Shot, collapse_to_budget
        shots = [Shot(narration="The pale hand grips the riser.", shot_size="close_up",
                      place="the cellar", action="grips the riser", story_object="pale hand",
                      narrative_role="deliver_payload", layout="impact_beam_cut",
                      seconds=5.0) for _ in range(4)]
        out = collapse_to_budget(shots, 6)
        self.assertTrue(all(len(s.panels_list()) == 3 for s in out), out)

    def test_a_clue_beat_collapses_before_the_climax(self):
        from scenes import Shot, collapse_to_budget
        clue = Shot(narration="The boot print is fresh.", shot_size="insert", place="the stair",
                    action="shows a boot print", story_object="boot print",
                    narrative_role="evidence", layout="sequential_triptych", seconds=5.0)
        climax = Shot(narration="The pale hand grips the riser.", shot_size="close_up",
                      place="the cellar", action="grips the riser", story_object="pale hand",
                      narrative_role="deliver_payload", layout="impact_beam_cut", seconds=5.0)
        out = collapse_to_budget([clue, climax], 3)
        self.assertEqual(len(out[0].panels_list()), 1)
        self.assertEqual(len(out[1].panels_list()), 3)

    def test_more_beats_than_budget_is_refused(self):
        from scenes import Shot, collapse_to_budget
        shots = [Shot(narration="A line.", shot_size="medium", place="a room",
                      action="waits", story_object="no object",
                      narrative_role="build_tension", layout="panel", seconds=5.0)
                 for _ in range(5)]
        with self.assertRaises(RuntimeError):
            collapse_to_budget(shots, 3)
```

```python
# tests/test_style_rebuild.py (update the existing derivation test)
def test_an_ordinary_beat_derives_one_panel(self):
    from scenes import Shot
    shot = Shot(narration="She lifts the lantern.", shot_size="medium", place="alley",
                action="raises lantern", story_object="lantern", narrative_role="evidence",
                layout="panel")
    self.assertEqual(len(shot.panels_list()), 1)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_orchestrator.py::TestPanelBudget tests/test_style_rebuild.py -k "panel or PanelBudget" -v`
Expected: FAIL (`collapse_to_budget` does not exist; derivation still returns 2 panels for `evidence`)

- [ ] **Step 3: Implement**

- Add `collapse_to_budget` to `scenes.py`.
- Rewrite `Shot.panels_list()` so a derived page has one hero panel unless the layout is one of the five multi-panel layouts (explicit stored `panels` still win).
- In `orchestrator.run_pipeline`: delete the `panel_cap` block; expand the panels; if the expanded count exceeds `max_image_attempts`, call `collapse_to_budget(shots, max_image_attempts)` and re-expand; log every collapse; then align frames 1:1 with the expanded panels (no `None` placeholders for panels inside the budget).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_orchestrator.py tests/test_style_rebuild.py tests/test_task5_orchestrator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py orchestrator.py tests/test_orchestrator.py tests/test_style_rebuild.py
git commit -m "fix(orchestrator): generate every panel, collapse clues before the climax"
```

---

### Task 8: Renderer — no cloned panels, no dashed-empty pages

**Files:**
- Modify: `manga_renderer.py:1180-1192` (`render_beat`)
- Test: `tests/test_manga_renderer.py`

**Interfaces:**
- `render_beat` collapses a multi-slot layout to a single full-frame panel when fewer images are supplied than there are slots (using the first image) instead of repeating the last image.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_manga_renderer.py
def test_a_beat_with_one_image_and_three_slots_does_not_clone():
    from PIL import Image
    from manga_renderer import render_beat
    from scenes import Shot
    shot = Shot(narration="The pale hand grips the riser.", shot_size="close_up",
                place="the cellar", action="grips the riser", story_object="pale hand",
                narrative_role="deliver_payload", layout="impact_beam_cut", seconds=3.0)
    img = Image.new("RGB", (400, 600), (30, 30, 30))
    canvas = render_beat(beat_index=0, shot=shot, imgs=[img], t_sec=1.0, span_s=3.0,
                         clip_s=3.0)
    assert canvas is not None
```

Plus a unit-level assertion on the chosen source: import the private helper that picks the source image and assert it returns the first image for a 1-image/3-slot case (add `_slot_images(imgs: list, n: int) -> list` to `manga_renderer.py` and have `render_beat` use it).

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_manga_renderer.py -k "clone" -v`
Expected: FAIL (`_slot_images` does not exist)

- [ ] **Step 3: Implement**

```python
def _slot_images(imgs: list, n: int) -> list:
    """One image per panel slot, never a repeat: a short list collapses to one full frame."""
    if not imgs:
        return []
    if len(imgs) < n:
        logger.warning("%d image(s) for %d panel slots: collapsing to a single frame "
                       "instead of repeating one image", len(imgs), n)
        return [imgs[0]]
    return list(imgs[:n])
```

In `render_beat`, replace `src = imgs[i] if i < len(imgs) else imgs[min(i, len(imgs) - 1)]` with the slot list, and when the slot list has fewer entries than `rects`, reduce `rects` to a single full-canvas rect. Remove the `role == "empty"` dashed-empty branch from the production path (keep `_paste_dashed_empty` for the preview path).

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_manga_renderer.py tests/test_manga_five_bugs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add manga_renderer.py tests/test_manga_renderer.py
git commit -m "fix(renderer): never repeat one image across panel slots"
```

---

### Task 9: Per-run frame directories, manifest, no `.jpg` preference

**Files:**
- Modify: `images.py:204-251` (`frame_index`, `load_frames`, `_save`), `images.py:379-612` (`produce_images`), `orchestrator.py:577-583`
- Test: `tests/test_images.py:387-405`

**Interfaces:**
- `load_frames(img_dir: Path, manifest: dict | None = None) -> list[Path]` — one file per index; when several files share an index the newest mtime wins (no `.jpg` preference); when a manifest is given, only files listed in it are considered.
- `produce_images(...)` writes `manifest.json` in `img_dir`: `{"frames": [{"index": int, "file": str, "prompt_sha": str, "bytes": int}]}`.
- New in `orchestrator.py`: `run_frames_dir(series_id: str, part: int, strategy: str) -> Path` returning `build/frames/<series_id>-p<part>-<strategy>/`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_images.py (replace test_one_file_per_beat_and_jpg_wins)
def test_one_file_per_beat_and_the_newest_wins(self):
    self.write("frame_0.jpg", b"older")
    self.write("frame_0.png", b"newer")
    self.write("frame_1.png", b"\x89PNG")
    loaded = images.load_frames(self.dir)
    self.assertEqual([p.name for p in loaded], ["frame_0.png", "frame_1.png"])

def test_a_manifest_limits_which_files_are_read(self):
    self.write("frame_0.jpg")
    self.write("frame_1.jpg")
    manifest = {"frames": [{"index": 0, "file": "frame_0.jpg"}]}
    loaded = images.load_frames(self.dir, manifest=manifest)
    self.assertEqual([p.name for p in loaded], ["frame_0.jpg"])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_images.py -v`
Expected: FAIL (`frame_0.jpg` still wins)

- [ ] **Step 3: Implement**

- `load_frames`: group candidates by index; pick by manifest when given, else newest mtime.
- `produce_images`: track each saved frame's index, prompt hash, size, and provider; write `manifest.json` at the end.
- `orchestrator.run_pipeline`: use `run_frames_dir(...)` instead of the flat `build/frames` for fresh runs; for `--reuse-frames`, read the manifest from the last run's directory for that series/part, and only fall back to a flat scan when no manifest exists.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_images.py tests/test_task5_orchestrator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add images.py orchestrator.py tests/test_images.py
git commit -m "fix(images): per-run frame dirs with a manifest, newest file wins"
```

---

### Task 10: Hard pre-render gate

**Files:**
- Create: `frame_gate.py`
- Modify: `orchestrator.py` (call the gate before `render_manga`)
- Test: `tests/test_frame_gate.py`

**Interfaces:**
- `frame_gate.py` provides `validate_frames(frames: list[Path], beats: list[tuple[int, int]] | None = None) -> list[str]` (returns gap strings; empty means all good) and `assert_frames_valid(frames, beats=None) -> None` (raises `RuntimeError` listing the bad panels).
- A frame is invalid when: the file is missing; the size is under 50 KB; PIL cannot decode it; the width is not smaller than the height; the luma standard deviation is under 15.0; or two frames that belong to the same multi-panel beat are byte-identical.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_frame_gate.py
import numpy as np
from PIL import Image


def _write(tmp_path, name, color, size=(400, 600)):
    p = tmp_path / name
    Image.new("RGB", size, color).save(p)
    return p


def test_a_missing_frame_is_reported(tmp_path):
    from frame_gate import validate_frames
    gaps = validate_frames([tmp_path / "nope.png"])
    assert gaps and "missing" in gaps[0].lower()


def test_a_blank_cream_frame_is_reported(tmp_path):
    from frame_gate import validate_frames
    p = _write(tmp_path, "blank.png", (244, 240, 230))
    gaps = validate_frames([p])
    assert gaps and "blank" in gaps[0].lower()


def test_two_identical_frames_in_one_beat_are_reported(tmp_path):
    from frame_gate import validate_frames
    a = _write(tmp_path, "a.png", (10, 10, 10))
    b = tmp_path / "b.png"
    b.write_bytes(a.read_bytes())
    gaps = validate_frames([a, b], beats=[(0, 0), (0, 1)])
    assert gaps and "identical" in gaps[0].lower()


def test_a_good_frame_passes(tmp_path):
    from frame_gate import validate_frames
    arr = np.random.default_rng(0).integers(0, 255, (600, 400, 3), dtype=np.uint8)
    p = tmp_path / "good.png"
    Image.fromarray(arr).save(p)
    assert validate_frames([p]) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_frame_gate.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'frame_gate'`)

- [ ] **Step 3: Implement `frame_gate.py` and call it in the orchestrator**

In `orchestrator.run_pipeline`, after the frames are loaded/generated and before `render_manga`:

```python
from frame_gate import assert_frames_valid
assert_frames_valid(panel_frames, beats=[(shot_index, panel_index) for ...])
```

On failure the exception propagates (the CLI exits non-zero); no video is written.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_frame_gate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add frame_gate.py orchestrator.py tests/test_frame_gate.py
git commit -m "feat(orchestrator): refuse to render panels without a real, distinct image"
```

---

### Task 11: VO pacing — one sentence, 1.0x, 0.30 s gaps, -26 dB bed

**Files:**
- Modify: `audio_mixer.py:62` (`MUSIC_DB`), `music.py:148` (`mix_graph` default)
- Test: `tests/test_audio_mixer.py`, `tests/test_music.py`, `tests/test_style_rebuild.py:384,898`

**Interfaces:**
- `audio_mixer.MUSIC_DB == -26.0`; `music.mix_graph(..., music_db=-26.0)` default.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_audio_mixer.py
def test_the_ambient_bed_sits_at_minus_26_db(self):
    import audio_mixer
    assert audio_mixer.MUSIC_DB == -26.0
```

```python
# tests/test_music.py
def test_the_graph_defaults_to_a_quiet_bed(self):
    import music
    graph = music.mix_graph(10.0)
    assert "volume=-26.0dB" in graph
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_audio_mixer.py tests/test_music.py -k "26_db or quiet_bed" -v`
Expected: FAIL (`-18.0` today)

- [ ] **Step 3: Implement**

Change both defaults to `-26.0` and keep the existing `mix_final` graph construction unchanged (it already passes `MUSIC_DB`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_audio_mixer.py tests/test_music.py tests/test_style_rebuild.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add audio_mixer.py music.py tests/test_audio_mixer.py tests/test_music.py
git commit -m "feat(audio): quiet the ambient bed to -26 dB"
```

---

### Task 12: `--plan-only` report + `pending_plan.json`, and `--from-plan`

**Files:**
- Modify: `scenes.py` (new `format_plan_report`), `orchestrator.py:494-518` (plan-only branch), `orchestrator.py:886-899` (CLI)
- Test: `tests/test_orchestrator.py`

**Interfaces:**
- `scenes.format_plan_report(shots: list[Shot], image_prompts: dict[int, str], *, title: str = "", pov: str = "", genre: str = "", max_images: int = 16) -> str` — a human-readable report: title, POV, genre, beat count, estimated seconds, then per beat the arc slot, role, layout, panel count, narration, place/action/object, and per panel the scrubbed prompt and the running distinct-image count.
- `scenes.arc_slot(index: int, total: int) -> str` — "Hook/Setup", "Escalation/Clues", "Reveal/Climax", "Twist/Ending".
- `scenes.save_pending_plan(path: Path, shots, image_prompts, *, title, pov, genre, character) -> None` and `scenes.load_pending_plan(path: Path) -> dict`.
- `orchestrator.run_pipeline(..., from_plan: str | None = None)`.
- CLI: `--from-plan PATH`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_orchestrator.py
class TestPendingPlan(unittest.TestCase):
    def test_plan_only_writes_the_pending_plan_and_leaves_state_alone(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from orchestrator import run_pipeline
        cfg = {"CFAI_TOKEN": "", "CF_ACCOUNT_ID": "", "OPENROUTER_API_KEY": "",
               "SHOTS_PER_PART": 0, "PREFERRED_SECONDS": 55.0, "MIN_SECONDS": 45.0,
               "MAX_SECONDS": 75.0, "HARD_MAX_SECONDS": 175.0, "IMAGE_STRATEGY": "edit",
               "SERIES_PARTS": 1, "KOKORO_VOICE": "auto", "MUSIC_ENABLED": False,
               "CTA_SECONDS": 0.0, "THUMBNAIL": False, "CLEANUP_AFTER_UPLOAD": False}
        state = {"processed": [], "daily": {}}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch("orchestrator.load_config", return_value=cfg), \
                 patch("orchestrator.load_state", return_value=state), \
                 patch("orchestrator.save_state", return_value="{}"), \
                 patch("orchestrator.Path", Path):
                run_pipeline(plan_only=True)
            pending = root / "build" / "pending_plan.json"
            assert pending.exists()
            data = json.loads(pending.read_text(encoding="utf-8"))
            assert data["shots"] and data["image_prompts"]
```

(The test must patch the working directory so the file lands in a temp tree; adjust to the repo's existing pattern for temp-dir tests.)

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_orchestrator.py::TestPendingPlan -v`
Expected: FAIL (no `build/pending_plan.json` today)

- [ ] **Step 3: Implement**

- In `scenes.py`, add `arc_slot`, `format_plan_report`, `save_pending_plan`, `load_pending_plan`.
- In `orchestrator.run_pipeline`, the `plan_only` branch: print the report, write `build/pending_plan.json`, and **do not** call `Path("state.json").write_text(...)`.
- Add `from_plan`: when set, load the pending plan, rebuild the `Shot` list with `Shot.from_dict`, rebuild the image prompts, re-validate with `_plan_gaps` (raise on gaps), and use them instead of calling the planner. `--from-plan` with `--plan-only` raises `ValueError`.
- Add the CLI flag `--from-plan PATH`.

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_orchestrator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scenes.py orchestrator.py tests/test_orchestrator.py
git commit -m "feat(orchestrator): export pending_plan.json and render an approved plan with --from-plan"
```

---

### Task 13: Full suite green, then the plan-only run for approval

**Files:**
- No code changes expected; fix anything the suite surfaces.

- [ ] **Step 1: Run the whole suite**

Run: `python -m pytest -q`
Expected: PASS with no errors. Any failure is either a stale pin from this change (update the pin) or a real regression (fix the code).

- [ ] **Step 2: Run the plan-only pass**

Run: `python orchestrator.py --plan-only`
Expected: the report prints 9–10 beats with locked POV, panel counts, and scrubbed prompts; `build/pending_plan.json` is written; `state.json` is unchanged; no image provider is called.

- [ ] **Step 3: Present the script and prompts for approval**

Print the beat-by-beat script, panel counts and scrubbed prompts to the user, then stop. No images, no render, until the user approves and asks for `--from-plan build/pending_plan.json`.
