# Cinematic Story Pipeline — Approach A Design

- **Date:** 2026-12-11
- **Status:** Pending human approval (brainstorming gate). Nothing is built until approved.
- **Approach chosen:** A — tighten the existing planner + enforce validators in `_plan_gaps`, plus all common visual fixes and the 4 extra details from the requester (frame isolation, dynamic choreography, strict colour scrub, natural VO pacing).

## 1. Intent and why

The 2026-12-10 render (`output_short.mp4`, series "The Extra Step at Midnight") is unwatchable for four measured reasons, not opinions:

1. **Blank climax (00:49–01:14).** 18 shots expand to **26 panels**, but `orchestrator.py:566` caps generation at `panel_cap = max(8, round(55/3)) = 18`. Panels 18–25 (shots 12–17 — the entire climax and ending) receive `None` frames and render via `manga_renderer._paste_dashed_empty` (`manga_renderer.py:160,1186`). The generations did not fail; they were never sent to a provider. The budget cut the tail, and the tail is the climax.
2. **Red coat/face/lips.** Measured in `build/frames/`: `frame_9.png` is 21.2% red pixels, `frame_13.png` 19.0%, others ≈0%. The renderer/prep apply no red remap (accent is UI-only), so the red was baked in by image models obeying planner-written prompts containing *"…the one spot-colour subject is painted FLAT PURE RED (#FF0000)"* and colour-lighting phrases (*"Cold blue night light…"*). Every one of the 18 stored prompts contains both "red" and "blue". Feeding sources: `scenes.STYLE`'s *"except one explicitly stated spot-colour prop painted flat"* clause (`scenes.py:129-136`) and `STYLE.md` §9 templates (`STYLE.md:111,122`). With no named spot prop, models painted the nearest subject — the character.
3. **Cloned panels (bare feet ×3 at 00:46).** `manga_renderer.py:1188`: `src = imgs[i] if i < len(imgs) else imgs[min(i, len(imgs)-1)]`. One image + a multi-slot grid = the same image in every slot.
4. **Unfollowable story.** 18 shots come from `scenes.shots_for_duration` (`scenes.py:1049`, `SECONDS_PER_CUT = 3.0`). `PLAN_SYSTEM_PROMPT_DETAILED` (`scenes.py:518`) has no 4-part arc and no POV lock within a part (the "same narrator" instruction in `plan_shorts_detailed` only fires when `story_so_far` is present, i.e. parts 2+). `_plan_gaps` (`scenes.py:1162`) validates neither POV nor arc, so POV drifts I→he after shot 0 and vague filler ("impossible truth", "something moving") passes. Result: no named reveal, no payoff tied to the hook.

Bonus found in recon: `build/frames/` mixes stale Dec-10 and fresh Dec-11 files per index, and `load_frames` (`images.py:210,216`) prefers `.jpg` over `.png`, so `--reuse-frames` can silently load older renders.

## 2. Goals, non-goals, anti-goals

**Goals**
- One story per short: **9–10 beats, ~45–55 s**, strict 4-part arc (Hook/Setup 1–2, Escalation/Clues 3–5, Reveal/Climax 6–8, Twist/Ending 9–10), single locked POV, 1–2 optional short spoken dialogue lines, literal visual-to-text match per beat.
- Every panel that reaches the renderer has a valid, distinct image on disk. No dashed-empty pages, ever. Retry once automatically, then fail loudly.
- Artwork is pure B&W G-pen ink. Spot accent colour is 100% UI/FX-only (header bar, narration drop-shadow, SFX text, end-card bar). Zero colour instructions in any image prompt.
- Keep dynamic choreography: crisp single-panel beats with Ken Burns + drifting particles; multi-panel beats (`intro_montage`, `pip_inset`, `speedline_eye_strip`, `impact_beam_cut`) only where every slot has its own distinct generated image, total distinct images ≤ `MAX_IMAGE_ATTEMPTS`.
- Natural VO: one clean complete sentence per beat, one TTS call at 1.0×, no mid-sentence `...` breaks, 0.25–0.35 s gaps, quiet −26 dB ambient bed.
- Print the full 9–10 beat script + panel prompts (plan-only) for human approval **before** any image generation or rendering.

**Non-goals**
- No new image/TTS providers, no new renderer, no UI changes, no changes to upload/publishing, quota, or series-part publishing logic.
- No multi-part (parts 1–3) restructuring beyond making the per-part arc validators aware of part position (see §4.2).
- The spot-accent picker (`pick_spot_color`/`resolve_spot_color`) stays — it now feeds UI only.

**Anti-goals (failure even if it "works")**
- A 9-beat plan that still reads as disconnected filler, switches POV, or hides the reveal behind vague phrases.
- A gate that merely *logs* a missing frame and renders a blank/cloned panel anyway.
- A colour scrub that strips the prompt's subject matter along with the colour word (panels must still depict the line literally).
- Breaking the legacy slideshow-pinned tests (memory: `manga-panels-renderer.md` — legacy tests must pin the slideshow renderer).

## 3. Constraints

- Existing pipeline shape is kept: plan → images → TTS → timeline → render → (upload). Existing repair loop (`PLAN_REPAIR_ROUNDS = 2`, discard repair if gap count does not shrink) is the enforcement point.
- Duration ceilings unchanged: `MIN_SECONDS` 45, `PREFERRED_SECONDS` ~55, `MAX_SECONDS` 75, `HARD_MAX_SECONDS` 175 (`config.py`). `BEAT_GAP = 0.30` (`orchestrator.py:40`) already sits inside 0.25–0.35 s and mirrors `audio_mixer.DEFAULT_GAP_S` — keep both, assert with a test.
- Image budget: `MAX_IMAGE_ATTEMPTS` (default 16, `config.py`) is a hard ceiling on distinct generated images per short. The design must fit 9–10 beats + allowed multi-panel extras inside it, and degrade gracefully if a user sets it lower.
- Planner chain unchanged: Antigravity OAuth → OpenRouter free models → local template fallback. The template fallback (`_template_shots`, currently 13 lantern lines) must be rewritten to the same 9–10 beat arc, otherwise fallback bypasses every new guarantee.
- Multi-part stories: `validate_story_position` already requires middle parts to end on a hook and final parts to end on `resolution`. The arc template must respect that (mini-arc per part, full twist only in the final part) — see §4.2.
- Tests are pytest under `tests/`; several pin today's behaviour (`shots_for_duration(55) == 18`, `.jpg` preference, 3 s cuts). Those pins are *expected* to change and are listed in §7.

## 4. Approaches considered

**A — Tighten the existing planner + validators in `_plan_gaps` (chosen).**
Rewrite `PLAN_SYSTEM_PROMPT_DETAILED` around a mandatory slot template, cut the default beat count to 9–10, declare and lock POV from beat 1, mandate literal visual match, then enforce all of it in the existing `_plan_gaps` repair loop: POV scan, arc-role sequence, single-sentence VO, banned-vague-phrase check, colour-word scrub, panel-budget feasibility. Least invasive; reuses repair infrastructure that already discards non-improving repairs.
*Trade-off:* enforcement strength depends on validator quality (mitigated by tests + a deterministic scrub safety net in `anchor_prompt`).

**B — Dedicated structured storyboard step (rejected for now).**
A new `plan_storyboard()` producing 9 slot-objects first, then expanding to shots. Strongest guarantee, but touches orchestrator state, multi-part logic, and fallback; more code and risk. Named fallback if A still drifts in practice.

**C — Post-plan "story doctor" pass (rejected).**
Generate 18 shots, then an LLM pass compresses to 9 beats. Adds a second LLM call, is itself drift-prone, and doesn't fix the panel math. Rejected.

The human partner picked **A**, plus the 4 extra details (§5.6–§5.9) and all common visual fixes (§5.4–§5.6).

## 5. Chosen design

### 5.1 Beat budget and duration math (`scenes.shots_for_duration`, `orchestrator.resolve_part`)

- `shots_for_duration(duration)`: change from `round(duration / 3.0)` (18 @ 55 s) to the fixed formula `max(6, min(10, int(round(duration / 5.5))))` → 45 s ⇒ 8, 50 s ⇒ 9, 55 s ⇒ 10, 30 s ⇒ 6 (floor), 120 s ⇒ 10 (ceiling). No discrete mapping table. `SECONDS_PER_CUT` becomes 5.5 (update `test_style_rebuild` range assertion accordingly).
- `SHOTS_PER_PART` config override still wins when set, but a `want` > 10 is a hard `_plan_gaps` gap (§5.3a) under the fail-loudly exhaustion rule — it must never silently clamp or truncate, because a >10-beat demand contradicts the arc template and the panel budget.
- Word budget follows automatically: existing `words_for_duration`/`max_words` plumbing in `resolve_part` divides across `want`; at 55 s, ~135 words / 10 beats ≈ 13 words/line, inside the spoken-words window (see §5.3d).
- `fit_shot_count` behaviour (trim to `want`, keep last as resolution, never pad) is unchanged.

### 5.2 Planner prompt rewrite (`scenes.PLAN_SYSTEM_PROMPT_DETAILED`, `plan_shorts_detailed`)

The system prompt gains a mandatory slot template. For a standalone/final part (9–10 beats):

| Beats | Arc part | Required content |
|---|---|---|
| 1–2 | Hook / Setup | WHO (named character), WHERE, and the concrete mystery/goal. Beat 1 declares the POV pronoun; beat 2 sharpens the anomaly with a countable/concrete detail. |
| 3–5 | Escalation / Clues | Each clue causes the next action. 1–2 of these beats may be a short spoken dialogue/whisper line instead of narration. Place moves are spoken. |
| 6–8 | Reveal / Climax | Beat 6–7 NAME and SHOW the discovered object/actor concretely. Beat 8 is the character's reaction. No vague placeholders. |
| 9–10 | Twist / Ending | Beat 9 pays off beat 1's hook directly (answers *why* the anomaly exists). Beat 10 is the button/end-card beat. |

- **POV lock instruction:** the plan header declares `POV: first` or `POV: third`; every narration line uses only that pronoun set for the protagonist. Dialogue lines are attributed consistently ("I whispered…" / "he whispered…"). A mid-story switch is a plan defect the repair loop names explicitly.
- **Literal visual match:** each beat's Image prompt must depict the exact `story_object` + `action` named in its narration (e.g. line mentions counting steps ⇒ image shows the character counting steps with a flashlight; line mentions fingers on the riser ⇒ image shows fingers on the riser). The prompt's first sentence after the character sheet is `<place>. <story_object> <action>.` — the existing overlap data is reused by the validator (§5.3e).
- **Dialogue:** allowed on 1–2 escalation beats as the beat's single spoken sentence (quoted), still generated in one TTS call. Speaker pills already exist in the renderer (`draw_speaker_pill`/`accent_subject`).
- **Multi-part adaptation:** when `total_parts > 1` and this is not the final part, beats 9–10 become *cliffhanger hook* (existing `validate_story_position` rule: end on `build_tension`/`deliver_payload`, never `resolution`); the twist slot is reserved for the final part. The "same narrator" recap instruction already handles parts 2+; the POV declaration extends it to part 1.
- **Genre block:** keep, but delete any phrasing that invites colour/light instructions in image prompts (the genre block currently tells image prompts to state "time of day, lighting and palette" — "palette" is now explicitly B&W ink values only: deep blacks, flat greys, cream paper).

### 5.3 New `_plan_gaps` validators (`scenes.py:1162`)

All checks append human-readable gaps naming the beat, so the existing repair round (`_request_repair`) can fix them; a repair that doesn't reduce gap count is already discarded. **Exhaustion rule (decided 2026-12-11): fail loudly, no render.** If any §5.3 gap remains after both repair rounds, the run aborts with the remaining gaps listed and produces no short — it never silently ships a POV-mixed, multi-sentence, colour-instructed, or vague-reveal plan. (For colour specifically: the deterministic strip in `anchor_prompt` runs first; the plan counts as clean only if re-validation of the anchored prompts passes — a banned term surviving the strip, e.g. embedded in the `<place>. <object> <action>.` sentence, is a remaining gap and aborts.) Checks:

a) **Arc/role sequence.** `want` must be 6–10 for normal durations; role sequence must match the slot template for the part position (final part: beat 9–10 resolve/twist; middle part: ends on hook). The reveal beat (first `deliver_payload` at position ≥6) must have a concrete `story_object`.
b) **POV consistency.** Detect protagonist pronoun sets per line: first-person (`I`, `my`, `me`, `we`, `our`) vs third-person (`he`, `she`, `his`, `her`, `himself`, `herself`). The expected set is declared in the plan header, else inferred from beats 1–2. Any later beat using the other set for the protagonist is a gap. *Builder's call:* pronoun heuristics must tolerate non-protagonist references (e.g. "my mother" in a first-person line; "her" referring to the mother in a third-person line) — test with the actual failing 18-line script as a fixture.
c) **Colour-word scrub (hard validator).** Scan every planned image prompt (raw and anchored). Reject on word-boundary, case-insensitive match of: colour names (`red`, `blue`, `azure`, `crimson`, `scarlet`, `golden`, `yellow`, `green`, `purple`, `pink`, `orange`, `violet`, `cyan`, `magenta`, `brown`), hex codes (`#FF0000`, any `#RRGGBB`), `spot-colour`/`spot-color`, `pure red`, `night light`, and colour-lighting phrases (`cold blue`, `warm amber`, …). **Sole exception (fixed):** `grey` is permitted only inside the exact phrases `flat light-grey`, `flat light grey`, `light-grey wash`, `light grey wash` (the B&W wash vocabulary in `STYLE`); any other use of `grey`/`gray` is a gap. The gap message lists the offending word so the repair round removes it. **Safety net:** `anchor_prompt()` deterministically strips colour clauses before appending `STYLE`, logging each strip — a repaired-or-not plan can never send a colour instruction to an image model. **Strip granularity (fixed):** strip the minimal clause containing the banned term (comma/semicolon-delimited clause within the sentence), never the whole sentence, so e.g. *"a grey coat in cold blue light"* keeps the coat and loses only *"cold blue light"*. Stripping must not remove the `<place>. <object> <action>.` sentence's subject or verb; if a banned term sits inside that core sentence, the stripper leaves it and the gap (not the stripper) owns the fix, failing loudly per the exhaustion rule.
d) **Single-sentence VO.** Each narration line: exactly one sentence terminator at the end (allow one quoted dialogue sentence), no `...`/`…`, no mid-line em-dash scene break, 5–16 words (`_spoken_words` window widened from the current ~5–13 to fit ~10 beats; builder confirms against `words_for_duration`). Catches both caption fragments and multi-sentence TTS stumbles.
e) **Literal visual match (strengthened).** Existing stop-word token overlap between narration and `story_object`+`action` stays; add: the `story_object` head token(s) and the `action` verb must appear in that beat's image prompt. A prompt that doesn't depict its line is a gap.
f) **Banned vague phrases** in narration or prompt at reveal beats: `impossible truth`, `something moving`, `unspeakable`, `indescribable`, `indescribable horror`, `a presence`, `something in the dark` (builder finalises the list; the test fixture is the old script's beats 12/14).
g) **Panel-budget feasibility.** Expanded panel count via `Shot.panels_list()` must be ≤ `MAX_IMAGE_ATTEMPTS` and ≤ 14 by design (§5.5); multi-panel beats capped (≤2 beats, ≤3 slots each — builder's call within those bounds).

### 5.4 Colour sources removal (`scenes.STYLE`, `STYLE.md`, `anchor_prompt`)

- `scenes.STYLE` (`scenes.py:129-136`): replace the current wording *"No colour at all except one explicitly stated spot-colour prop painted flat"* with: *"No colour at all — pure black ink on warm cream paper with flat light-grey washes only. The video's accent colour is added by the renderer as UI/FX lettering only; it never appears in the artwork."* (Exact wording builder's, properties fixed: B&W only, accent = renderer UI only.)
- `STYLE.md` §9: remove `FLAT PURE RED (#FF0000)` from step 4 and both prompt templates (lines 111, 122); replace with pure B&W wording. (The green-screen reference figures are a prep concern; if templates mention them, keep — they are not sent as colour instructions to final panel prompts. Builder verifies no template feeds a panel prompt directly.)
- `Shot.accent_color` (deprecated field) and `Panel.accent_subject`: no artwork colour may be derived from them; `accent_subject` remains valid only as the speaker-pill/FX trigger in the renderer.
- `scenes.resolve_spot_color` / `ACCENT_COLOR` plumbing to the renderer is unchanged — accent continues to drive header bar, narration-box shadow (`CAPTION_SHADOW_OFFSET`), Katakana SFX fill, speaker pills, end-card bar, particles/magic-circle/beam FX. No other renderer change for colour.

### 5.5 Panel choreography & budget (`orchestrator` panel-cap block, `scenes.default_layout`/`panels_list`, `manga_renderer.render_beat`)

- **Remove tail truncation.** Delete the `panel_cap = round(duration/3)` logic and the "render dashed-empty" path in `orchestrator.py:562-575` and the `None`-frame alignment at `:630-635`. Replacement, in order:
  1. Expand shots → panels (existing `panels_list()` derivation).
  2. If expanded panels > `MAX_IMAGE_ATTEMPTS`: collapse multi-panel beats to single-panel, lowest narrative priority first, logging each collapse, until within budget. **Collapse priority (fixed, builder does not improvise):** panels of shots with role `establish_context` first, then `introduce_subject`, then `evidence`, then `emotional_beat`, then `build_tension`; `deliver_payload`, `resolution`, and `call_to_action` are never collapsed (climax/reveal/finale/twist are protected), and within a role the latest beat collapses first. Never drop a beat; never truncate the tail.
  3. If beats alone exceed budget (e.g. `MAX_IMAGE_ATTEMPTS` set below beat count): reuse existing `reuse_image_refs` folding for *consecutive single-panel* beats only (shared image across beats is a hold, not intra-grid cloning), or fail loudly per §5.6 if still impossible. Builder's call, constrained by: no multi-panel slot may share an image, ever.
- **Choreography allocation (detail 2).** Single-panel beats are the default and must stay crisp: Ken Burns push/drift (existing `motion_type`/camera handling in the renderer) + drifting ambient particles (existing `particles_kind`). Multi-panel layouts are permitted only from the allowlist `intro_montage`, `pip_inset`, `speedline_eye_strip`, `impact_beam_cut` (plus existing `title_hero_split`/`book_spread_finale` for hook/finale respectively if builder shows they fit), only on beats where the plan assigned distinct prompts per slot, capped in §5.3g. `default_layout(role)` mappings that imply multi-panel derivation for ordinary beats (`evidence→sequential_triptych`, `introduce_subject→pip_inset`, insert shot-size ⇒ 2 panels, etc.) are revised so derivation yields 1 panel unless the planner explicitly stored panels/slots for that beat.
- **Renderer no-clone rule.** In `render_beat` (`manga_renderer.py:1188`): remove the `imgs[min(i, len-1)]` fallback. If `len(imgs) < slots`: collapse the layout to a single full-frame panel using the first image (log it) — never repeat an image across slots, never draw a dashed-empty panel in the production path. `_paste_dashed_empty` may remain for tests/previews but must be unreachable from `render_manga` with production args; a beat with zero images raises (§5.6) rather than drawing empty.

### 5.6 Frame isolation + hard pre-render gate (detail 1 + common fix)

**Isolation**
- Per-run frame directory: fresh (non-reuse) generation writes to a new empty directory for the run (recommended: `build/frames/<series_id>-p<part>-<strategy>/`, builder confirms against UI/`verify.py` expectations). Any pre-existing shared `build/frames/` from earlier runs is never read by a fresh run.
- `--reuse-frames` reads only the recorded run directory for that series/part (manifest below), never a directory scan of leftovers.
- **Remove the `.jpg` preference:** `load_frames` (`images.py:216`) drops `extension_rank`; when multiple files map to one index it picks by the run manifest, else newest mtime. Same-index duplicates from other runs cannot occur under per-run dirs, but newest-wins makes the function safe regardless.
- `produce_images` writes `manifest.json` in the run dir: per index — file name, prompt hash, byte size, provider. `load_frames(run_dir, manifest=…)` (signature builder's call, backward-compatible default) ignores files not in the manifest or whose prompt hash mismatches the current plan.

**Pre-render gate (in `orchestrator.run_pipeline`, after images, before `render_manga`)**
1. For every expanded panel index: file exists in the run dir, size ≥ sanity floor (builder sets, e.g. >50 KB), PIL-decodable, portrait dimensions sane, non-blank (luma standard deviation above floor — catches solid-cream failures), and — for multi-panel beats — slot image hashes pairwise distinct.
2. **Retry:** missing/invalid panels get one scoped regeneration round (only those prompts; existing `_fresh_with_retry` budget/reserve semantics preserved). **No holds post-gate (decided, consistent with the fail-loudly exhaustion rule):** `_fill_holds` is not consulted after the gate — a panel that still fails after its retry aborts the run (§5.6.3). Neighbour holds remain only inside `produce_images` long before the gate (existing behaviour for provider failures mid-generation); anything that reaches the gate must be a real, distinct image.
3. **Fail loudly:** any panel still invalid ⇒ raise with beat/panel numbers listed, abort before rendering, do not overwrite a previous `output_short.mp4`. CLI exits non-zero. No dashed-empty output is producible.

### 5.7 VO pacing (detail 4)

- **One sentence, one call, 1.0×:** planner validator §5.3d guarantees a single complete sentence with no `...`; TTS loop keeps one Kokoro call per beat (grouped layouts already join to one sentence — with §5.5 most beats are single-panel, so per-beat calls dominate). Voice speed stays 1.0 (`resolve_voice`/config default; assert in test that no code path scales speed ≠1.0 for narration).
- **Gaps:** `BEAT_GAP = 0.30` s kept (inside the required 0.25–0.35); add a sync assertion between `orchestrator.BEAT_GAP` and `audio_mixer.DEFAULT_GAP_S`.
- **Ambient bed −26 dB:** current bed gain is −18 dB (`audio_mixer.MUSIC_DB = -18.0`, `audio_mixer.py:62`; `music.py` has its own default). Set the effective bed gain to −26 dB relative to narration (the user's "no loud humming drone" requirement) at the single point that governs `mix_final` — builder verifies whether one constant feeds both paths or both defaults must change. Test asserts the gain value in the built ffmpeg graph (and/or measured bed-only RMS), not by listening.
- Timing sanity for the new shape: 10 beats × ~13 words ≈ 50–54 s of voice + 9 × 0.3 s gaps + tail/CTA ≈ within 45–55 s target band and well under `MAX_SECONDS`/`HARD_MAX_SECONDS` guards already in `run_pipeline`.

### 5.8 Plan-only approval gate (explicit user requirement)

- Enhance `--plan-only` so it prints a complete, human-checkable report and exits **before** any image/TTS/render call and without advancing publishing state (`next_part`, published ledger untouched):
  - series title (working title), declared POV, genre, beat count, estimated spoken duration;
  - per beat: beat #, arc slot (Hook/Clue/Reveal/Twist…), narrative role, layout + panel count, narration line (verbatim), place / action / story object;
  - per panel: the full **scrubbed, anchored** image prompt exactly as it would be sent (post-§5.3c), and the running distinct-image count vs `MAX_IMAGE_ATTEMPTS`.
- Implementation: a `format_plan_report(shots, image_prompts, …)` helper (builder: `scenes.py` next to the planner, unit-testable) called from the plan-only path in `orchestrator.py`. The existing `--plan-only` contract used by tests/UI (memory: `ui-interface.md`) must be preserved or compatibly extended — printed report is additive.
- **Fresh-story problem:** the stored 2026-12-10 series is the old 18-shot plan. For verification, the plan-only pass must print a *new* 9–10 beat plan from the rewritten planner, not the stored shots. **Semantics (decided 2026-12-11):** `--plan-only` already ignores the existing series in-memory (`orchestrator.py:347-348`: `parts, index, pinned, total_parts, auto = [], 0, 0, 1, False`) — every plan-only call spins up a fresh story. The new plan is printed, written to **`build/pending_plan.json`** (shots, image prompts, title, declared POV, genre, character signature, layout/panel plan), and exits **without writing `state.json`** — the stored 2026-12-10 series and its publish queue stay byte-identical, so an approved plan cannot corrupt parts/publishing state and an unapproved one leaves no trace in state. Builder must verify the current plan-only path's save behaviour and make the exit truly read-only w.r.t. `state.json`.
- **`--from-plan <path>` (new CLI flag, decided 2026-12-11):** loads `build/pending_plan.json` (or any given path) and runs the pipeline on *that exact* approved plan — same narration lines, same anchored/scrubbed prompts, same POV/title — skipping the planner entirely, so approval cannot drift into a re-rolled story. The plan is re-validated through `_plan_gaps` before any image generation (a hand-edited or stale pending plan with gaps fails loudly, no render). On a successful run the pending plan becomes the part's stored plan (standard `resolve_part` persistence for that part); `--from-plan` combined with `--plan-only` is an error (nothing to approve twice). The loaded plan's genre/character/title are taken from the file, not redrawn.
- Workflow for this task: implement → tests green → run plan-only → print script + panels + prompts to the user → **stop and await approval** → only then generate images/render.

### 5.9 What deliberately does not change

`group_panels`/`GROUPED_LAYOUTS` semantics (single grouping rule across TTS, timeline, renderer); `audio_mixer.build_timeline` shape; provider order in `fresh_image`/`edit_image`; `nears-copy` edit guard (`NEAR_COPY_DIFF`); SFX/foley tables; CTA/end-card behaviour (still subject to the duration guards).

## 6. What is left to the builder

- Exact `shots_for_duration` formula within the §5.1 mapping constraints; `SECONDS_PER_CUT` value/name.
- Final banned-phrase and colour-word lists (must include at minimum: `red, blue, azure, crimson, spot-colour, spot-color, #FF0000`, `night light`); grey-as-wash exception handling.
- POV detector heuristics and their false-positive budget (fixture: the real 18-line script must be flagged; a clean first-person and a clean third-person script must pass).
- Spoken-words window bounds for §5.3d (recommend 5–16) reconciled with `words_for_duration`.
- Multi-panel caps (§5.3g) and which layouts beyond the named four are allowed, given `default_layout` revisions.
- Per-run directory naming, manifest schema, scoped-retry interface for the gate (§5.6), and sanity floors (builder defaults: file ≥50 KB, PIL-decodable, portrait, luma stddev ≥15.0). Holds post-gate: **decided — none** (§5.6.2).
- Ambient-bed gain implementation point (`music.py` vs `mix_final`) to land exactly −26 dB.
- Exact plan-only semantics for printing a fresh plan without corrupting stored series state (§5.8).
- `verify.py` compatibility with the new `load_frames` signature/semantics.

## 7. Tests (TDD; legacy slideshow pins preserved)

- `tests/test_scenes.py`: `shots_for_duration` new mapping (55 s ⇒ 9–10; 30 s ⇒ floor; never 18 at 55 s); `_plan_gaps` POV-mix detection on the real old script fixture; single-sentence/`...` rejection; banned vague phrases; visual-match prompt requirement.
- `tests/test_scenes_layout.py`: prompt contains slot template + POV lock + visual-match rule; `default_layout`/derivation yields single panel for ordinary beats; multi-panel only from allowlist.
- `tests/test_plan_repair.py`: repair loop fixes POV/colour/sentence gaps and discards non-improving repairs (existing semantics) with the new gap types.
- `tests/test_style_rebuild.py`: `SECONDS_PER_CUT` range updated; `shots_for_duration(55)` ∈ {9,10}; `STYLE` contains no spot-colour-subject/`FLAT PURE RED` wording; colour scrub in `anchor_prompt` (feeeds: a prompt with "cold blue night light" + "painted FLAT PURE RED" comes out colour-free but keeps place/object/action); `_plan_gaps` flags colour words.
- `tests/test_orchestrator.py`: no tail truncation (26-panel input collapses multi-panel beats, climax panels generated, zero dashed-empty); pre-render gate retries then raises listing beats; gate rejects blank/tiny/wrong-dir frames; plan-only prints report and calls no image provider; `BEAT_GAP` ∈ [0.25, 0.35].
- `tests/test_images.py`: `load_frames` newest/manifest wins, no `.jpg` preference (update lines ~390-405 expectations); per-run isolation (stale sibling dir ignored); manifest prompt-hash mismatch ignored.
- `tests/test_manga_renderer.py`: multi-slot beat with fewer images collapses to single frame (no clone, no dashed-empty); distinct-slot images render per slot; single-panel beat still gets Ken Burns/particles path.
- `tests/test_audio_mixer.py` / `tests/test_music.py`: bed gain = −26 dB in graph; gap constant sync.
- Full suite green, with legacy tests still pinning the slideshow renderer per memory note.

## 8. Risks

- **Planner non-compliance:** free OpenRouter models may ignore the slot template; mitigated by repair rounds + validators + rewritten template fallback (§3). **Decided (2026-12-11): if repairs exhaust with gaps remaining, fail loudly — no render, no silent best-effort ship.** The deterministic colour scrub (§5.3c) and pre-render gate (§5.6) remain as preventive nets, but they do not convert a failing plan into a renderable one: a plan renders only when `_plan_gaps` re-validation is clean.
- **Validator false positives** blocking good plans (POV detector on "her mother"): mitigated by fixtures and by the repair loop's gap-count comparison (a repair that does not shrink the gap count is discarded). After both repair rounds exhaust, **any** remaining §5.3 gap fails loudly with no render — POV, arc, single-sentence VO, vague reveal, visual-match, panel-budget, or colour (matching the §5.3 exhaustion rule exactly; there is no advisory tier).
- **Lower `MAX_IMAGE_ATTEMPTS` in user config** shrinking choreography: collapse order (§5.5) protects climax; gate fails loudly rather than blanking.
- **Per-run dirs vs `--reuse-frames`/UI expectations:** builder must check `ui-interface` flows and `verify.py` before choosing directory naming.
