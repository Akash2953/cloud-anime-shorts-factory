# Manga Panels — Hand Digest (from STYLE.md + DEMO.md)

> Distilled from the LemoLab "Manga Panels" template style docs (STYLE.md = the
> style grammar, DEMO.md = the worked example film *KOMA ONE*, 48.0s).
> One line: **a black-and-white Japanese manga page that moves — G-pen ink,
> paper, one spot colour, panels cutting on the beat, lettering drawn not typed.**

---

## 1. Essence (what it is / is not)

Three things make it read as a printed manga page, not an illustration:
1. **Only ink and paper.** Every grey is dots or lines (screentone/hatching), never a continuous grey or gradient.
2. **The panel is the unit of time.** A new panel inking in *is* the cut; panels open in reading order (right→left, top→bottom) on the beat.
3. **Lettering is drawn, not typed.** SFX are big, rotated, outlined, "boiling"; narration lives in boxes, speech in balloons.

Not: American comic (no CMYK/process colour), not pencil sketch (lines inked, crisp, tapered), not a greyscale photo filter (no smooth greys). Borrow page grammar only — never a specific work's characters/layouts/signature shots.

## 2. Materials & Palette

| Token | Value | Use |
|---|---|---|
| PAPER | `#F4F0E6` warm cream (never pure white) | page, gutters, rims, white-out light |
| INK | `#141418` | line, solid blacks, every dot |
| ACC (spot) | per-story, seeded: azure `#2563EB` / crimson `#DC2626` / amber `#D97706` / vermilion `#F03C1E` | **graphics only** |

- Paper grain: procedural, ~2–3% over every frame (10% reads as static).
- **Spot colour is graphics-only**: divider bars, chapter/end-card borders, particles, vector FX, SFX fill, caption shadows. Never a filter/duotone over the artwork, never painted onto clothes/props in generated art (one exception allowed in principle: the single hero subject's one item may carry it in the *demo camera's* design — in our pipeline keep artwork pure B&W regardless).
- Light is drawn by *removing* tone (white-out wedges, white stars w/ ink edge), never by adding grey. Only permitted gradient: book-spine shading strip on a finale layout (alpha ≤ 0.18).
- **No global halftone/dither pass** (superseded in STYLE §2): generated art is asked for clean ink + flat light-grey washes; a fine screen turned linework to mud. If flat, revisit only a *very coarse* screen (cell 8+).
- Panel border: **4px solid ink** at 1080p, mitred corners, gutters 18–40px, ≥1 edge slanted 1–6° on most panels. Dashed border = empty panel yet to be filled.

## 3. Page Grammar & Layouts

- Panel = cut, one per beat. Reading order right→left, top→bottom.
- A film needs **layout variety per beat** — never the same panel 12×:
  `intro_montage` (stacked panels on beat 1) · hero full-bleed panel · `speedline_eye_strip` (wide strip + radiating focus lines) · `impact_beam_cut` (diagonal beams at climax) · `pip_inset` **at most once/video, only with a different close-up image** · clean closing beat.
- Native moves menu (use what the story needs, STYLE §8): panel-split burst (1→2→4→8→16), panels merging into a double-page spread, break-the-frame (出格, figure exits panel), same-composition ×3 (time passing), anticipation triptych (ready→action→close-up), empty dashed panel filled later, quiet panel 間 (one wide panel, bare page, real silence, ≤1 glint), time-stop (tone wipes, lines retract), gutter travel, emotion tone (dot gradient + sparkles), flip book, chapter title page 扉页 (opening), colophon 奥付 (ending), impact frame (2f inverted focus lines) on section cuts.
- Openings: a cover being inked, a single SFX on an empty page, chapter title page, flash hook card.
- Endings: "to be continued" box on last panel, pull-back to whole page/spine, blank panel left for the viewer.

## 4. Type & Lettering (all set in code, never in generated images)

- **Katakana SFX** (Dela Gothic One): spot-colour fill, 3px white outline, per-letter pop 1.15–1.25×→1× over 120ms, 0.03s stagger, ±6° rotation, boiling ±1.5px @12fps, small kana 0.62×. Avoid 「カ」 (reads as 「太」 small) — use ドンッ not カンッ. Pop exactly on the audio cue, clamped in safe margins, never over faces.
- **Narration boxes**: white `#FFFFFF`, 3px ink border, **3px solid spot-colour offset shadow**, ink-in character by character, anchored in safe zones (never over faces/eyes/hero props), above platform UI (`y ≤ 1440` on 1080×1920). Optional time/place pills (solid ink, white uppercase).
- **Shouts**: hand-lettered, 110–190px heavy sans, same slam engine. **Speech balloons**: ellipse + tail to speaker's mouth.
- English films: horizontal boxes/balloons in heavy serif, shouts in heavy sans; katakana SFX unchanged.

## 5. Motion & Camera

- **Panel ink-in**: 0.1s wipe in reading direction; content slammed 40–110px from that direction, settles in 0.22s.
- **Boiling**: speed/focus lines + lettering redraw 8–12×/s with new seed; images stay still. Stopping the boil = freeze event.
- **Shake**: exponentially decaying jitter (τ 0.07s, 6–40px) on hits. Impact frame inverts paper/ink for 1 frame (spot preserved).
- Performance from pose frames, not tweening: new pose = new panel. In-panel life: slide-in, bob, head flicks, sweat drop, tone wipe.
- Camera vocabulary (not a route): pan along reading direction (chasing) · push into a point then impact cut (entering a thought) · glide through gutters panel-to-panel · pull back panel→page (scale reveal) · static frame, panels change around it · slow push on one big panel (held breath) · panel splits along slanted gutter (→ next chapter). **No page-turn transitions.**

## 6. Sound

- Score cut to a beat grid (demo: 160 BPM, 1 beat 0.375s, bars 1.5s; all timings derived from `beats.json`). For narration-led films: quieter cue ducked under voice.
- Foley: ink-brush noise before every panel ink-in (starts 0.08–0.1s early), paper rustle on camera travels, clicks/impacts, metallic "kiin" glints, heartbeats, footsteps, splash… varied per event — never the same whoosh spammed.
- Techniques: hero subject's own sound as percussion; one **real silence 0.5–1s** after the biggest hit (quiet panel, no lettering); one freeze-beat before the drop.

## 7. Images (generation pipeline, STYLE §9)

1. **References first**: character (half-body, defining pose, holding prop) + prop alone (hero view). Lock features; repeat them verbatim in every prompt.
2. Every further image uses the character reference (full-body too if legs matter) + prop reference when the prop appears; prefer new poses/framing over reusing one drawing (45s film ≈ 12–16 drawings).
3. Figures/props on flat pure green `#00FF00`; full-frame panel art fills edge-to-edge. Artwork = pure B&W ink on warm cream, flat light-grey washes, **no colour in artwork, no lettering/borders/watermarks in images** (all lettering in code).
4. Style suffix (use verbatim):
   > black-and-white Japanese seinen/shonen manga page art, inked by hand with a G-pen nib: crisp confident lines that taper at both ends, thick outer contour and thin inner detail lines, solid spot blacks in hair and deep shadows, fine parallel hatching for form. Midtone shading is drawn as FLAT LIGHT-GREY areas — no gradients, no airbrush, no painterly rendering, no colour whatsoever in the artwork: pure black ink, warm cream paper and flat light-grey washes only. Absolutely no text, no letters, no sound effects, no speech bubbles, no panel borders, no signature, no watermark. Original character.
5. Consistency gate: reject any image where colour leaks into clothes/skin/background; check prop parts in fixed positions at display size.

## 8. Demo Reference (KOMA ONE, 48.0s — structure only, never reuse story/shots)

- Shape: one second told 11 ways; lyric register escalates narration → shouts → balloons.
- Intro 0–6s: shutter iris hook @0.15s → 4 panels slam 1/beat → chapter title page → slanted-gutter split.
- Verse 6–18s: chase (light runs, she runs, hand breaks frame) → same crowd ×3 blurring to her alone → ready/raise/eye triptych → empty dashed panel filled.
- Pre-chorus 18–24s: time-stop, focus bracket locks, heartbeat panel, パシャッ → 0.75s silence on quiet panel 間.
- Chorus 24–43.5s: **burst split 1→2→4→8→16→30** (signature) → merge to spread + freeze → gutter travel over 9 numbered panels → emotion-tone smile → flip book → lens aimed at viewer, corner brackets, balloons.
- End 42–48s: last spread + colophon end card. Music: synthesized score, shutter-as-percussion.

## 9. Pitfalls (STYLE §11, condensed)

Grey creep (alpha/gradients — fade by wiping, not alpha) · dots mush at small size (screen at display size) · accent leaking into artwork · lettering counters filling (paper stroke ≥0.27× size) · SFX vs lyrics fighting for a corner · text blurring inside camera transforms (set in screen space) · a panel holding still >1 beat with no in-panel action · page-turn transitions.

## 10. Blank Template — new film brief

```
TITLE:            ______________________
SPOT COLOR:       [ azure #2563EB | crimson #DC2626 | amber #D97706 | vermilion #F03C1E | custom ______ ]
HERO SUBJECT:     ______________________  (the one thing spot may speak for)
CHARACTER:        ______________________  (silhouette-defining features, repeated verbatim)
PROP:             ______________________  (parts list; original design, no brand/logo/letters)
ARC (4 parts):    premise ______________ → escalation __________ → revelation __________ → payoff __________
BEATS (timing):   ______________________________________________  (cut grid: bpm ____, offset ____)
LAYOUTS:          intro __________  mid __________  climax __________  ending __________
SFX MOMENTS:      ______________________________________________  (3-4 impact beats, katakana words: __________)
MUSIC:            ______________________  (bpm, key, ducking under voice)
END CARD:         [ to-be-continued box | colophon | pull-back | blank panel ]
IMAGES NEEDED:    character ref ( )  prop ref ( )  poses ( )  close-ups ( )  backgrounds ( )  total ( )
SAFE ZONES:       top flash y230-300 · narration above y1440 · right rail clear ≥230px · margins 36px @1080
```

---
*Source: STYLE.md (155 lines) + DEMO.md (85 lines) from the manga template style (LemoLab demo lineage), preserved on branch `backup/pre-rewrite-main`. This digest is the working summary our pipeline implements (`factory.py` renderer/scorer); STYLE.md remains the authority on conflicts.*
