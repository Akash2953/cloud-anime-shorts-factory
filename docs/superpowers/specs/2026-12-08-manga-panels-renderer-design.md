# Manga Panels Renderer — Design (approved 2026-12-08)

## Intent

Upgrade the automated anime-shorts pipeline from a basic FFmpeg Ken Burns slideshow into a
high-retention 9:16 (1080x1920) vertical **Manga Panels Short** (lemo-opuscar Style No. 57,
`styles/manga-panels`), keeping the existing image generators, Kokoro TTS, and upload automation
intact. The panel grammar (ink-in slams, slanted gutters, the 間 quiet beat, the 1→2→4 climax
burst, focus lines, SFX lettering, narration boxes) is adapted from the library's JavaScript
engine into a Python PIL/NumPy compositor.

## Goals

- Visual change every 1.5–2.5 s; zero static frames.
- Native manga moves: cold-open slam triptych (0.15/0.50/0.85 s, `ease_out_back` overshoot),
  multi-panel/slanted-gutter pages, eye-strip detail inserts, one intentional 0.8–1.2 s quiet
  beat (間) before the twist, climax burst split + radial focus lines (集中線, 12 fps) + camera
  shake + white-outlined SFX, narration boxes synced phrase-by-phrase.
- Print feel: paper `#F6F2E9`, ink `#121216`, 6–8 px borders, hard shadows, per-story accent
  color (default `#2563EB`), procedural paper grain. Full-color default; `--bw-screentone`
  converts midtones to 45° halftone + single spot color.
- Audio: inter-sentence silence trimmed to 0.10–0.15 s (quiet beat exempt), exact per-scene
  timestamps, synthesized foley (panel-slam thuds, paper swishes, heartbeat/chime, sub-bass
  hit/riser) at cut timestamps, sidechain-ducked music, 44.1 kHz stereo AAC 192k.
- Story prompt: in-medias-res openings, banned slow openers, escalating tension every 8–10 s,
  payoff/twist in the final 3 s looping to the opening; per-scene `layout` (`cold_open`,
  `split_slant`, `triptych`, `eye_insert`, `quiet_ma`, `climax_burst`, `finale`), `sfx_text`,
  `accent_color`.
- Verification: end-to-end render via existing entrypoints, 5 preview keyframe PNGs, ffprobe
  (1080x1920, H.264 + stereo AAC, matching durations).

## Non-goals

- No changes to image providers, TTS voice, upload/publish, state machine, or the daily
  quota/ledger logic.
- No new external services or spend.

## Anti-goals

- Breaking `--render-only`, `--reuse-frames`, `--plan-only`, `--part`, or CI.
- Speeding up or time-scaling the narrator (existing hard rule, kept).
- Text outside the Shorts safe zone (lower half: y ≤ 1500, x ≤ 900 for UI).

## Constraints

- Windows CI host; ffmpeg/ffprobe on PATH; PIL, NumPy, scipy available (scipy added to
  requirements).
- Kokoro output is 24 kHz mono; final mix is 44.1 kHz stereo.
- Existing `Shot` dataclass and `state.json` schema must keep round-tripping; new fields are
  additive with defaults.

## Approaches considered

1. **Rewrite `render.py` in place** — rejected: destroys the working fallback path; a bad manga
   render would take the daily upload with it.
2. **MPL-style `moviepy`/`vidpy` composition** — rejected: heavyweight dependency, no
   frame-accurate pipe control, slow on CI.
3. **Sibling modules behind a config switch (chosen)** — new `manga_renderer.py` +
   `audio_mixer.py`, `RENDERER` config (`manga` default, `slideshow` legacy fallback). The
   orchestrator calls `audio_mixer` to build the timed track, then the selected renderer.
   Legacy behavior remains one env var away.

## Decisions made in conversation

- Color default, B&W screentone behind `--bw-screentone`/`MANGA_BW=true` (spec's call; the
  library's true-B&W essence stays available as the flag).
- 24 fps (matches existing render fps).
- Foley synthesized in NumPy (no sample packs, no licensing).

## What's left to the builder

- Exact easing curves, particle systems, and halftone cell sizes (follow the STYLE.md numbers:
  cell 6–9 px, coverage cap 62%, boiling 8–12 Hz, letter slam 1.6–1.9×→1×).
- Narration-box wrapping algorithm (measure with PIL `font.getbbox`, wrap to ≤ 900 px, safe zone).
- Prompt/prompt-repair additions in `scenes.py` must tolerate models that omit the new fields
  (defaults: `layout` derived from `narrative_role`, accent from palette).

## Verification plan

1. `python tests/test_manga_renderer.py` (new unit tests: timing math, safe-zone bounds,
   narration-box wrapping, halftone conversion).
2. End-to-end: `python orchestrator.py --render-only --reuse-frames` (or sample assets).
3. 5 keyframe PNGs (`hook`, `multi_panel`, `quiet_beat`, `climax_burst`, `finale`) written to
   `build/preview/` and visually inspected.
4. `ffprobe` on `output_short.mp4`: 1080x1920, h264, aac stereo, duration match.
