# Manga Panels Renderer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the FFmpeg slideshow with a 9:16 manga-panels compositor (PIL/NumPy → FFmpeg pipe) with tightened audio pacing, synthesized foley, and a retention-tuned story prompt, keeping image/TTS/upload automation intact.

**Architecture:** Two new sibling modules — `manga_renderer.py` (visual) and `audio_mixer.py` (timing/foley/mix) — selected by a `RENDERER` config switch with the legacy slideshow path as fallback. `scenes.py` gains `layout`/`sfx_text`/`accent_color` per shot (additive, defaulted). The orchestrator's beat assembly moves to `audio_mixer` and calls the selected renderer.

**Tech Stack:** Python 3.11+, Pillow, NumPy, scipy, ffmpeg/ffprobe subprocess, ProcessPoolExecutor.

**Spec:** `docs/superpowers/specs/2026-12-08-manga-panels-renderer-design.md`

## Global Constraints

- Output 1080x1920, 24 fps, libx264, yuv420p, `-movflags +faststart`.
- Colors: paper `#F6F2E9`, ink `#121216`, default accent `#2563EB`, spot color from per-story `accent_color`.
- Shorts safe zone for text/UI: lower half `y <= 1500`, `x <= 900`.
- Silence between TTS sentences trimmed to 0.10–0.15 s; the single intentional quiet beat holds 0.8–1.2 s.
- Final audio: 44.1 kHz stereo AAC 192k, sidechain-ducked music, −14 LUFS.
- Narration is never time-scaled (existing hard rule).
- New `Shot` fields are additive with defaults; `state.json` round-trips old and new.
- No page-turn transitions; cuts are panel ink-ins or impact frames.
- Foley synthesized in NumPy, no sample packs.

## Review Focus

- A scene whose TTS line returns much shorter/longer than its planned `seconds` — durations must follow the audio, never the plan. Pinned by Task 2's tests.
- An image whose aspect is wider than 9:16 (cover-crop must not distort; letterbox with paper, not black). Pinned by Task 3's `test_cover_crop_preserves_aspect`.
- A narration phrase longer than the box width budget — wrap, shrink font, then split; never clip. Pinned by Task 4's `test_long_phrase_never_clips`.
- A plan where the LLM omits `layout`/`sfx_text`/`accent_color` — defaults derived from `narrative_role`/palette. Pinned by Task 1's `test_shot_defaults_without_new_fields`.
- A render where one beat's frame count disagrees with the audio track length — the renderer must emit exactly `ceil(duration*fps)` frames per beat or the A/V desyncs. Pinned by Task 5's `test_frame_count_matches_timeline`.

---

### Task 1: Shot schema + prompt additions

**Files:**
- Modify: `scenes.py` (Shot dataclass ~line 358, `PLAN_SYSTEM_PROMPT_DETAILED` ~line 235, `parse_detailed_response` ~line 709)
- Test: `tests/test_scenes_layout.py`

**Interfaces:**
- Consumes: existing `Shot`, `parse_detailed_response`.
- Produces: `Shot.layout: str` (one of `cold_open`, `split_slant`, `triptych`, `eye_insert`, `quiet_ma`, `climax_burst`, `finale`, `panel`), `Shot.sfx_text: str`, `Shot.accent_color: str` (hex or ""), helpers `LAYOUTS`, `default_layout(role: str) -> str`, `next_accent(seed: str) -> str`. `Shot.from_dict`/`as_dict` round-trip the new fields.

- [ ] **Step 1: Write failing tests** — round-trip a Shot with the new fields; `default_layout`: `establish_context→cold_open`, `emotional_beat→quiet_ma`, `deliver_payload→climax_burst`, `resolution→finale`, `call_to_action→finale`, else `panel`. Parsing a detailed block with `- Layout: split_slant` / `- SFX text: ドンッ` / `- Accent color: #E0405A` picks them up; a block without them gets defaults, no crash.
- [ ] **Step 2: Run to verify failure** — `python -m pytest tests/test_scenes_layout.py -v` → FAIL (no `layout` attr).
- [ ] **Step 3: Implement** — add the three fields to `Shot` (defaults `panel`, `""`, `""`), extend `from_dict`/`as_dict`, add `LAYOUTS`, `default_layout`, `next_accent` (deterministic pick from a 12-hex palette seeded by story id), extend the detailed prompt's per-shot block with `Layout`/`SFX text`/`Accent color` lines and the retention rules (in-medias-res hook in the first 2.5 s, escalating tension every 8–10 s, payoff looping to the opening line in the final 3 s), extend `parse_detailed_response` to read the three lines, and add them to `_SHOT_FIELDS` so repair rounds catch omissions.
- [ ] **Step 4: Run to verify pass** — `python -m pytest tests/test_scenes_layout.py tests/test_scenes.py -v` → PASS.
- [ ] **Step 5: Commit** — `git add scenes.py tests/test_scenes_layout.py && git commit -m "feat: per-scene layout, sfx_text and accent_color in the story schema"`

### Task 2: audio_mixer — tightened pacing, timestamps, foley

**Files:**
- Create: `audio_mixer.py`
- Modify: `requirements.txt` (add `scipy`)
- Test: `tests/test_audio_mixer.py`

**Interfaces:**
- Consumes: `audio.SAMPLE_RATE` (24000), `Shot` (`.speech`, `.seconds`, `.layout`), beat `np.ndarray` segments.
- Produces:
  - `build_timeline(shots: list[Shot], voiced: list[np.ndarray], *, gap_s: float = 0.12, tail_s: float = 0.6, quiet_hold: float = 1.0) -> Timeline` where `Timeline` is a dataclass: `track: np.ndarray`, `beats: list[Beat]` with `Beat(start_s, end_s, shot_index, is_quiet)`, `total_s: float`.
  - `foley(timeline: Timeline, *, sfx_events: list[tuple[float, str]]) -> np.ndarray` (24 kHz mono; events at exact timestamps: `panel_slam`, `paper_swish`, `heartbeat`, `sub_hit`, `riser`).
  - `mix_final(voice: np.ndarray, foley: np.ndarray, music_path: Path | None, total_s: float) -> str` returning an ffmpeg filtergraph string that mixes, ducks via `sidechaincompress`, resamples 44100 stereo, `loudnorm I=-14:TP=-1.5`, label `[aout]`.

- [ ] **Step 1: Write failing tests** — `build_timeline` with 3 voiced beats: gap between beats is 0.10–0.15 s; a `quiet_ma` beat holds 0.8–1.2 s of silence; `total_s` equals sum of beat lengths; beat start/end are sample-accurate at 24 kHz. `foley`: output length equals track length; a `panel_slam` at t=0.50 lands energy in [0.50, 0.60]; each event type is non-silent. `mix_final`: graph string contains `sidechaincompress`, `44100`, `loudnorm=I=-14`, `[aout]`.
- [ ] **Step 2: Verify failure** — `python -m pytest tests/test_audio_mixer.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** — `build_timeline` places each voiced beat at the previous end + trimmed gap; silent beats get their planned `seconds` (quiet_ma clamped 0.8–1.2), one `tail_s` pad. Foley: thud = 60 Hz damped sine + noise transient; swish = band-passed noise sweep (scipy `butter`/`sosfilt`); heartbeat = two low thumps 0.18 s apart; sub_hit = 40 Hz sine decay 0.8 s; riser = 200→2000 Hz sweep 1.5 s. `mix_final` builds the graph (voice+foley pre-summed mono → aresample 44100, pan stereo, music aloop/duck as in `music.mix_graph`, `amix normalize=0`).
- [ ] **Step 4: Verify pass** — `python -m pytest tests/test_audio_mixer.py -v` → PASS.
- [ ] **Step 5: Commit** — `git add audio_mixer.py requirements.txt tests/test_audio_mixer.py && git commit -m "feat: audio mixer with tight gaps, scene timestamps and synthesized foley"`

### Task 3: manga_renderer core — canvas, panels, Ken Burns, pipe

**Files:**
- Create: `manga_renderer.py`
- Test: `tests/test_manga_renderer.py`

**Interfaces:**
- Consumes: `Timeline`/`Beat` from Task 2, `Shot.layout` from Task 1, frame image paths.
- Produces:
  - `render_manga(shots, frames, timeline: Timeline, audio_path: Path, output_path: Path, *, fps: int = 24, accent: str = "#2563EB", bw_screentone: bool = False, workers: int = 4, preview_dir: Path | None = None) -> bool`
  - Internal but tested: `paper_canvas(w, h, seed) -> np.ndarray`, `cover_crop(img: Image, w, h, focus=(0.5,0.5)) -> Image`, `paste_polygon_panel(canvas, img, quad, border=7)`, `halftone(img: Image, cell=7, angle=45, accent="#F03C1E") -> Image`, `ease_out_back(t)`, `focus_lines(overlay, center, seed)`.
- [ ] **Step 1: Write failing tests** — `ease_out_back(0)=0`, `ease_out_back(1)=1`, overshoot mid-curve >1. `cover_crop` on a 2000x1000 image into 1080x1920 returns exactly 1080x1920, content not distorted. `paste_polygon_panel` leaves 6–8 px ink border along the quad and a hard shadow offset. `halftone` output has no smooth grey (quantize; distinct low-sat greys < 3). `paper_canvas` mean ≈ `#F6F2E9` (±8/channel) with grain (std > 0.5). Safe-zone: `narration_box_bounds` returns rect within y≤1500, x≤900.
- [ ] **Step 2: Verify failure** — FAIL.
- [ ] **Step 3: Implement** — PIL for borders/shadows (offset black polygon under panel), NumPy grain (seeded noise ×10%), `cover_crop` with focus point + Ken Burns drift (crop origin lerp 0→max, zoom 1.0–1.12), `paste_polygon_panel` via QUAD transform/mask paste, `halftone` via rotated meshgrid dot grid, focus lines seeded/redrawn 12 fps, ffmpeg pipe via `subprocess.Popen` (rawvideo rgb24, libx264 crf 20, yuv420p, faststart, aac 192k 44100 stereo, graph from Task 2's `mix_final`), frame batches via `ProcessPoolExecutor` (per-beat chunks). Reuse `render._encode`'s verify-and-retry by importing it.
- [ ] **Step 4: Verify pass** — PASS.
- [ ] **Step 5: Commit** — `git add manga_renderer.py tests/test_manga_renderer.py && git commit -m "feat: manga panel compositor core (canvas, panels, halftone, pipe)"`

### Task 4: manga_renderer layouts — moves, narration boxes, previews

**Files:**
- Modify: `manga_renderer.py`
- Test: `tests/test_manga_renderer.py` (extend)

**Interfaces:**
- Consumes: Task 3 internals, Task 1 `Shot.sfx_text`/`accent_color`.
- Produces: `render_beat(beat, shots, frames, t_local, ...) -> np.ndarray` dispatching on `Shot.layout`; `render_narration_box(draw, text, anchor, accent, font_path) -> rect`; `PREVIEW_KEYS = ("hook","multi_panel","quiet_beat","climax_burst","finale")`; preview dump when `preview_dir` set.

- [ ] **Step 1: Write failing tests** — `cold_open` at t_local=0.20 shows ≥2 panels and a frame at 0.15 differs from t=0.30. `climax_burst` after the burst shows 4 sub-panels. `quiet_ma` has no narration box. `render_narration_box("a phrase much longer than the box width budget", ...)` width ≤ 900, no clipped text. `finale` includes the accent left bar. Preview mode writes 5 PNGs.
- [ ] **Step 2: Verify failure** — FAIL on missing functions.
- [ ] **Step 3: Implement** — layout dispatch: `cold_open` = 3–4 cropped panels slamming at 0.15/0.50/0.85 s with `ease_out_back`; `triptych`/`split_slant` = stacked 2/3-panel pages + slanted quads; `eye_insert` = zoomed horizontal strip overlapped; `quiet_ma` = single wide panel, SFX `シーン`/`...` white-outlined (spec overrides the library's no-lettering rule here); `climax_burst` = 1→2→4 white-gutter split on beat, radial focus lines 12 fps, decaying shake (τ 0.07 s, 6–40 px), SFX slam (1.6–1.9×→1×, 0.03–0.09 s stagger, ±10°); `finale` = full-bleed + narration box + accent bar; default `panel` = full-bleed Ken Burns. Narration boxes: white fill, 5 px ink border, hard shadow, 8 px accent bar, phrase-synced to `Beat`, font probe Arial Black → DejaVuSans-Bold, wrap measured via `font.getbbox` ≤ 860, shrink-then-split fallback, anchor y 1180–1500. Particles: seeded petals/embers/dust by accent warmth, 24–60, alpha composite. Preview PNGs at canonical beats named by `PREVIEW_KEYS`.
- [ ] **Step 4: Verify pass** — PASS all.
- [ ] **Step 5: Commit** — `git add manga_renderer.py tests/test_manga_renderer.py && git commit -m "feat: manga native moves, narration boxes and preview keyframes"`

### Task 5: Orchestrator integration + config

**Files:**
- Modify: `config.py` (add `RENDERER`, `MANGA_BW`), `orchestrator.py` (timeline/foley/renderer dispatch, `--bw-screentone` flag), `README.md` (document env vars)
- Test: `tests/test_orchestrator.py` (extend)

**Interfaces:**
- Consumes: Tasks 1–4 products.
- Produces: `resolve_renderer(cfg) -> callable`; `sfx_events_for(timeline, shots) -> list[tuple[float, str]]` (panel_slam at each non-quiet beat start, heartbeat at quiet beat, sub_hit at climax start, riser 1.5 s before climax); `build_timeline` replaces `beat_track` on the manga path.

- [ ] **Step 1: Write failing test** — `resolve_renderer({"RENDERER":"manga"})` returns the manga render function; `RENDERER=slideshow` returns legacy; `sfx_events_for` produces the exact pattern; a frame-count test `test_frame_count_matches_timeline`: for a 2-beat timeline totalling 3.0 s at 24 fps, the renderer plans exactly 72 frames.
- [ ] **Step 2: Verify failure** — FAIL.
- [ ] **Step 3: Implement** — `config.py`: `RENDERER` env (default `manga`), `MANGA_BW` (default false), CLI flag wiring. `orchestrator.py`: manga path uses `build_timeline`, writes narration wav, calls `render_manga` with accent `shots[0].accent_color or next_accent(series_id)` and `bw` flag; slideshow path unchanged (`beat_track` retained); CTA append flow and every early-return preserved.
- [ ] **Step 4: Verify pass** — `python -m pytest tests/test_orchestrator.py tests/test_audio_mixer.py -v` → PASS.
- [ ] **Step 5: Commit** — `git add config.py orchestrator.py README.md tests/test_orchestrator.py && git commit -m "feat: pipeline renders via the manga compositor behind RENDERER switch"`

### Task 6: End-to-end verification build

**Files:**
- Create: `tools/verify_render.py` (ffprobe: 1080x1920, h264, aac stereo, |vdur−adur| < 0.1, fps 24)
- Test: manual run

**Interfaces:**
- Consumes: everything.

- [ ] **Step 1: Run the pipeline** — `python orchestrator.py --render-only --reuse-frames` (needs shot-count frames in `build/frames`; else `tools/sample_frames.py` flat-color placeholders, local verification only). Expected: `output_short.mp4` written.
- [ ] **Step 2: ffprobe verify** — `python tools/verify_render.py output_short.mp4` → all PASS.
- [ ] **Step 3: Inspect previews** — `build/preview/*.png`: 5 files, no clipping, safe-zone compliant (Read them).
- [ ] **Step 4: Full suite** — `python -m pytest tests/ -v` → PASS (no regressions).
- [ ] **Step 5: Commit** — `git add tools/verify_render.py && git commit -m "feat: render verification tool (ffprobe checks)"` plus one commit per fix if needed.
