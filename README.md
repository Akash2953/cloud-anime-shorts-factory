# Cloud Anime Shorts Factory — rewrite

Smallest version that does the core job, mapped with graphify from the original
(1,868 nodes / 4,295 edges; god nodes `Shot`, `run_pipeline()`, `produce_images()`,
`render_beat()`, `plan_shorts_detailed()`):

```
Text: Antigravity → OpenRouter → Agnes · Images: Antigravity → Agnes (first success wins per stage):
plan_story() JSON title+character+shots · make_images() first character shot = canon, later ones edit it where supported
Kokoro (local)  → narrate()      one waveform per shot, silence raises (no hole in the story)
Pillow+ffmpeg   → render_video() Ken Burns, burned-in caption, 1080x1920/24fps + AAC → output_short.mp4
YouTube API     → upload_video() resumable init + single PUT (skipped with --render-only)
state.json      → same-day guard only: refuses a second publish the same day
```

## Run

```bash
pip install -r requirements.txt   # + ffmpeg on PATH, DejaVu font recommended
cp .env.example .env              # fill ANTIGRAVITY_* / OPENROUTER_API_KEY / AGNES_API_KEY + YouTube keys (CI: repo secrets)
python main.py --plan-only        # plan + local story scorecard only; no images/TTS/upload
python main.py --render-only      # writes output_short.mp4, uploads nothing
python main.py                    # renders, uploads, records state.json
python -m pytest -q               # offline smoke (fake providers, real ffmpeg render)
python audio-download.py 2>/dev/null || python -c "from factory import _ensure_kokoro; _ensure_kokoro('af_heart')"
```

## Story scorer gate

`story_scorer.py` deterministically scores each plan on HOOK / PACING / BURSTINESS /
SPECIFICITY / PACKAGING (0–100, `overall = 0.6*mean + 0.4*min`). `PLAN_CANDIDATES`
(default 3) plans are scored and the best kept; if `overall < 75` or any dimension
`< 60`, up to 2 repair rounds inject the weakest dimension's detail + fix hint.
Hard gate: `overall < 70` or any dimension `< 55` aborts **before** images/TTS.
`python main.py --plan-only` prints the scorecard with per-beat words/seconds.

## Manga renderer + mandatory mix (default, no fallback)

Only renderer: warm `#F4F0E6` paper page, PURE B&W G-pen ink panels (posterized greys,
zero dither, zero spot tint on artwork), full-width panels at 32–40px paper margins with
4px ink borders. The genre spot accent is UI/FX only (flash card, divider bars, particles,
katakana SFX, end-card bar). Layouts vary per beat: intro montage (two panels, second =
next beat's image), hero panel, speedline eye-strip, impact-beam climax, closing beat with
`つづく TO BE CONTINUED` end bar. No pip insets. Katakana SFX (ドンッ/バンッ/ザッ/ピタッ,
Noto CJK if present, Latin fallback) pop on intro/mid/climax beats only.
Frame-1 flash hook card (planner `hook_card`, 3–5 words) shows 0–1.8s in the safe zone
(`y 230–1440`, right margin ≥230px on 1080×1920); narration boxes stay above `y=1440`.
Genre presets: Horror crimson/ash/dark-pulse · Fantasy Azure-or-Gold/embers/piano-strings ·
Sci-Fi cyan/sparks/synth · Mystery amber/rain/noir-bass (deterministic, title-seeded) — 10 presets total: Action, Adventure, Comedy, Drama, Fantasy, Horror, Mystery, Romance, Sci-Fi, Slice of Life, each with its own spot/particles and a (genre × gender) Kokoro voice map.
Audio is never dry VO: synthesized mood bed (with audible midrange storm/pad layers — sub-150Hz-only beds are inaudible on phones) ducked −26dB under speech, varied panel-slam
foley per beat (rotating pitch/amp, no repeating whoosh), extra crash on the climax beat.
Planner writes a tight causal 4-part arc (premise→escalation→revelation→payoff of beat 1);
the scorer penalizes disconnected ≤2-word filler beats and clean-text issues (duplicate
words, triple letters, proper names spelled two ways e.g. Shiibuya/Shibuya).

## Theory swipe spec

`THEORY_SPEC.md` is injected into every plan prompt (once). First 10 uploads are
Jujutsu Kaisen canon-contradiction theories (40–48s, 95–120 words, one of three
title patterns). `parse_plan` rewrites every image prompt to symbolic G-pen ink
plus `#B91C1C` and forces `character=false` so named faces and screenshots cannot
reach the image models.

## Research tools (vendored, manual — not in CI)

From `Jakeschincariol/youtube-agent-skill` (MIT, see `tools/LICENSE-mit.txt`):
`tools/swipe.py` ranks niche videos by multiple over their own channel's median
(feed it a collected JSON; outliers + their hook formulas refresh the planner's
story seeds), and `tools/retention.py` reads a YouTube Studio retention CSV export
(download: Analytics → engagement → audience retention → download) and names the
hook leak / cliffs / slide. The scorer also uses upstream's `hooks.json` formulas
(classifies the opening beats; no match = summary, not a hook) and its title-lint
checks (no number/name, front-loaded subject, hook-card/title word overlap).

## Deleted on purpose (ponytail ultra)

Multi-part arcs spanning days, Cloudflare/Workers AI and direct-Gemini endpoints
(text: Antigravity -> OpenRouter -> Agnes; images: Antigravity -> Agnes — OpenRouter has no free image models),
plan-repair loops, panel/layout expansion, foley/music/CTA/thumbnail stages, word-synced
(faster-whisper) captions, spot-colour/genre/voice-per-genre matrices, frame-gate near-copy
detection, resumable-upload 308 handling, the 580-test suite, and 22 of the 23 original modules.
Restored only if a shipped short proves the absence hurts: e.g. hook quality → add one
validation line to `parse_plan`; duplicate frames → add a hash check in `make_images`.
