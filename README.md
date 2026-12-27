# Cloud Anime Shorts Factory — rewrite

Smallest version that does the core job, mapped with graphify from the original
(1,868 nodes / 4,295 edges; god nodes `Shot`, `run_pipeline()`, `produce_images()`,
`render_beat()`, `plan_shorts_detailed()`):

```
Text: Antigravity (helium → hydrogen) → OpenRouter → Agnes → NVIDIA NIM · Images: Antigravity → Agnes (first success wins per stage):
plan_story() JSON title+character+shots · make_images() first character shot = canon, later ones edit it where supported
TTS             → narrate()      local Kokoro (default) or TTS_BACKEND=edge (free Microsoft
                                  Edge neural voices, ~human prosody, Kokoro auto-fallback);
                                  one waveform per shot, silence raises (no hole in the story)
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

The [Kaggle runner](kaggle/README.md) is the intended daily production path. GitHub Actions remains available for explicit manual recovery. Do not enable Kaggle scheduling until an external single-run lock and upload-recovery procedure are in place; the runner retains only the existing local same-day guard.

## Story scorer gate

`story_scorer.py` deterministically scores each plan on HOOK / PACING / BURSTINESS /
SPECIFICITY / PACKAGING (0–100, `overall = 0.6*mean + 0.4*min`). `PLAN_CANDIDATES`
(default 3) plans are scored and the best kept; if `overall < 75` or any dimension
`< 60`, up to 2 repair rounds inject the weakest dimension's detail + fix hint.
Hard gate: `overall < 70` or any dimension `< 55` aborts **before** images/TTS.
`python main.py --plan-only` prints the scorecard with per-beat words/seconds.

## Manga renderer + mandatory mix (default, no fallback)

Only renderer: KOMA ONE-style multi-panel pages at 1080×1920/30fps on warm `#F4F0E6` paper.
Every panel passes `halftone_manga_filter()`: luminance snapped to 1-bit ink `#101012` in a
45° Ben-Day dot screen, saturated red snapped flat to vermilion `#DA291C` (theory titles force
this spot + the mystery `theory` bed; legacy genres keep their presets). Page choreography by
beat progress: hexagonal-iris opener with AF-lock brackets + right-leaning hero/margin strip →
progressive build (slam A, B1 + real third panel, mid pair, slanted C) → strip stack +
circular spotlight → 2×2 contact sheet + `speedline_eye_strip` slam → 3×3 burst on the punchlines
→ card-flip cheat into a two-page book spread (spine shading, page numbers,
`つづく TO BE CONTINUED`, shown only in the final ~0.8s after the last line). Every page, finale
included, is stretched from an 8% headroom to a y≈1766 floor (full-bleed safe canvas, no blank
bottom, no `...` boxes). Page grammar is weight-driven (`_beat_weights`): script cues (exclamation,
line length, hook, punch before the spread) rank each beat dominant/supporting/filler — a dominant
middle beat gets one wide row-filling panel + two slivers and a face-tight crop, a filler middle
beat four narrow staggered strips; hook/burst/spread pages stay authored (manga panel size = weight).
One caption system: bold 2–4 word captions on an ink box at y1150–1380 with the punch word in
`#DA291C` (no white stroke, no speech bubbles — they duplicated captions);
short diegetic corner tags (`CLUE // 01`, `r/JUJUTSUSHI`) inside panel top corners only, katakana
SFX stamps (ドンッ/ゴゴゴ/ドクン/バシッ/ギロッ/ピピッ, Latin fallback) on cut timestamps. Tiles never
share image+crop (layout offsets cycle generated images; `crop_zoom` variants bias character
panels to the upper third). Frame-1 flash hook card (planner `hook_card`, 3–5 words) shows
0–1.8s in the safe zone (`y ~154–1440`, right margin ≥230px on 1080×1920). TTS respells names
phonetically from the plan's per-script `tts_pronunciation_map` over a base dictionary
(`Mahito`→`Mah-hee-toh`, `Mechamaru`→`Meh-kah-mah-roo`, `Gege`→`Geh-geh`,
`Sukuna`→`Soo-koo-nah`, …) with a deep mystery narrator voice (`Mystery` → `bm_george` /
Edge `en-GB-RyanNeural`; mature `af_nicole` for female) at Kokoro speed 1.1 with 0.12s pauses —
captions keep normal spelling; the scorer
penalizes essay-outline filler ("Step one:", …). Scripts may cite only canon present in the theory
source (hard grounding rule — the hallucinated Chapter 53 scene is corrected to the Ch.79–80
Binding Vow). Any series: `SUBREDDITS`/`REDDIT_SUBREDDITS`
configures sources and the LLM's structured `visual_subject` locks Beat 1's character panel
(`crop_zoom` defaults `pan_y=-0.35`, upper-third framing). `visual_subject.evidence_visual_spec`
locks the canonical evidence object (e.g. Mahoraga's golden eight-handled dharma wheel) onto every
symbolic panel, with named IP stripped from those prompts.
Audio is never dry VO: theory beats use a D-minor mystery score (low drone, dark pad, sparse
celesta motif with echo, slow heartbeat; legacy moods keep their pads under the 124 BPM grid)
at −19.5dB under speech with envelope sidechain ducking, soft limiter. No beat-change foley.
The scorer penalizes disconnected ≤2-word filler beats and clean-text issues (duplicate
words, triple letters, proper names spelled two ways e.g. Shiibuya/Shibuya).

## Theory swipe spec

`THEORY_SPEC.md` is injected into every plan prompt (once). `reddit_theories.py` fetches
r/Jujutsushi (top.json, proper UA), filters high-upvote lore theories (no memes/fanart/
shipping/tier-lists/what-ifs), dedupes by id and normalized topic key across
`data/used_theories.json` + `state.json` titles (marked used only after a successful render),
never repeats a topic, and falls back to a 24-topic curated JJK bank when Reddit is unreachable —
so CI never blocks on Reddit. The selected theory is injected into every candidate/repair prompt
(`REDDIT_THEORY_FETCH=0` disables; prod `load_config()` defaults it on). First 10 uploads are
Jujutsu Kaisen canon-contradiction theories (40–45s, 95–115 words, 5-beat structure, one of
three title patterns <60 chars). Hybrid visuals: panel 1 = original stylized character
illustration (`character=true`), panels 2+ = symbolic evidence (`character=false`); named
characters, faces, screenshots and scans are stripped from every image prompt by `parse_plan`.
Dry-run locally without keys/upload: `python3 tools/dry_run_theory.py` (add `--full` for
1080×1920@30) — renders a synthetic theory Short and extracts 8 keyframes to `dry_run/`.

## Research tools (vendored, manual — not in CI)

From `Jakeschincariol/youtube-agent-skill` (MIT, see `tools/LICENSE-mit.txt`):
`tools/swipe.py` ranks niche videos by multiple over their own channel's median
(feed it a collected JSON; outliers + their hook formulas refresh the planner's
story seeds), and `tools/retention.py` reads a YouTube Studio retention CSV export
(download: Analytics → engagement → audience retention → download) and names the
hook leak / cliffs / slide. The scorer also uses upstream's `hooks.json` formulas
(classifies the opening beats; no match = summary, not a hook), its `hookscore.py`
5-property panel (advisory note in HOOK; verdict <40 costs 10), and its title-lint
checks (≤60 desktop / ≤40 mobile truncation, vague words, no number/name,
front-loaded subject, hook-card/title word overlap). Upload text is yt-seo shaped
(`build_upload_text()`: 2-line snippet description + 5-6 hashtags, 12-tag disambiguation list).

`tools/research.py` is the combined competitor-research stage: yt-dlp channel
collection → swipe ranking (≥4 videos/channel median rule) → download top outliers
→ [JuneYaooo/rea-video](https://github.com/JuneYaooo/rea-video) `decompose`
dissection → compact timing/style seeds in `data/research_seeds.json`, injected
into every plan prompt by `plan_story()` (refresh weekly, not per-render).
Optional deps stay out of `requirements.txt`: `pip install yt-dlp` and
`rea-video[ocr]` (+ `GEMINI_API_KEY` for `--vlm`, or run `rea-video review`
with a vision agent). Cookies are **not** needed for public videos; pass
`--cookies FILE` / `--cookies-from-browser chrome` (or `$YTDLP_COOKIES`) only if
yt-dlp hits bot/age-gate blocks — never commit a cookies file. Downloads/dissection
outputs live in gitignored `data/research/` and are analysis-only, never reused
as footage. Run: `python3 tools/research.py --channels data/channels.json --top 3`.

## Deleted on purpose (ponytail ultra)

Multi-part arcs spanning days, Cloudflare/Workers AI and direct-Gemini endpoints
(text: Antigravity -> OpenRouter -> Agnes -> NVIDIA NIM; images: Antigravity -> Agnes — OpenRouter has no free image models),
plan-repair loops, panel/layout expansion, foley/music/CTA/thumbnail stages, word-synced
(faster-whisper) captions, spot-colour/genre/voice-per-genre matrices, frame-gate near-copy
detection, resumable-upload 308 handling, the 580-test suite, and 22 of the 23 original modules.
Restored only if a shipped short proves the absence hurts: e.g. hook quality → add one
validation line to `parse_plan`; duplicate frames → add a hash check in `make_images`.
