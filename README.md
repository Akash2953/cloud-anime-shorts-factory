# Cloud Anime Shorts Factory — rewrite

Smallest version that does the core job, mapped with graphify from the original
(1,868 nodes / 4,295 edges; god nodes `Shot`, `run_pipeline()`, `produce_images()`,
`render_beat()`, `plan_shorts_detailed()`):

```
GEMINI_API_KEY  → plan_story()   JSON: title + character + N shots {narration, image_prompt, character}
AGNES_API_KEY   → make_images()  first character shot = canon, later ones edit it; rest fresh
Kokoro (local)  → narrate()      one waveform per shot, silence raises (no hole in the story)
Pillow+ffmpeg   → render_video() Ken Burns, burned-in caption, 1080x1920/24fps + AAC → output_short.mp4
YouTube API     → upload_video() resumable init + single PUT (skipped with --render-only)
state.json      → same-day guard only: refuses a second publish the same day
```

## Run

```bash
pip install -r requirements.txt   # + ffmpeg on PATH, DejaVu font recommended
cp .env.example .env              # fill GEMINI_API_KEY, AGNES_API_KEY (+ YouTube keys to publish)
python main.py --render-only      # writes output_short.mp4, uploads nothing
python main.py                    # renders, uploads, records state.json
python -m pytest -q               # offline smoke (fake providers, real ffmpeg render)
python audio-download.py 2>/dev/null || python -c "from factory import _ensure_kokoro; _ensure_kokoro('af_heart')"
```

## Deleted on purpose (ponytail ultra)

Multi-part arcs spanning days, provider fallback chains (Antigravity/OpenRouter/Workers AI),
plan-repair loops, panel/layout expansion, foley/music/CTA/thumbnail stages, word-synced
(faster-whisper) captions, spot-colour/genre/voice-per-genre matrices, frame-gate near-copy
detection, resumable-upload 308 handling, the 580-test suite, and 22 of the 23 original modules.
Restored only if a shipped short proves the absence hurts: e.g. hook quality → add one
validation line to `parse_plan`; duplicate frames → add a hash check in `make_images`.
