# SDD ledger — plan: manga-renderer-cleanup
Branch: fix/manga-renderer-cleanup, base e5ded2c, commit bcde1b2
Task 1: complete (tofu fallback removed; TestMangaCleanupRegressions)
Task 2: complete (SFX lower-right/upper-right; face-zone test)
Task 3: complete (triptych focus rows; TestTriptychDistinctCrops)
Task 4: complete (genre_costume; TestGenreCostume)
Task 5: complete (ink_shader default; TestInkShader)
Task 6: complete (beat_total t_local; TestKenBurnsFreeze + call sites)
Full suite: 516 passed, 0 failed (pytest/scipy installed into .venv)
Ruling: shader applied in _render_beat_frames, not render_beat — keeps render_beat tests/previews raw; applied after layout composition so borders/paper unaffected.
Deferred minors: climax 4-panel quadrant crops share one source by design; cold_open/split_slant still single-source. Audio foley/music threading (orchestrator render_manga music_path=None) out of scope.
