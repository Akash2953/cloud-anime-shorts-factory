"""Daily production pipeline: narrated vertical short, one upload per day.

    1. Pick the next narration part (a new multi-part series is created when none is pending)
    2. Render one image per beat  (strategy: edit -> canonical frame + conditioned edits)
    3. Kokoro narration, paced into the accepted duration window
    4. Render: each image held for its own line, Ken Burns, AAC, loudness-normalised
    5. Upload to YouTube as private

Every stage degrades instead of crashing, so an unattended run either publishes or leaves
the queue untouched for tomorrow.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

from audio import (AudioLineError, Narration, cta_voice, join_with_gaps, narrator_voice,
                   write_wav, SAMPLE_RATE)
from config import load_config, Limits
from images import load_frames, produce_images
from publish import exchange_refresh_token, upload_thumbnail, upload_video
from render import render_narration
# manga_renderer and audio_mixer are imported lazily so the slideshow path never pays
# their import cost, and so a missing PIL/NumPy on a minimal CI image doesn't break startup.
# captions is imported lazily inside run_pipeline; an offline or fast-iteration run that doesn't
# have faster-whisper installed shouldn't pay its import cost on startup.
from scenes import (MAX_PARTS, Shot, character_gender, genre_by_name, make_character, next_genre,
                    opening_line, plan_arc, plan_shorts_detailed,
                    reuse_image_refs, shots_for_duration, title_from_line, unique_prompts,
                    _validate_title as validate_title,
                    validate_story_position, words_for_duration)
from state import parse_state, save_state, today_key

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger(__name__)

BEAT_GAP = 0.35      # breath between narration lines
TAIL_HOLD = 0.6      # last frame held after the voice stops
MIN_CUT = 0.8        # shortest a still may be held, so a silent beat cannot flash past


# ---------------------------------------------------------------------------
# Task 5: renderer dispatch helpers
# ---------------------------------------------------------------------------

def resolve_renderer(cfg: dict):
    """Return the render callable selected by cfg["RENDERER"].

    "manga" (default) → manga_renderer.render_manga
    "slideshow"       → render.render_narration (legacy path)
    anything else     → manga (safe fallback, same as the default)
    """
    name = str(cfg.get("RENDERER") or "manga").strip().lower()
    if name == "slideshow":
        return render_narration
    # Lazy import so the manga engine is not loaded when the slideshow path is active.
    from manga_renderer import render_manga
    return render_manga


def sfx_events_for(
    timeline,                   # audio_mixer.Timeline
    shots: list,
) -> list[tuple[float, str]]:
    """Build the foley cue list from the timeline + shot layouts.

    Rules (plan §Task 5):
    - panel_slam  at the start of every non-quiet beat
    - heartbeat   at the start of every quiet beat (layout == "quiet_ma")
    - sub_hit     at the start of every climax_burst beat
    - riser       1.5 s before the start of every climax_burst beat (clamped to 0.0)
    """
    events: list[tuple[float, str]] = []
    for beat in timeline.beats:
        shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
        layout = getattr(shot, "layout", "panel") if shot else "panel"
        t = beat.start_s

        if beat.is_quiet:
            events.append((t, "heartbeat"))
        else:
            events.append((t, "panel_slam"))

        if layout == "climax_burst":
            events.append((t, "sub_hit"))
            events.append((max(0.0, t - 1.5), "riser"))

    return events



def load_state(path: Path) -> dict:
    return parse_state(path.read_text(encoding="utf-8") if path.exists() else None)


def story_title(state: dict) -> str:
    """The story's own name, for the upload title and the thumbnail.

    Older state has no `title` (it was never asked for), so fall back to the first narration
    line rather than to the series id — the id is a date, and a date is not a title.

    A stored title is re-validated on read, not trusted: a series planned before the planner's
    titles were validated carries a sentence fragment, and a stored title outranks every plan
    that comes after it, so one bad part 1 named the whole arc. "The mist clung to Oakhaven's
    rooftops when #3/3" is what that looked like on YouTube.
    """
    series = state.get("series") or {}
    stored = (series.get("title") or "").strip()
    title = validate_title(stored)
    if title:
        return title
    if stored:
        logger.warning("Stored series title unusable (%r); naming the upload from the narration",
                       stored[:60])
    for part in series.get("parts") or []:
        for shot in part or []:
            line = (shot.get("narration") or "").strip()
            if line and line.lower() not in ("none", "silent", ""):
                # Same complete-phrase rule as the planner fallback: a bare word count cut this
                # to "Rain drummed on the tin roof while" once already.
                title = title_from_line(line)
                if title:
                    return title
    return "Untitled Story"


def story_upload_title(state: dict, part: int, total_parts: int) -> str:
    """`<story title> #1/2` for an arc, plain `<story title>` for a one-part story.

    The old title was "Anime Short #1/2 — 2026-11-12": a format label plus the series id, which
    is a date. Neither tells a viewer what the story is, and the date is meaningless to them.
    """
    title = story_title(state)
    if total_parts > 1:
        return f"{title} #{part}/{total_parts}"
    return title


def story_description(shots: list[Shot], part: int, total_parts: int, *, tags=(),
                      music_credit: str = "") -> str:
    """The description the upload carries: part marker, the narration script, then hashtags.

    Two rules, both about the viewer rather than the pipeline. The narration list is what was
    actually spoken, so the description reads as the script instead of a keyword dump — and the
    call to action is not story, so it never appears there. Hashtags close it out because a
    Shorts description is a search surface: YouTube surfaces the first three above the title, so
    `#Shorts` leads and the story's own tags follow.
    """
    lines = [f"# Part {part} of {total_parts}", "", "# Narration:"]
    spoken = (s for s in shots
              if s.speech and s.narrative_role != "call_to_action")
    for i, shot in enumerate(spoken, 1):
        lines.append(f"{i}. {shot.speech}")
    if music_credit:
        lines += ["", music_credit]
    hashtags: list[str] = []
    seen: set[str] = set()
    for tag in ("Shorts", *tags):  # `#Shorts` leads; the tag list already carries "shorts"
        handle = f"#{str(tag).replace(' ', '')}"
        if tag and handle.lower() not in seen:
            seen.add(handle.lower())
            hashtags.append(handle)
    lines += ["", " ".join(hashtags)]
    return "\n".join(lines)[:5000]


def advance_series(state: dict, uploaded_part: int) -> None:
    """The queue only moves after a successful upload, so a failed day retries the same part."""
    series = state.get("series") or {}
    if series.get("parts"):
        series["next_part"] = max(int(series.get("next_part", 0)), uploaded_part)


def published_video(state: dict, part: int) -> str:
    """The video id this part already went out as, or "" when it has not been published."""
    entry = ((state.get("series") or {}).get("published") or {}).get(str(part))
    return entry.get("video_id", "") if isinstance(entry, dict) else str(entry or "")


def record_published(state: dict, part: int, video_id: str, title: str) -> None:
    """Keep an upload ledger next to the queue so a published part cannot be published twice."""
    series = state.setdefault("series", {})
    series.setdefault("published", {})[str(part)] = {"video_id": video_id, "title": title}


def uploads_today(state: dict) -> int:
    """How many shorts state.json says already went out today."""
    entry = (state.get("daily") or {}).get(today_key()) or {}
    return int(entry.get("uploads", 0) or 0)


def quota_spent_today(state: dict, *, part: int | None = None,
                      plan_only: bool = False, render_only: bool = False,
                      force: bool = False) -> bool:
    """True when today's short is already published, so this run must not produce another.

    GitHub's schedule trigger is best-effort: it arrived 6-8 h late every day in Nov 2026 and
    dropped three days outright, which is why the workflow carries a second cron entry. That
    fallback — and a late primary — can land after the day's upload is already done. Checking the
    daily ledger before the first image is paid for turns those into a no-op instead of a second
    upload the channel never wanted; without it a duplicate run still re-rendered a full short
    before the post-upload limit check noticed.

    `--part N`, `--plan-only` and `--render-only` are deliberate manual runs and stay unguarded;
    the published ledger still refuses to publish the same part twice. `force` (the
    FORCE_UPLOAD env var, set only by a manual workflow_dispatch) is the same class of
    deliberate override: it may publish a second short today, but never the same part twice,
    because publish-time checks still consult the ledger.
    """
    if plan_only or render_only or part or force:
        return False
    return uploads_today(state) >= Limits.max_daily_uploads


def resolve_voice(cfg: dict, series: dict, character: str) -> str:
    """The narrator for this story, pinned the first time it is used.

    An arc that shipped before voices were pinned keeps the historical default: changing the
    narrator between part 1 and part 2 sounds like a different channel finished the story.
    """
    stored = str(series.get("voice") or "").strip()
    if stored:
        return stored
    configured = str(cfg.get("KOKORO_VOICE") or "auto")
    if series.get("parts") and configured.strip().lower() == "auto":
        return "af_heart"
    return narrator_voice(character_gender(character), seed=str(series.get("id") or ""),
                          configured=configured)


def upload_privacy(cfg: dict) -> str:
    """Public unless this run explicitly asks for something else.

    The channel publishes hands-off, so the default is public and a missing, empty or misspelled
    value cannot silently publish a short as private where nobody sees it.
    """
    value = str(cfg.get("PUBLISH_PRIVACY") or "public").strip().lower()
    if value not in ("public", "unlisted", "private"):
        logger.warning("Unknown PUBLISH_PRIVACY %r; publishing public", value)
        return "public"
    return value


def resolve_part(cfg: dict, state: dict, *, part: int | None = None,
                 plan_only: bool = False) -> tuple[list[Shot], int, int, dict]:
    """Return (shots, part_number, total_parts, state). Creates or extends the series as needed.

    `part` asks for one specific part without consulting (or advancing) the publish queue — that
    is how a later part gets planned and previewed while an earlier one is still unpublished.
    """
    # plan-only mode ignores the existing series so every call spins up a fresh story.
    if plan_only:
        parts, index, pinned, total_parts, auto = [], 0, 0, 1, False
    else:
        series = state.get("series") or {}
        parts = series.get("parts") or []
        index = (int(part) - 1) if part else int(series.get("next_part", 0))
        requested = cfg.get("SERIES_PARTS") or 1
        auto = isinstance(requested, str) and requested.lower() == "auto"
        pinned = int(series.get("total_parts") or 0)  # an arc in flight keeps the length it began with
        total_parts = pinned or (1 if auto else int(requested))
        if part and index > len(parts):
            raise RuntimeError(f"part {part} needs parts 1..{index} planned first "
                               f"(only {len(parts)} stored)")
        if parts and index >= total_parts:
            logger.info("Series %s complete (%d/%d parts uploaded); starting a new story",
                        series.get("id"), len(parts), total_parts)
            parts, index = [], 0
            pinned = 0
            total_parts = 1 if auto else int(requested)

        if parts and index < len(parts):
            shots = [Shot.from_dict(d) for d in parts[index]]
            if series.get("total_parts") != total_parts:
                # Pin the arc on the first run that uses it: changing SERIES_PARTS mid-arc must not
                # make a part 2 that follows an uploaded "#1/3" call itself "#2 of 5".
                series["total_parts"] = total_parts
            # An in-flight arc keeps the protagonist it opened with, even for state written before
            # a character was pinned: a signature regenerated from the id is stable either way.
            series.setdefault("character", make_character(series.get("id", "arc")))
            state["series"] = series
            logger.info("Continuing series %s — part %d/%d (%d shots)",
                        series.get("id"), index + 1, total_parts, len(shots))
            return shots, index + 1, total_parts, state

    target_seconds = float(cfg.get("PREFERRED_SECONDS")
                           or (cfg["MIN_SECONDS"] + cfg["MAX_SECONDS"]) // 2)
    want = int(cfg.get("SHOTS_PER_PART") or shots_for_duration(target_seconds))
    # Speech is never time-scaled, so the word count IS the runtime. A plan that would read past
    # MAX_SECONDS is asked for again with this ceiling rather than compressed at the microphone:
    # the overhead is the breaths between lines, the tail hold and the CTA beat.
    overhead = BEAT_GAP * (want - 1) + TAIL_HOLD
    cta_seconds = float(cfg.get("CTA_SECONDS") or 0)
    if cta_seconds:
        overhead += cta_seconds + BEAT_GAP
    max_words = words_for_duration(
        max(20.0, float(cfg.get("MAX_SECONDS") or 75) - overhead))
    part_number = index + 1
    # Each arc draws its own protagonist, fixed for the whole arc. A new story (index 0) gets a
    # signature seeded from today's id; an in-flight continuation keeps the one it opened with.
    if index == 0:
        character = make_character(today_key())
    else:
        character = series.setdefault("character", make_character(series.get("id", "arc")))
    # The genre is drawn per story, not per part: an arc stays in the world it opened in, and a
    # new story takes the next genre this cycle has not used. Passing nothing (the old behaviour)
    # left the planner with no world to write in, so every request came back dark fantasy.
    if index == 0:
        genre = next_genre(list(state.get("genres") or []))
        logger.info("Story genre: %s — %s (look: %s)", genre.name, genre.engine, genre.look)
    else:
        genre = genre_by_name(series.get("genre", ""))
        if genre:
            logger.info("Story genre: %s (arc in flight)", genre.name)
    # `SERIES_PARTS=auto`: part 1 of a new story also decides how long the arc is. A series with
    # no pinned length that is already past part 1 (hand-made state) closes here instead.
    decide_arc = bool(auto and not pinned and part_number == 1 and not part)
    if auto and not pinned and not decide_arc:
        total_parts = part_number
    story_so_far = [d.get("narration", "") for earlier in parts for d in earlier]
    if total_parts > 1:
        logger.info("Planning part %d of %d (%d line(s) of story so far)",
                    part_number, total_parts, len(story_so_far))

    plan_result = plan_shorts_detailed(
        theme="", character=character, api_key=cfg.get("OPENROUTER_API_KEY", ""),
        gemini_key=cfg.get("ANTIGRAVITY_API_KEY", ""),
        want=want, target_seconds=target_seconds, max_words=max_words,
        genre=genre,
        part=part_number, total_parts=None if decide_arc else total_parts,
        story_so_far=story_so_far,
        parts_range=(int(cfg.get("PARTS_MIN") or 1), int(cfg.get("PARTS_MAX") or MAX_PARTS)),
    )
    shots, image_prompts, fallback, declared_parts = plan_result[:4]
    # The planner also names the story; that name is the upload title and the thumbnail text.
    # Tolerate a 4-tuple so stubs and older callers keep working.
    plan_title = plan_result[4] if len(plan_result) > 4 else ""
    degraded = fallback
    if decide_arc and not fallback:
        total_parts = declared_parts or 1
        logger.info("Arc length for this story: %d part(s)", total_parts)
    if not shots:
        arc, fallback = plan_arc(
            theme="", parts=1, per_part=want, api_key=cfg.get("OPENROUTER_API_KEY", ""),
            gemini_key=cfg.get("ANTIGRAVITY_API_KEY", ""),
        )
        shots = arc[0] if arc else []
        image_prompts = {}
        degraded = True  # the arc planner never sees the story so far, so it cannot continue one
    if not shots:
        raise RuntimeError("No usable shot plan from any provider")

    for problem in validate_story_position(shots, part_number, total_parts):
        logger.warning("Story position: %s", problem)

    logger.info("Plan: %d shots, roles=%s", len(shots), [s.narrative_role for s in shots])
    for i, shot in enumerate(shots):
        char = ", character" if shot.character else ", no character"
        logger.info("  shot %2d [%s/%s%s]", i + 1, shot.shot_size, shot.narrative_role, char)

    if degraded:
        if part_number > 1:
            logger.warning("Planner fell back to a generic plan for part %d; rendering it but not "
                           "saving it, so the next run re-plans this part instead of continuing "
                           "a story it never read", part_number)
            return shots, part_number, total_parts, state
        logger.warning("Template plan (no provider answered): rendering it but not saving the "
                       "series, so tomorrow retries the real providers")
        return shots, part_number, total_parts, state

    if parts:  # next part of a running series: append, never overwrite the earlier parts
        series["parts"] = parts + [[s.as_dict() for s in shots]]
        series["total_parts"] = total_parts
        state["series"] = series
        logger.info("Series %s: part %d/%d planned (%d parts stored)",
                    series.get("id"), part_number, total_parts, len(series["parts"]))
        return shots, part_number, total_parts, state

    series = {
        "id": today_key(),
        "theme": "",
        # The story's own name, used for the upload title and the thumbnail. Never the date.
        "title": plan_title,
        "character": character,  # this arc's protagonist, so it is not shared across arcs
        "genre": genre.name if genre else "",  # the world this story is told in
        "parts": [[s.as_dict() for s in shots]],
        "total_parts": total_parts,
        "next_part": 0,  # part 1 is pending until an upload actually succeeds
        "strategy": cfg.get("IMAGE_STRATEGY", "edit"),
    }
    state["series"] = series
    if genre:
        state["genres"] = list(state.get("genres") or []) + [genre.name]
    logger.info("New series %s: %d part(s), part 1 of %d planned (%d shots)",
                series["id"], total_parts, total_parts, len(shots))
    return shots, 1, total_parts, state


def beat_track(shots: list[Shot], spoken_segments: list[np.ndarray], *,
               gap: float = BEAT_GAP, tail: float = TAIL_HOLD,
               min_cut: float = MIN_CUT) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    """Lay the spoken lines back onto the full beat list and time the stills to them.

    A beat whose narration is `none` gets its planned `seconds` of silence instead of a spoken
    line, and each still is held for its own line, so the cut cannot truncate the voice.
    Returns (per-beat audio, full track, per-beat hold in seconds).
    """
    spoken = [i for i, shot in enumerate(shots) if shot.speech]
    beats = [np.zeros(int(round(shot.seconds * SAMPLE_RATE)), dtype=np.float32) for shot in shots]
    for i, segment in zip(spoken, spoken_segments):
        beats[i] = segment
    track, _starts = join_with_gaps(beats, gap_seconds=gap)
    track = np.concatenate([track, np.zeros(int(tail * SAMPLE_RATE), dtype=np.float32)])
    holds = [max(len(beat) / SAMPLE_RATE + (tail if i == len(beats) - 1 else gap), min_cut)
             for i, beat in enumerate(beats)]
    return beats, track, holds


def caption_preflight(cfg: dict) -> None:
    """Say up front whether this interpreter can produce subtitles.

    The caption stage degrades instead of aborting, which is right for an unattended run — but a
    silent degrade is how a published short shipped with no subtitles at all. Checking before the
    image quota is spent also names the interpreter that is missing the module, which is the
    difference between "install it" and "the wrong python ran the pipeline".
    """
    if not cfg.get("WORD_CAPTIONS", True):
        return
    from captions import missing_caption_dependencies

    missing = missing_caption_dependencies()
    if not missing:
        return
    hint = "pip install -r requirements.txt, then re-run"
    if "PIL" in missing:
        logger.error("Captions are enabled but Pillow is missing in %s — this short would render "
                     "WITHOUT subtitles. Fix: %s", sys.executable, hint)
    if "faster_whisper" in missing:
        logger.warning("Word-synced captions unavailable (faster_whisper missing in %s); "
                       "subtitles fall back to one line per beat. Fix: %s",
                       sys.executable, hint)


def run_pipeline(*, render_only: bool = False,
                 reuse_frames: bool = False, plan_only: bool = False, part: int | None = None,
                 bw_screentone: bool = False) -> None:
    cfg = load_config()
    antigravity_key = cfg.get("ANTIGRAVITY_API_KEY", "")
    agnes_key = cfg.get("AGNES_API_KEY", "")
    logger.info("Text provider: %s; image provider: %s",
                "antigravity-oauth" if antigravity_key else (
                    "openrouter" if cfg.get("OPENROUTER_API_KEY") else "local template"),
                " -> ".join(filter(None, [
                    "agnes-2k" if agnes_key else "",
                    "antigravity-oauth" if antigravity_key else "",
                    "workers-ai"])))
    caption_preflight(cfg)
    state = load_state(Path("state.json"))
    if quota_spent_today(state, part=part, plan_only=plan_only, render_only=render_only,
                         force=bool(cfg.get("FORCE_UPLOAD", False))):
        logger.info("Today's short is already published (%s: %d/%d upload(s)) — stopping before "
                    "planning, images or render; a duplicated or retried trigger costs nothing",
                    today_key(), uploads_today(state), Limits.max_daily_uploads)
        return
    if cfg.get("FORCE_UPLOAD", False) and uploads_today(state) >= Limits.max_daily_uploads:
        logger.warning("FORCE_UPLOAD is set and today's quota (%s: %d/%d) is already spent — "
                       "this deliberate manual run proceeds anyway and may publish a second "
                       "short today. The published-part ledger still applies.",
                       today_key(), uploads_today(state), Limits.max_daily_uploads)
    fps = 24
    shots, part_num, total_parts, state = resolve_part(cfg, state, part=part, plan_only=plan_only)
    if plan_only:
        Path("state.json").write_text(save_state(state), encoding="utf-8")
        logger.info("Plan-only: wrote %d shot(s), part %d/%d — stopping before images/render/upload",
                    len(shots), part_num, total_parts)
        return
    # A part that is already on YouTube must never be uploaded a second time. This ledger lives in
    # state.json, so it cannot see an upload from an uncommitted run on another machine (that is
    # how "The Glass Storm Keeper #1/3" shipped twice) — but it does stop a run that re-renders a
    # part it has already published.
    if not render_only:
        already = published_video(state, part_num)
        if already:
            logger.error("Part %d/%d is already on YouTube as %s; refusing to publish it again. "
                         "Delete that video and remove series.published[\"%d\"] from state.json "
                         "to re-publish.", part_num, total_parts, already, part_num)
            return
    target_seconds = cfg.get("PREFERRED_SECONDS") or (cfg["MIN_SECONDS"] + cfg["MAX_SECONDS"]) // 2
    strategy = cfg.get("IMAGE_STRATEGY", "edit")
    # The arc's own protagonist. For state written before a character was pinned, regenerate it
    # deterministically from the arc id so an old run still conditions on one consistent face.
    character = ((state.get("series") or {}).get("character")
                 or make_character((state.get("series") or {}).get("id", "arc")))
    series = state.get("series") or {}
    voice = resolve_voice(cfg, series, character)
    if series:
        series["voice"] = voice   # pinned, so part 2 is read by part 1's narrator
        state["series"] = series
    logger.info("Narrator voice: %s (protagonist %s)",
                voice, character_gender(character) or "gender unstated")

    img_dir = Path("build/frames")
    max_image_attempts = int(cfg.get("MAX_IMAGE_ATTEMPTS") or Limits.max_image_attempts_per_day)
    if reuse_frames:
        frames = load_frames(img_dir)
        if len(frames) >= len(shots):
            frames = frames[:len(shots)]
            logger.info("Reused %d existing frames; skipping image generation", len(frames))
        else:
            logger.warning("Only %d existing frames but need %d", len(frames), len(shots))
            frames = []
    else:
        daily_cfg = state.setdefault("daily", {}).setdefault(today_key(), {})
        budget = {"attempts": daily_cfg.get("image_attempts", 0),
                  "max": max_image_attempts}
        try:
            # Use detailed image prompts if available, otherwise fall back to prompt() builder.
            # Duplicate prompts collapse to one render: the frame is held for every beat that
            # references it, so the daily image allowance buys more shots.
            image_prompts_raw = (state.get("series") or {}).get("image_prompts", {})
            shots = reuse_image_refs(shots, int(budget["max"]))
            final_prompts, slots = unique_prompts(shots, image_prompts_raw, character)
            logger.info("Rendering %d image(s) for %d shots", len(final_prompts), len(shots))

            chars = [any(shot.character for shot, slot in zip(shots, slots) if slot == k)
                     for k in range(len(final_prompts))]
            rendered, strategy = produce_images(
                final_prompts, cfa_token=cfg["CFAI_TOKEN"],
                account_id=cfg["CF_ACCOUNT_ID"], img_dir=img_dir,
                strategy=strategy, character_flags=chars, character=character, budget=budget,
                antigravity_key=antigravity_key, agnes_key=agnes_key,
            )
            paired = [(shot, rendered[slot]) for shot, slot in zip(shots, slots)
                      if slot < len(rendered)]
            shots = [shot for shot, _ in paired]
            frames = [frame for _, frame in paired]
        except Exception as exc:
            logger.error("Image production failed (%s); aborting", exc)
            raise
        state.setdefault("daily", {})[today_key()]["image_attempts"] = budget["attempts"]
        Path("state.json").write_text(save_state(state), encoding="utf-8")
        if budget["attempts"] >= max_image_attempts:
            logger.warning("Daily image budget exhausted (%d/%d)",
                           budget["attempts"], max_image_attempts)

    if not frames:
        logger.error("No images produced — aborting, upload counter untouched.")
        return

    if len(frames) != len(shots):
        logger.warning("Frame count %d doesn't match shot count %d; truncating to %d",
                       len(frames), len(shots), min(len(frames), len(shots)))
        shots = shots[:len(frames)]

    # End-of-short call to action: one spoken line over the held final frame. It is appended as a
    # normal beat so it flows through the same timing and caption pipeline, but it is synthesised
    # with a brighter, faster voice — delivered in the storyteller's measured tone it reads as one
    # more story beat and the viewer stops listening. The last frame is reused, which is what
    # makes the picture hold while the narrator speaks.
    cta_seconds = float(cfg.get("CTA_SECONDS") or 0)
    cta_index: int | None = None
    if cta_seconds > 0 and frames:
        from cta import cta_shot
        cta = cta_shot(part_num, total_parts, seconds=cta_seconds)
        shots = shots + [cta]
        frames = frames + [frames[-1]]
        cta_index = len(shots) - 1
        logger.info("CTA beat: %r", cta.speech)

    narration_tts = Narration(voice=voice)
    speech = [shot.speech for shot in shots]

    # The CTA is synthesised first, in its own voice, so the story lines can be paced into
    # whatever time is left. It is never time-scaled: squeezing the ask to fit is what made it
    # sound like another narration line. A CTA that will not voice is dropped rather than
    # failing the short — it is the one beat whose absence costs nothing.
    cta_audio = None
    if cta_index is not None and speech[cta_index]:
        from cta import CTA_SPEED
        ask_voice = cta_voice(voice, configured=str(cfg.get("CTA_VOICE") or "auto"))
        try:
            cta_audio = narration_tts.line(
                speech[cta_index], label="CTA",
                voice=ask_voice,
                speed=float(cfg.get("CTA_SPEED") or CTA_SPEED))
            logger.info("CTA voice=%s speed=%.2f, %.1fs",
                        ask_voice,
                        float(cfg.get("CTA_SPEED") or CTA_SPEED),
                        len(cta_audio) / SAMPLE_RATE)
        except AudioLineError as exc:
            logger.warning("%s — dropping the call to action from this short", exc)
            del shots[cta_index], frames[cta_index], speech[cta_index]
            cta_index = None

    spoken = [i for i, text in enumerate(speech) if text]
    silent_hold = sum(shot.seconds for shot in shots if not shot.speech)
    if len(spoken) < len(shots):
        logger.info("%d of %d beats are silent: held %.1fs without voice",
                    len(shots) - len(spoken), len(shots), silent_hold)
    if not spoken:
        logger.warning("Every beat is silent; the short will render without narration")

    # Only spoken beats are synthesised; the silent ones become their planned hold.
    story_positions = [p for p, i in enumerate(spoken) if i != cta_index]
    story_texts = [speech[spoken[p]] for p in story_positions]
    try:
        # Natural pace, always, in every shot and every part. There is no time-scaling pass: a
        # script that runs long makes the video longer (the stills are held for their own lines),
        # because a sped-up read is not understandable to a viewer whose first language is not
        # English — and that audience is most of a Shorts feed.
        story_audio = [narration_tts.line(t, label=f"beat {spoken[p] + 1}")
                       for p, t in zip(story_positions, story_texts)]
    except AudioLineError as exc:
        # A missing line cannot be patched downstream: abort before spending the render, leave
        # the queue untouched so tomorrow retries the same part.
        logger.error("%s — aborting before render; queue untouched", exc)
        return

    # Rebuild the per-beat segment list in `spoken` order, splicing the CTA back in.
    voiced: list[np.ndarray] = []
    story_iter = iter(story_audio)
    for i in spoken:
        voiced.append(cta_audio if i == cta_index else next(story_iter))
    if len(voiced) != len(spoken):
        logger.error("Narration produced %d segment(s) for %d spoken beat(s); aborting",
                     len(voiced), len(spoken))
        return

    # Renderer engine selection (Task 5). The manga path derives beat timing from the
    # audio directly via build_timeline; the slideshow path keeps the beat_track timing
    # the captions path was built against.
    is_manga = str(cfg.get("RENDERER") or "manga").strip().lower() != "slideshow"
    manga_timeline = None
    if is_manga:
        from audio_mixer import build_timeline
        manga_timeline = build_timeline(shots, voiced)
        beats = manga_timeline.track  # placeholder; durations derived below
        audio = manga_timeline.track
        durations = [b.end_s - b.start_s for b in manga_timeline.beats]
        # Pad to cover any shots build_timeline dropped (should not happen, but be safe).
        if len(durations) < len(shots):
            durations += [max(0.1, s.seconds) for s in shots[len(durations):]]
    else:
        beats, audio, durations = beat_track(shots, voiced)
    if not len(audio):
        logger.error("Narration track is empty; aborting before render")
        return
    total = sum(durations)
    speech_duration = sum(len(b) for b in voiced) / SAMPLE_RATE

    # The runtime is the read, not a target. Warn when it drifts past the planned window (the
    # planner was asked for a smaller word budget and did not meet it), and refuse only when the
    # result would no longer be a Short at all — never by speeding the narrator up.
    hard_max = float(cfg.get("HARD_MAX_SECONDS") or 175)
    if total > hard_max:
        logger.error("Narration runs %.1fs at the natural pace, past the %.0fs hard limit for a "
                     "Short. Refusing to speed up the narrator or upload a non-Short; queue "
                     "untouched — lower the word budget or raise SERIES_PARTS.", total, hard_max)
        return
    if total > float(cfg.get("MAX_SECONDS") or 75):
        logger.warning("Natural read gives %.1fs, past the %.0fs planning ceiling: the video is "
                       "extended rather than compressed",
                       total, float(cfg.get("MAX_SECONDS") or 75))
    logger.info("Narration %.1fs at natural pace (planned %.0fs), video %.1fs, %.1fs per cut",
                speech_duration, target_seconds, total, total / max(1, len(shots)))

    audio_path = Path("build/narration.wav")
    write_wav(audio_path, audio)

    # Background music, mixed at render time so --render-only produces the same audio that
    # ships. One track per part, rotated deterministically; when no licensed tracks are in
    # MUSIC_DIR the synthesized ambient bed stands in, so the ducking and loudness stages run
    # instead of being skipped.
    music_path: Path | None = None
    music_credit: str | None = None
    if cfg.get("MUSIC_ENABLED", True):
        try:
            from music import credit_for, resolve_music
            music_path, is_bed = resolve_music(
                part_num, total, bed_path=Path("build/music_bed.wav"),
                seed=int(cfg.get("MUSIC_SEED") or 0xC001),
            )
            if is_bed:
                logger.info("Music: synthesized ambient bed (no tracks in MUSIC_DIR)")
            else:
                logger.info("Music: %s", music_path.name)
                music_credit = credit_for(music_path)
        except Exception as exc:  # noqa: BLE001 — music must not abort a render
            logger.warning("Music stage failed (%s); rendering without a bed", exc)
            music_path = None

    # Optional word-synced captions: faster-whisper aligns the joined narration -> per-word
    # timestamps -> pack into 1/2/3-word groups -> render one PNG each -> ffmpeg overlay them.
    # If word alignment is unavailable the caption builder falls back to line-level captions
    # timed against the beat holds, so the short still ships with subtitles. Only a total
    # failure of the stage itself (bad font, unwritable dir) drops the overlays.
    overlays: list[tuple[Path, float, float]] | None = None
    if cfg.get("WORD_CAPTIONS", True):
        try:
            from captions import build_caption_overlays, DEFAULT_ACCENT_PALETTE, HOOK_CARD_SECONDS
            nar_text = " ".join(s.speech for s in shots if s.speech).strip()
            cap_dir = Path("build/captions")
            # The CTA is shown as one static centred block with a subscribe button, not as
            # word-synced groups. Its window is the last beat's hold.
            cta_block = None
            if cta_index is not None and speech[cta_index]:
                cta_start = sum(durations[:cta_index])
                cta_block = (speech[cta_index], cta_start, cta_start + durations[cta_index])
            # Per-beat (text, start, end) for the line-level caption fallback.
            caption_segments: list[tuple[str, float, float]] = []
            beat_start = 0.0
            for i, shot in enumerate(shots):
                beat_end = beat_start + durations[i]
                if shot.speech:
                    caption_segments.append((shot.speech, beat_start, beat_end))
                beat_start = beat_end
            # The opening sentence is on screen from the first frame: word-synced captions
            # reach it one word at a time, which is too slow for the swipe decision.
            hook = opening_line(shots)
            overlays = build_caption_overlays(
                audio_path,
                nar_text,
                audio_duration=len(audio) / SAMPLE_RATE,
                out_dir=cap_dir,
                accent_palette=tuple(cfg.get("ACCENT_PALETTE") or DEFAULT_ACCENT_PALETTE),
                font_path=cfg.get("CAPTION_FONT") or None,
                whisper_model=cfg.get("WHISPER_MODEL", "base.en"),
                gap_tight_ms=int(cfg.get("WORD_GAP_MS", 350)),
                cta_block=cta_block,
                hook_card=(hook, 0.0, HOOK_CARD_SECONDS) if hook else None,
                segments=caption_segments,
            )
            logger.info("Captions: %d overlay PNGs prepared", len(overlays))
            if not overlays and nar_text:
                # A narrated short with no captions is a visible defect. Say so loudly rather
                # than shipping it silently.
                logger.error("Captions enabled but no overlays were produced for %d chars of "
                             "narration; the video will have NO subtitles", len(nar_text))
        except Exception as exc:  # noqa: BLE001 — captions must not abort the upload
            logger.warning("Caption generation failed (%s); rendering without subtitles", exc)
            overlays = None

    logger.info("Render: %s engine, %d beats, %.1fs total, audio=narration.wav",
                "manga" if is_manga else "slideshow", len(durations), total)
    video_path = Path("output_short.mp4")
    if is_manga:
        from manga_renderer import render_manga
        from scenes import next_accent
        accent = next(
            (s.accent_color for s in shots if getattr(s, "accent_color", "")),
            next_accent(str(series.get("id") or today_key())),
        )
        ok = render_manga(
            shots, frames, manga_timeline, audio_path, video_path,
            fps=fps, accent=accent,
            bw_screentone=bool(cfg.get("MANGA_BW", False)) or bw_screentone,
            preview_dir=Path("build/preview"),
        )
    else:
        ok = render_narration(frames, durations, audio_path, video_path, fps=fps, overlays=overlays,
                                caption_animation=cfg.get("CAPTION_ANIMATION", "slide"),
                                music_path=music_path)
    if not ok:
        logger.error("Rendering failed; aborting before upload")
        return

    if render_only:
        logger.info("Render-only: wrote %s (%s); frames kept for --reuse-frames",
                     video_path, strategy)
        return

    access_token = exchange_refresh_token(
        cfg["YOUTUBE_CLIENT_ID"], cfg["YOUTUBE_CLIENT_SECRET"], cfg["YOUTUBE_REFRESH_TOKEN"])
    if not access_token:
        logger.error("YouTube token exchange failed; queue untouched, retrying tomorrow")
        return
    title = story_upload_title(state, part_num, total_parts)
    tags = ["anime", "shorts", "storytime", "mystery", "lantern",
            "rainy city", "vertical video"]
    description = story_description(shots, part_num, total_parts, tags=tags,
                                    music_credit=music_credit or "")
    privacy = upload_privacy(cfg)
    logger.info("Upload visibility: %s (title %r)", privacy, title)
    video_id = upload_video(video_path.read_bytes(), title, description, access_token,
                            privacy_status=privacy, tags=tags)
    if not video_id:
        logger.error("Upload failed; queue untouched, retrying the same part tomorrow")
        return

    # Custom thumbnail: the story's key frame with its title burned in. Optional — a channel
    # without phone verification gets a 403 here, which must not fail an already-live upload.
    if cfg.get("THUMBNAIL", True):
        try:
            from thumbnail import pick_key_frame, render_thumbnail
            key_frame = pick_key_frame(shots, frames)
            thumb_path = Path("build/thumbnail.jpg")
            if key_frame and render_thumbnail(key_frame, story_title(state), thumb_path):
                upload_thumbnail(video_id, access_token, thumb_path.read_bytes())
        except Exception as exc:  # noqa: BLE001 — never fail the upload over a thumbnail
            logger.warning("Thumbnail stage failed (%s); video is uploaded without one", exc)

    daily = state.setdefault("daily", {}).setdefault(today_key(), {})
    daily["uploads"] = daily.get("uploads", 0) + 1
    advance_series(state, part_num)
    record_published(state, part_num, video_id, title)
    Path("state.json").write_text(save_state(state), encoding="utf-8")
    logger.info("Uploaded %s; daily uploads=%d/%d, strategy=%s, next_part=%s",
                video_id, daily["uploads"], Limits.max_daily_uploads, strategy,
                (state.get("series") or {}).get("next_part"))
    if daily["uploads"] >= Limits.max_daily_uploads:
        logger.info("Upload limit reached today — skipping further publishing this run.")

    # Only now is the media disposable: YouTube has the video and state.json has the story. Anything
    # that failed above returned before this point, so a broken run keeps its artefacts for a
    # re-render or a post-mortem.
    if cfg.get("CLEANUP_AFTER_UPLOAD", True):
        try:
            from cleanup import remove_artifacts
            remove_artifacts()
        except Exception as exc:  # noqa: BLE001 — never fail a published upload over disk space
            logger.warning("Cleanup failed (%s); artefacts kept", exc)
    else:
        logger.info("Cleanup disabled (CLEANUP_AFTER_UPLOAD=false); artefacts kept for a re-render")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud Anime Shorts Factory pipeline")
    parser.add_argument("--render-only", action="store_true",
                        help="stop after rendering and skip upload")
    parser.add_argument("--plan-only", action="store_true",
                        help="generate a fresh story only; write state and exit before images/render/upload")
    parser.add_argument("--reuse-frames", action="store_true",
                        help="skip regeneration; reuse build/frames/frame_*.ext")
    parser.add_argument("--part", type=int, default=None, metavar="N",
                        help="plan/preview part N of the arc without touching the publish queue")
    parser.add_argument("--bw-screentone", action="store_true",
                        help="manga engine only: render in B&W with 45° halftone + spot colour")
    args = parser.parse_args()
    run_pipeline(render_only=args.render_only,
                 reuse_frames=args.reuse_frames, plan_only=args.plan_only, part=args.part,
                 bw_screentone=args.bw_screentone)
