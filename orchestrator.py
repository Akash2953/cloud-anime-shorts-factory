"""Daily production pipeline: narrated vertical manga short, one upload per day.

    1. Pick the next narration part (a new multi-part series is created when none is pending)
    2. Render one DISTINCT image per panel  (strategy: edit -> canonical frame + conditioned edits)
    3. Kokoro narration (genre-matched voice/speed), panel-expanded timeline
    4. Render: manga-panels compositor (screentone, lettering, foley+music mix), AAC, -14 LUFS
    5. Upload to YouTube as private

Every stage degrades instead of crashing, so an unattended run either publishes or leaves
the queue untouched for tomorrow.
"""

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from audio import (AudioLineError, Narration, write_wav, SAMPLE_RATE)
from config import load_config, Limits
from images import load_frames, produce_images
from publish import exchange_refresh_token, upload_thumbnail, upload_video
# manga_renderer and audio_mixer are imported lazily inside run_pipeline so a missing
# PIL/NumPy on a minimal CI image doesn't break startup (plan-only runs never render).
from scenes import (MAX_PARTS, Shot, character_gender, collapse_to_budget, genre_by_name,
                    make_character, next_genre,
                    migrate_character_signature, opening_line, plan_arc, plan_shorts_detailed,
                    reuse_image_refs, shots_for_duration, title_from_line, unique_prompts,
                    voice_for_genre, cta_voice_for_genre,
                    _validate_title as validate_title,
                    validate_story_position, words_for_duration)
from state import parse_state, save_state, today_key

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger(__name__)

# Gaps now live in audio_mixer (0.25-0.45 s STYLE window); aliased for the word-ceiling
# overhead arithmetic in resolve_part.
BEAT_GAP = 0.30      # breath between panel beats (mirrors audio_mixer.DEFAULT_GAP_S)
TAIL_HOLD = 0.6      # last frame held after the voice stops
MIN_CUT = 0.8        # shortest a still may be held, so a silent beat cannot flash past


# Katakana keyword -> foley synth (applied when no explicit cue is set).
_FOLEY_FOR_SFX = (("ドォ", "sub_hit"), ("バチ", "crackle"), ("キラ", "chime"),
                 ("ドン", "thud"), ("シーン", None))


def sfx_events_for(
    timeline,                   # audio_mixer.Timeline
    shots: list,
) -> list[tuple[float, str]]:
    """Build the foley cue list from the timeline + shot layouts.

    Layout-driven table (dynamic choreography), read from the Beat snapshots
    (``beat.layout``) with shot fallback for legacy timelines:

    - ``intro_montage``      thud at each panel slam (cumulative hold_s)
    - ``title_hero_split``   paper_swish at beat start
    - ``pip_inset``          paper_swish at start + chime at the inset pop
    - ``sequential_triptych`` paper_swish at each word-share panel reveal
    - ``speedline_eye_strip`` crackle near the start
    - ``impact_beam_cut``    sub_hit at start + riser ending at start
    - ``silent_beat``        heartbeat (no other cues)
    - ``book_spread_finale`` resolve_chord at start
    - everything else        panel_slam at beat start

    Explicit ``Shot.foley_cues`` / ``Panel.foley_cue`` override the table;
    katakana keyword fallback applies when only SFX text is set. Deduplicated.
    """
    try:
        from scenes import _migrate_layout, group_panels
    except Exception:  # pragma: no cover - import guard for unit contexts
        def _migrate_layout(v):  # type: ignore
            return v or "panel"

        def group_panels(s):  # type: ignore
            return [list(s.panels_list())] if hasattr(s, "panels_list") else [[s]]

    events: list[tuple[float, str]] = []

    def add(t: float, name: str | None) -> None:
        if name:
            events.append((round(float(t), 6), name))

    for beat in timeline.beats:
        shot = shots[beat.shot_index] if beat.shot_index < len(shots) else None
        layout = _migrate_layout(
            getattr(beat, "layout", "") or (getattr(shot, "layout", "panel") if shot else "panel"))
        t = float(beat.start_s)
        span = max(float(beat.end_s) - float(beat.start_s), 0.1)
        clip = float(getattr(beat, "clip_s", 0.0) or 0.0)

        raw_cue = getattr(shot, "sfx_cue01", None) if shot is not None else None
        cue01 = float(raw_cue) if raw_cue is not None else -1.0

        # Explicit cues win outright (shot-level, then panel-level).
        explicit = list(getattr(shot, "foley_cues", None) or []) if shot else []
        panel_cues: list[tuple[float, str]] = []
        if shot is not None:
            try:
                panels = shot.panels_list()
            except Exception:
                panels = []
            for pi, panel in enumerate(panels):
                cue = getattr(panel, "foley_cue", "") or ""
                if cue:
                    # Spread panel cues across the beat span by panel order.
                    panel_cues.append((t + span * (pi / max(len(panels), 1)), cue))
        if explicit or panel_cues:
            if layout == "intro_montage" and explicit == ["thud"] and shot is not None:
                acc = t
                panels = shot.panels_list() if hasattr(shot, "panels_list") else []
                for p in (panels or [None]):
                    add(acc, "thud")
                    acc += float(getattr(p, "hold_s", 0.0) or 0.45)
            else:
                for name in explicit:
                    if name == "chime" and (layout == "pip_inset" or cue01 >= 0):
                        add(t + (cue01 if cue01 >= 0 else 0.50) * span, name)
                    else:
                        add(t, name)
            for tt, name in panel_cues:
                add(tt, name)
            continue

        if layout == "silent_beat" or beat.is_quiet:
            # Quiet beat: heartbeat only (vertical シーン is renderer lettering,
            # not foley). No panel slam, no other cues.
            add(t, "heartbeat")
            continue

        if layout == "intro_montage":
            acc = t
            panels = shot.panels_list() if shot is not None and hasattr(shot, "panels_list") else []
            for p in (panels or [None]):
                add(acc, "thud")
                acc += float(getattr(p, "hold_s", 0.0) or 0.45)
        elif layout == "pip_inset":
            add(t, "paper_swish")
            add(t + (cue01 if cue01 >= 0 else 0.50) * span, "chime")
        elif layout == "sequential_triptych":
            panels = shot.panels_list() if shot is not None and hasattr(shot, "panels_list") else []
            frags = [getattr(p, "narration", "") or "" for p in panels]
            words = [max(len(f.split()), 1) for f in frags] or [1]
            total = sum(words) or 1
            acc_w = 0
            clip_end = t + (clip if clip > 0 else span)
            start = t + 0.04 * span
            for wd in words:
                add(start + (acc_w / total) * max(clip_end - start, 0.0), "paper_swish")
                acc_w += wd
        elif layout == "speedline_eye_strip":
            add(t + 0.05 * span, "crackle")
            add(t, "panel_slam")
        elif layout in ("impact_beam_cut", "climax_burst"):
            add(t, "sub_hit")
            add(max(0.0, t - 1.5), "riser")
        elif layout == "book_spread_finale":
            add(t, "resolve_chord")
        elif layout == "title_hero_split":
            add(t, "paper_swish")
        else:
            add(t, "panel_slam")

        # Katakana keyword fallback when SFX text is set but no explicit cue.
        sfx_text = (getattr(shot, "sfx_text", "") or "") if shot else ""
        if sfx_text and not explicit and not panel_cues:
            for key, name in _FOLEY_FOR_SFX:
                if key in sfx_text and name:
                    cue01 = float(getattr(shot, "sfx_cue01", -1.0) or -1.0) if shot else -1.0
                    add(t + (cue01 * span if cue01 >= 0 else 0.0), name)
                    break

    # Dedupe identical (t, name), preserving order.
    seen: set[tuple[float, str]] = set()
    out: list[tuple[float, str]] = []
    for t, name in events:
        if (t, name) not in seen:
            seen.add((t, name))
            out.append((t, name))
    return out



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
                      plan_only: bool = False, render_only: bool = False) -> bool:
    """True when today's short is already published, so this run must not produce another.

    GitHub's schedule trigger is best-effort: it arrived 6-8 h late every day in Nov 2026 and
    dropped three days outright, which is why the workflow carries a second cron entry. That
    fallback — and a late primary — can land after the day's upload is already done. Checking the
    daily ledger before the first image is paid for turns those into a no-op instead of a second
    upload the channel never wanted; without it a duplicate run still re-rendered a full short
    before the post-upload limit check noticed.

    `--part N`, `--plan-only` and `--render-only` are deliberate manual runs and stay unguarded;
    the published ledger still refuses to publish the same part twice.
    """
    if plan_only or render_only or part:
        return False
    return uploads_today(state) >= Limits.max_daily_uploads


def resolve_voice(cfg: dict, series: dict, character: str) -> tuple[str, float]:
    """(voice, native speed) for this story, matched to its genre, pinned on first use.

    Dark genres are told stoically (bm_george/am_michael/am_adam @0.92-0.96x); lighter
    genres keep the gender-matched pool. An arc that shipped before voices were pinned
    keeps its stored narrator at the genre's speed — changing the voice between parts
    would sound like a different channel finished the story.
    """
    genre_name = str(series.get("genre") or "")
    stored = str(series.get("voice") or "").strip()
    configured = str(cfg.get("KOKORO_VOICE") or "auto")
    if stored:
        # Speed still follows the genre register; only an explicit KOKORO_VOICE overrides it.
        _, speed = voice_for_genre(genre_name, character_gender(character),
                                   seed=str(series.get("id") or ""), configured="auto")
        return stored, speed
    return voice_for_genre(genre_name, character_gender(character),
                           seed=str(series.get("id") or ""), configured=configured)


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
            series["character"] = migrate_character_signature(series.get("character") or make_character(series.get("id", "arc")), series.get("genre", ""))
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
        character = series["character"] = migrate_character_signature(series.get("character") or make_character(series.get("id", "arc")), series.get("genre", ""))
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

    # Pin the narrator person beside the voice/character so the plan report and
    # later parts agree on the one locked POV (inferred from the lines when the
    # planner omitted the POV: header, which declared_pov already handles).
    from scenes import declared_pov as _declared_pov
    plan_pov = _declared_pov("", shots)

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
        if plan_pov and not series.get("pov"):
            series["pov"] = plan_pov
        state["series"] = series
        logger.info("Series %s: part %d/%d planned (%d parts stored)",
                    series.get("id"), part_number, total_parts, len(series["parts"]))
        return shots, part_number, total_parts, state

    series = {
        "id": today_key(),
        "theme": "",
        # The story's own name, used for the upload title and the thumbnail. Never the date.
        "title": plan_title,
        "pov": plan_pov,  # the one locked narrator person for this arc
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


def run_frames_dir(series_id: str, part: int, strategy: str) -> Path:
    """This run's frame directory: `build/frames/<series>-p<part>-<strategy>/`.

    Per-run isolation means a stale frame from an earlier run or story can never
    leak into this render — the flat `build/frames/` mixed Dec-10 leftovers with
    fresh Dec-11 renders, and `load_frames` preferred the stale `.jpg`.
    """
    sid = re.sub(r"[^A-Za-z0-9_-]+", "-", str(series_id or "arc")).strip("-") or "arc"
    strat = re.sub(r"[^A-Za-z0-9_-]+", "-", str(strategy or "fresh")).strip("-") or "fresh"
    return Path("build/frames") / f"{sid}-p{part}-{strat}"


def run_pipeline(*, render_only: bool = False,
                 reuse_frames: bool = False, plan_only: bool = False, part: int | None = None,
                 from_plan: str | None = None) -> None:
    if from_plan and plan_only:
        raise ValueError("--from-plan renders an approved plan; it cannot be combined with "
                         "--plan-only (nothing left to approve twice)")
    pending = None
    if from_plan:
        from scenes import load_pending_plan
        pending = load_pending_plan(from_plan)
        logger.info("Approved plan loaded from %s: %d beat(s), title %r",
                    from_plan, len(pending.get("shots", [])), pending.get("title", ""))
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
    state = load_state(Path("state.json"))
    if quota_spent_today(state, part=part, plan_only=plan_only, render_only=render_only):
        logger.info("Today's short is already published (%s: %d/%d upload(s)) — stopping before "
                    "planning, images or render; a duplicated or retried trigger costs nothing",
                    today_key(), uploads_today(state), Limits.max_daily_uploads)
        return
    fps = 24
    if pending is not None:
        shots = [Shot.from_dict(d) for d in pending.get("shots", [])]
        image_prompts = {int(k): v for k, v in (pending.get("image_prompts") or {}).items()}
        from scenes import _plan_gaps
        # The pending plan stores shots, not the raw planner reply, so the text-dependent
        # hook check needs a synthetic text carrying shot 1's own narration (which IS the
        # hook sentence by construction). Everything else validates against the shots.
        hook_line = (shots[0].speech if shots else "") or ""
        synthetic_text = f'POV: {pending.get("pov") or "third"}\nHook: "{hook_line}"\n'
        gaps = _plan_gaps(synthetic_text, shots, image_prompts, want=len(shots))
        if gaps:
            raise RuntimeError("the approved plan no longer validates: " + "; ".join(gaps))
        part_num, total_parts = 1, 1
    else:
        shots, part_num, total_parts, state = resolve_part(cfg, state, part=part, plan_only=plan_only)
    if plan_only:
        from scenes import format_plan_report, save_pending_plan
        series_now = state.get("series") or {}
        prompts_by_ref = dict(image_prompts) if pending else {}
        if not prompts_by_ref:
            prompts_by_ref = {s.image_prompt_ref: s.image_generation_prompt
                              for s in shots if s.image_prompt_ref}
        report = format_plan_report(
            shots, prompts_by_ref,
            title=str(series_now.get("title") or ""),
            pov=str(series_now.get("pov") or ""),
            genre=str(series_now.get("genre") or ""),
            max_images=int(cfg.get("MAX_IMAGE_ATTEMPTS") or Limits.max_image_attempts_per_day))
        print(report)
        save_pending_plan(
            Path("build/pending_plan.json"), shots, prompts_by_ref,
            title=str(series_now.get("title") or ""),
            pov=str(series_now.get("pov") or ""),
            genre=str(series_now.get("genre") or ""),
            character=str(series_now.get("character") or ""))
        logger.info("Plan-only: printed %d beat(s) and wrote build/pending_plan.json; "
                    "state.json untouched — approve, then render with --from-plan", len(shots))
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
    _stored_series = state.get("series") or {}
    character = migrate_character_signature(
        _stored_series.get("character") or make_character(_stored_series.get("id", "arc")),
        _stored_series.get("genre", ""))
    series = state.get("series") or {}
    voice, voice_speed = resolve_voice(cfg, series, character)
    if series:
        series["voice"] = voice   # pinned, so part 2 is read by part 1's narrator
        state["series"] = series
    logger.info("Narrator voice: %s @%.2fx (protagonist %s, genre %s)",
                voice, voice_speed,
                character_gender(character) or "gender unstated",
                series.get("genre") or "unstated")

    # Spot colour: one random-but-stable accent per story (env > persisted > seeded
    # pick from the series id). Pinned beside the voice so every part agrees.
    try:
        from scenes import resolve_spot_color
        spot_hex, spot_name = resolve_spot_color(state, str(cfg.get("ACCENT_COLOR") or ""))
    except Exception:
        from manga_renderer import ACCENT_COLOR as _ACC
        spot_hex, spot_name = str(cfg.get("ACCENT_COLOR") or _ACC), "vermilion"
    if series:
        series["spot_color"] = spot_hex
        series["spot_name"] = spot_name
        state["series"] = series
    logger.info("Spot colour: %s (%s)", spot_hex, spot_name)

    # Panels: expand every shot into its page panels. Every panel gets its own
    # generated image — there is no tail truncation. When the expanded count
    # exceeds the daily image allowance, multi-panel beats collapse by narrative
    # priority (clue beats first, the climax never), and a plan that still does
    # not fit is refused rather than rendered with blank tail panels.
    max_image_attempts = int(cfg.get("MAX_IMAGE_ATTEMPTS") or Limits.max_image_attempts_per_day)
    expanded: list[tuple[Shot, object]] = []   # (shot, panel) in story order
    for shot in shots:
        for panel in shot.panels_list():
            expanded.append((shot, panel))
    n_panels = len(expanded)
    if n_panels > max_image_attempts:
        logger.info("Panel budget: %d panels over the %d-image allowance; collapsing by priority",
                    n_panels, max_image_attempts)
        shots = collapse_to_budget(shots, max_image_attempts)
        expanded = []
        for shot in shots:
            for panel in shot.panels_list():
                expanded.append((shot, panel))
        n_panels = len(expanded)
    n_generate = n_panels

    # Per-run frame isolation: every part renders into its own directory, so a
    # stale frame from an earlier run (or an earlier story) can never leak into
    # this render, and `--reuse-frames` reads exactly this run's manifest.
    series_id = (state.get("series") or {}).get("id", "arc")
    img_dir = run_frames_dir(series_id, part_num, strategy)
    frames: list[Path] = []
    if reuse_frames:
        manifest = None
        manifest_path = img_dir / "manifest.json"
        if manifest_path.exists():
            try:
                import json as _json
                manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = None
        loaded = load_frames(img_dir, manifest=manifest)
        if len(loaded) >= n_generate:
            frames = list(loaded[:n_generate])
            logger.info("Reused %d existing frames; skipping image generation", len(frames))
        else:
            logger.warning("Only %d existing frames but need %d panels", len(loaded), n_generate)
            frames = []
    else:
        daily_cfg = state.setdefault("daily", {}).setdefault(today_key(), {})
        budget = {"attempts": daily_cfg.get("image_attempts", 0),
                  "max": max_image_attempts}
        try:
            image_prompts_raw = (state.get("series") or {}).get("image_prompts", {})
            # One prompt per generated panel: explicit panel prompt, else the shot's
            # detailed prompt, else the built prompt() (sheet prepended downstream).
            # Derived sibling panels share the shot prompt, so every panel after the
            # first gets a distinct view/fragment variant — identical sibling prompts
            # generate near-identical images (cloning through derivation).
            from scenes import panel_prompt_variant
            final_prompts: list[str] = []
            chars: list[bool] = []
            _seen_for_shot: dict[int, int] = {}
            for shot, panel in expanded[:n_generate]:
                prompt = (getattr(panel, "image_prompt", "") or "").strip() \
                    or shot.image_generation_prompt or shot.prompt(character)
                key = id(shot)
                nth = _seen_for_shot.get(key, 0)
                _seen_for_shot[key] = nth + 1
                if nth > 0 and not (getattr(panel, "image_prompt", "") or "").strip():
                    prompt = panel_prompt_variant(prompt, panel)
                final_prompts.append(prompt)
                chars.append(bool(shot.character))
            logger.info("Rendering %d image(s) for %d panels across %d shots (1 character-sheet reference + %d panels + prop reference when accented)",
                        len(final_prompts), n_panels, len(shots), n_generate)
            rendered, strategy = produce_images(
                final_prompts, cfa_token=cfg["CFAI_TOKEN"],
                account_id=cfg["CF_ACCOUNT_ID"], img_dir=img_dir,
                strategy=strategy, character_flags=chars, character=character, budget=budget,
                antigravity_key=antigravity_key, agnes_key=agnes_key,
            )
            # Frames align 1:1 with generated panels by index (produce_images returns
            # one frame per prompt, holding neighbours on failure).
            frames = list(rendered)
            if len(frames) < n_generate:
                logger.warning("Only %d/%d panel images rendered; overflow panels render dashed-empty",
                               len(frames), n_generate)
        except Exception as exc:
            logger.error("Image production failed (%s); aborting", exc)
            raise
        state.setdefault("daily", {})[today_key()]["image_attempts"] = budget["attempts"]
        Path("state.json").write_text(save_state(state), encoding="utf-8")
        if budget["attempts"] >= max_image_attempts:
            logger.warning("Daily image budget exhausted (%d/%d)",
                           budget["attempts"], max_image_attempts)

    if not frames and n_generate:
        logger.error("No images produced — aborting, upload counter untouched.")
        return

    # Align frames to the expanded panel list 1:1. There is no tail truncation any
    # more: every panel inside the budget was generated, so a missing frame here is
    # a production failure, not a layout choice — fail loudly instead of rendering
    # a dashed-empty page.
    if len(frames) < n_panels:
        raise RuntimeError(
            f"only {len(frames)} of {n_panels} panel images were produced; refusing to "
            "render with blank panels — check the image provider and the daily budget")
    panel_frames: list[Path | None] = []
    for idx in range(n_panels):
        panel_frames.append(frames[idx])

    # End-of-short call to action: one spoken line over the held final frame, appended
    # as its own final panel beat. Voice is genre-matched: dark stories keep the
    # narrator's demoted register; lighter genres keep the brighter CTA treatment.
    cta_seconds = float(cfg.get("CTA_SECONDS") or 0)
    cta_panel_index: int | None = None
    if cta_seconds > 0 and panel_frames:
        from cta import cta_shot
        cta = cta_shot(part_num, total_parts, seconds=cta_seconds)
        shots = shots + [cta]
        expanded.append((cta, cta.panels_list()[0]))
        panel_frames.append([f for f in panel_frames if f][-1] if any(panel_frames) else None)
        cta_panel_index = len(expanded) - 1
        logger.info("CTA beat: %r", cta.speech)

    narration_tts = Narration(voice=voice, speed=voice_speed)
    # Grouped TTS: grouped layouts speak ONE joined sentence per shot (one clean
    # call at 1.0x / genre speed); expanded `panel` layouts speak per panel.
    # The CTA shot (appended last, role call_to_action) maps to the final group.
    from scenes import group_panels, is_grouped_layout
    group_texts: list[str] = []
    group_is_cta: list[bool] = []
    for shot in shots:
        is_cta_shot = getattr(shot, "narrative_role", "") == "call_to_action"
        if is_grouped_layout(getattr(shot, "layout", "panel")):
            group_texts.append((shot.speech or "").strip())
            group_is_cta.append(is_cta_shot)
        else:
            for panel in shot.panels_list():
                group_texts.append((getattr(panel, "speech", "") or "").strip())
                group_is_cta.append(is_cta_shot)

    # The CTA is synthesised first, in its genre-matched voice, so the story lines can be
    # paced into whatever time is left. It is never time-scaled. A CTA that will not voice
    # is dropped rather than failing the short — it is the one beat whose absence costs nothing.
    cta_audio = None
    cta_group_index = group_is_cta.index(True) if any(group_is_cta) else None
    if cta_group_index is not None and group_texts[cta_group_index]:
        ask_voice, ask_speed = cta_voice_for_genre(
            str(series.get("genre") or ""), voice, voice_speed,
            configured=str(cfg.get("CTA_VOICE") or "auto"))
        if str(cfg.get("CTA_VOICE") or "auto").strip().lower() != "auto":
            ask_speed = float(cfg.get("CTA_SPEED") or ask_speed)
        try:
            cta_audio = narration_tts.line(
                group_texts[cta_group_index], label="CTA",
                voice=ask_voice, speed=ask_speed)
            logger.info("CTA voice=%s speed=%.2f, %.1fs",
                        ask_voice, ask_speed, len(cta_audio) / SAMPLE_RATE)
        except AudioLineError as exc:
            logger.warning("%s — dropping the call to action from this short", exc)
            # Drop the CTA shot/frame/group so the timeline never voices it.
            if cta_panel_index is not None and cta_panel_index < len(panel_frames):
                del panel_frames[cta_panel_index]
            if shots and shots[-1].narrative_role == "call_to_action":
                shots = shots[:-1]
            del group_texts[cta_group_index], group_is_cta[cta_group_index]
            cta_group_index = None
            cta_panel_index = None

    spoken_groups = [i for i, text in enumerate(group_texts) if text]
    if len(spoken_groups) < len(group_texts):
        logger.info("%d of %d beats are silent: held without voice",
                    len(group_texts) - len(spoken_groups), len(group_texts))
    if not spoken_groups:
        logger.warning("Every beat is silent; the short will render without narration")

    # Only spoken groups are synthesised; the silent ones become their planned hold.
    story_group_positions = [p for p in spoken_groups if p != cta_group_index]
    story_group_texts = [group_texts[p] for p in story_group_positions]
    try:
        # One clean call per complete sentence at native pace, always. No
        # time-scaling pass: a script that runs long makes the video longer.
        story_audio = [narration_tts.line(t, label=f"beat {p + 1}")
                       for p, t in zip(story_group_positions, story_group_texts)]
    except AudioLineError as exc:
        # A missing line cannot be patched downstream: abort before spending the render, leave
        # the queue untouched so tomorrow retries the same part.
        logger.error("%s — aborting before render; queue untouched", exc)
        return

    # Rebuild the per-beat segment list in spoken order, splicing the CTA back in.
    panel_segments: list[np.ndarray] = []
    story_iter = iter(story_audio)
    for i in spoken_groups:
        panel_segments.append(cta_audio if i == cta_group_index else next(story_iter))
    if len(panel_segments) != len(spoken_groups):
        logger.error("Narration produced %d segment(s) for %d spoken beat(s); aborting",
                     len(panel_segments), len(spoken_groups))
        return

    # Grouped timeline: grouped layouts = one Beat per shot (frame_indices carries
    # every panel), expanded `panel` = one Beat per panel. Each spoken beat spans
    # its exact measured TTS clip + 0.30s pause inside the span — zero drift.
    from audio_mixer import build_timeline, format_timing_report
    timeline = build_timeline(shots, panel_segments=panel_segments)
    print(format_timing_report(timeline, group_texts))
    logger.info("A/V timing verified: %d beats, last voice ends %.3fs, total %.3fs",
                len(timeline.beats),
                timeline.beats[-1].end_s - timeline.beats[-1].pause_s
                if timeline.beats else 0.0,
                timeline.total_s)
    audio = timeline.track
    durations = [b.end_s - b.start_s for b in timeline.beats]
    if not len(audio):
        logger.error("Narration track is empty; aborting before render")
        return
    total = timeline.total_s
    speech_duration = sum(len(b) for b in panel_segments) / SAMPLE_RATE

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

    # Foley synced to panel cuts (panel slams on ink-ins, heartbeat on quiet beats,
    # sub+riser into climaxes, chime/crackle/thud/resolve_chord per layout).
    # mix_final expects ffmpeg input 1 (build/narration.wav) to carry voice + foley.
    from audio_mixer import foley as render_foley
    foley_track = render_foley(timeline, sfx_events=sfx_events_for(timeline, shots))
    voice_plus_foley = np.array(audio, dtype=np.float32, copy=True)
    n_mix = min(len(voice_plus_foley), len(foley_track))
    if n_mix > 0:
        voice_plus_foley[:n_mix] = np.clip(
            voice_plus_foley[:n_mix] + foley_track[:n_mix], -1.0, 1.0
        )

    audio_path = Path("build/narration.wav")
    write_wav(audio_path, voice_plus_foley)

    # Background music, mixed at render time so --render-only produces the same audio that
    # ships. One track per part, rotated deterministically; when no licensed tracks are in
    # MUSIC_DIR the synthesized ambient bed stands in, so the ducking and loudness stages run
    # instead of being skipped.
    music_path: Path | None = None
    music_credit: str | None = None
    if cfg.get("MUSIC_ENABLED", True):
        try:
            from music import credit_for, resolve_music
            from music import mood_of_shots
            music_path, is_bed = resolve_music(
                part_num, total, bed_path=Path("build/music_bed.wav"),
                seed=int(cfg.get("MUSIC_SEED") or 0xC001),
                mood=mood_of_shots(shots),
            )
            if is_bed:
                logger.info("Music: synthesized ambient bed (no tracks in MUSIC_DIR)")
            else:
                logger.info("Music: %s", music_path.name)
                music_credit = credit_for(music_path)
        except Exception as exc:  # noqa: BLE001 — music must not abort a render
            logger.warning("Music stage failed (%s); rendering without a bed", exc)
            music_path = None

    # Hard pre-render gate: every panel must have a real, distinct, portrait
    # image on disk before a single frame is drawn. A missing or cloned frame
    # refuses the render here instead of shipping a dashed-empty climax.
    from frame_gate import assert_frames_valid
    beat_positions = [(si, pi) for si, _s in enumerate(shots)
                      for pi in range(len(_s.panels_list()))]
    assert_frames_valid(list(panel_frames), beats=beat_positions)

    logger.info("Render: manga engine, %d panel beats, %.1fs total", len(durations), total)
    video_path = Path("output_short.mp4")
    from manga_renderer import render_manga
    # ONE spot accent per story: env > persisted pick (never per-shot).
    accent = spot_hex
    jp_title = ""
    for s in shots:
        if getattr(s, "title_jp", ""):
            jp_title = s.title_jp
            break
    series_tag = str(series.get("tagline") or "") if series else ""
    # Renderer addresses frames by panel beat (grouped beats carry frame_indices);
    # dashed-empty panels carry None and render as empty panels.
    ok = render_manga(
        shots, panel_frames, timeline, audio_path, video_path,
        fps=fps, accent=accent,
        preview_dir=Path("build/preview"),
        music_path=music_path, foley_track=foley_track,
        chapter_title=story_title(state), chapter_number=int(part_num),
        series_tag=series_tag, jp_title=jp_title,
        spot_name=spot_name, genre=str(series.get("genre") or "") if series else "",
    )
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
            key_frame = pick_key_frame(shots, [f for f in panel_frames if f])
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
    parser.add_argument("--from-plan", type=str, default=None, metavar="PATH",
                        help="render this approved pending plan verbatim (e.g. build/pending_plan.json) "
                             "instead of planning a new story")
    args = parser.parse_args()
    run_pipeline(render_only=args.render_only,
                 reuse_frames=args.reuse_frames, plan_only=args.plan_only, part=args.part,
                 from_plan=args.from_plan)
