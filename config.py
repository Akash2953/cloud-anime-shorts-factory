"""Configuration and constants for the Cloud Anime Shorts Factory."""

import os
from dataclasses import dataclass
from pathlib import Path

from antigravity_oauth import ANTIGRAVITY_OAUTH_CREDENTIAL
from scenes import MAX_PARTS


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader so secrets never have to live on the command line.

    Real environment variables win over file values.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Limits:
    """Hard limits enforcing the zero-spend, one-short-per-day policy."""

    max_images_per_short: int = 6
    # One image per beat: shots_for_duration() caps at 16, so this never forces beats to share a
    # frame, with headroom for a few retries inside the daily neuron allowance.
    max_image_attempts_per_day: int = 16
    max_daily_uploads: int = 1
    openrouter_free_daily_limit: int = 50
    openrouter_free_minute_limit: int = 20


def _as_int(raw: str | None, default: int) -> int:
    """Parse an int from env, accepting hex (`0xC001`) as well as decimal."""
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip(), 0)
    except ValueError:
        return default


def _parts_bound(raw: str | None, default: int) -> int:
    try:
        return max(1, min(int(raw or default), MAX_PARTS))
    except ValueError:
        return default


def _series_parts(raw: str | None) -> int | str:
    """`SERIES_PARTS` is either a fixed count or "auto" (the planner picks the arc length)."""
    value = (raw or "").strip().lower()
    if value in ("auto", "0"):
        return "auto"
    if not value:
        return 1
    try:
        return max(1, min(int(value), MAX_PARTS))
    except ValueError:
        return 1


def load_config() -> dict:
    load_dotenv()
    antigravity_access = os.environ.get("ANTIGRAVITY_ACCESS_TOKEN", "").strip()
    antigravity_refresh = os.environ.get("ANTIGRAVITY_REFRESH_TOKEN", "").strip()
    antigravity_api_key = (
        os.environ.get("ANTIGRAVITY_API_KEY", "").strip()
        or antigravity_access
        or (ANTIGRAVITY_OAUTH_CREDENTIAL if antigravity_refresh else "")
    )
    return {
        "CFAI_TOKEN": os.environ.get("CFAI_TOKEN", ""),
        # Cloudflare account ID for Workers AI. R2_ACCOUNT_ID kept as a fallback
        # name so existing GitHub secrets keep working; no R2 credentials needed.
        "CF_ACCOUNT_ID": os.environ.get("CF_ACCOUNT_ID") or os.environ.get("R2_ACCOUNT_ID", ""),
        "YOUTUBE_CLIENT_ID": os.environ.get("YOUTUBE_CLIENT_ID", ""),
        "YOUTUBE_CLIENT_SECRET": os.environ.get("YOUTUBE_CLIENT_SECRET", ""),
        "YOUTUBE_REFRESH_TOKEN": os.environ.get("YOUTUBE_REFRESH_TOKEN", ""),
        # public: the channel publishes hands-off, one short a day. Set "unlisted" or "private"
        # only for a deliberate test upload.
        "PUBLISH_PRIVACY": os.environ.get("PUBLISH_PRIVACY", "public").lower(),
        # The sentinel selects the OAuth refresh flow without exposing the refresh token to
        # provider-selection code. A supplied access token or API key is used directly.
        "ANTIGRAVITY_API_KEY": antigravity_api_key,
        # Optional access token when the caller already has a fresh one (avoids a
        # refresh round-trip). Set alongside ANTIGRAVITY_REFRESH_TOKEN or on its own.
        "ANTIGRAVITY_ACCESS_TOKEN": antigravity_access,
        "ANTIGRAVITY_REFRESH_TOKEN": antigravity_refresh,
        "ANTIGRAVITY_OAUTH_CLIENT_ID": os.environ.get("ANTIGRAVITY_OAUTH_CLIENT_ID", ""),
        "ANTIGRAVITY_OAUTH_CLIENT_SECRET": os.environ.get("ANTIGRAVITY_OAUTH_CLIENT_SECRET", ""),
        "ANTIGRAVITY_PROJECT_ID": os.environ.get("ANTIGRAVITY_PROJECT_ID", ""),
        "OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY", ""),
        # Agnes AI (images). Free at every resolution tier today, and the only provider that
        # answers 9:16 at 2K (1472x2624), so it renders before Antigravity and Workers AI.
        "AGNES_API_KEY": os.environ.get("AGNES_API_KEY", ""),
        "AGNES_IMAGE_MODEL": os.environ.get("AGNES_IMAGE_MODEL", ""),
        "AGNES_IMAGE_SIZE": os.environ.get("AGNES_IMAGE_SIZE", ""),
        "KOKORO_VOICE": os.environ.get("KOKORO_VOICE", "auto"),
        # Daily image ceiling. 16 = one image per beat for the longest short (13-16 shots), so
        # reuse only kicks in above that. Raise for interactive development.
        "MAX_IMAGE_ATTEMPTS": os.environ.get("MAX_IMAGE_ATTEMPTS") or 16,
        # Image strategy: edit (canonical + conditioned edits) | sheet (one sheet, cropped) | fresh
        "IMAGE_STRATEGY": os.environ.get("IMAGE_STRATEGY", "edit"),
        # Speech is NEVER time-scaled. The narrator is read at Kokoro's natural pace, every line of
        # every part, because a rushed read is unreadable for viewers whose first language is not
        # English. A longer script therefore extends the video instead of compressing the voice:
        # MAX_SECONDS is a *planning* ceiling (a plan that would render past it is re-asked with a
        # smaller word budget), not a render constraint. PREFERRED_SECONDS only sizes the plan.
        "MIN_SECONDS": float(os.environ.get("MIN_SECONDS", 45)),
        "MAX_SECONDS": float(os.environ.get("MAX_SECONDS", 75)),
        # Past this the video is no longer a Short (YouTube's ceiling is 180s). The run refuses to
        # upload rather than speed the narrator up or publish a non-Short; the part stays queued.
        "HARD_MAX_SECONDS": float(os.environ.get("HARD_MAX_SECONDS", "175")),
        # How many shorts a story spans, one uploaded per day: an int, or "auto" to let the
        # planner choose the arc length per story (stated once, then pinned in state.json).
        "SERIES_PARTS": _series_parts(os.environ.get("SERIES_PARTS")),
        "PARTS_MIN": _parts_bound(os.environ.get("PARTS_MIN"), 1),
        "PARTS_MAX": _parts_bound(os.environ.get("PARTS_MAX"), MAX_PARTS),
        # Shots per part. 0 = derive from PREFERRED_SECONDS (~6.8s per cut).
        "SHOTS_PER_PART": int(os.environ.get("SHOTS_PER_PART") or 0),
        "PREFERRED_SECONDS": float(os.environ.get("PREFERRED_SECONDS") or 55),
        # Word-synced captions. WORD_CAPTIONS off reverts to no captions (existing behaviour).
        # ACCENT_PALETTE is a CSV of hex codes (twelve-hour cycle per accent word in a group).
        # CAPTION_FONT empty -> captions.py probes the OS-default candidates.
        "WORD_CAPTIONS": os.environ.get("WORD_CAPTIONS", "true").lower() == "true",
        "ACCENT_PALETTE": tuple(
            s.strip() for s in os.environ.get("ACCENT_PALETTE", "#FF2D55,#FFD60A,#00E5FF").split(",")
            if s.strip()
        ),
        "CAPTION_FONT": os.environ.get("CAPTION_FONT", ""),
        # base.en is the sweet spot for English narration: 150 MB cacheable, ~600 MB RAM peak,
        # ~1-3 s per 60 s short on a 2-core CPU. Larger models drift less but cost disk/RAM/time.
        "WHISPER_MODEL": os.environ.get("WHISPER_MODEL", "base.en"),
        # 350 ms = the example case ('she ran towards' -> ['she ran','towards']).
        "WORD_GAP_MS": int(os.environ.get("WORD_GAP_MS", "350")),
        # Caption entrance/exit: none | fade | slide (default). See render.render_narration.
        "CAPTION_ANIMATION": os.environ.get("CAPTION_ANIMATION", "slide").lower(),
        # End-of-short call to action. 0 disables it entirely.
        "CTA_SECONDS": float(os.environ.get("CTA_SECONDS", 4.0)),
        # The CTA is spoken by a brighter, faster voice than the narration so it does not read
        # as one more story beat. af_bella is measurably brighter than af_heart (see cta.py).
        "CTA_VOICE": os.environ.get("CTA_VOICE", "auto"),
        "CTA_SPEED": float(os.environ.get("CTA_SPEED", 1.15)),
        # Custom thumbnail: burn the story title onto the key frame and upload it.
        "THUMBNAIL": os.environ.get("THUMBNAIL", "true").lower() == "true",
        # Background music, mixed into the render. Tracks come from MUSIC_DIR (one per part,
        # rotated); with an empty folder a synthesized ambient bed stands in so the ducking and
        # loudness stages still run. MUSIC_SEED varies the bed's texture between runs.
        "MUSIC_ENABLED": os.environ.get("MUSIC_ENABLED", "true").lower() == "true",
        "MUSIC_SEED": _as_int(os.environ.get("MUSIC_SEED"), 0xC001),
        # Delete frames/captions/audio/MP4 once the upload succeeds. Off keeps them for a manual
        # re-render (`--reuse-frames`); on, a run leaves nothing behind but the video on YouTube.
        "CLEANUP_AFTER_UPLOAD": os.environ.get("CLEANUP_AFTER_UPLOAD", "true").lower() == "true",
        # Render engine (Task 5): "manga" (default) runs the PIL/NumPy manga-panels compositor;
        # "slideshow" restores the legacy FFmpeg Ken Burns path. The manga path derives beat
        # timing from build_timeline; the slideshow path keeps beat_track so captions align.
        "RENDERER": os.environ.get("RENDERER", "manga").lower(),
        # Manga B&W screentone mode (Task 5): true converts every frame to 45° AM halftone
        # with a single flat spot colour. Equivalent to --bw-screentone on the CLI.
        "MANGA_BW": os.environ.get("MANGA_BW", "false").lower() == "true",
        # Deliberate manual override of the daily-upload quota guard. Set ONLY by a manual
        # workflow_dispatch (the workflow's `force` input); scheduled runs never set it, so
        # the 12:00/20:00 crons stay quota-protected. The published-part ledger still applies.
        "FORCE_UPLOAD": os.environ.get("FORCE_UPLOAD", "false").lower() == "true",
    }
