"""Background music for narrated shorts.

Mode (option 2): one track per part, rotated deterministically by part number.
Files live in `build/music/`. The same track is picked on every retry, so the
finished arc can be reproduced; the rotation is `(part - 1) % len(tracks)`,
which keeps part 1 on the first file forever while every part you add lands on
its own.

`mix_graph()` is the audio half of the final mix graph: `manga_renderer` builds the
production graph via `audio_mixer.mix_final`, which shares this module's ducking
constants and VO chain (`VO_CHAIN` below mirrors `audio_mixer.VO_CHAIN`) so the two
graphs cannot drift apart on treatment.

When `MUSIC_DIR` is empty the pipeline falls back to `synthesize_ambient_bed()` so the ducking
and loudness stages always run. Drop real tracks into the folder (with a `<track>.json`
sidecar for attribution) and the same graph uses them with no code change.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

from scipy import signal

from audio import SAMPLE_RATE, write_wav

# `assets/music` is the tracked location: `build/` is gitignored, so a licensed track dropped
# there would never reach CI. `build/music` is still scanned as a fallback for the original
# demo workflow.
MUSIC_DIR = Path(__import__("os").environ.get("MUSIC_DIR", "assets/music"))
LEGACY_MUSIC_DIR = Path("build/music")
MUSIC_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")

# Quiet subtitles for a YouTube description credit. The orchestrator will append
# these when an upload includes an attribution-required track.
MUSIC_NOTE = (
    'Music: "{title}" by {artist} ({license}) — {url}'
)


def enumerate_music(music_dir: Path | None = None) -> list[Path]:
    """Sorted list of usable audio files. Empty when the folders are missing.

    An explicit `music_dir` is searched alone; otherwise `MUSIC_DIR` then the legacy
    `build/music` folder, so both layouts work without configuration.
    """
    if music_dir is not None:
        dirs = [music_dir]
    else:
        dirs = [MUSIC_DIR]
        if LEGACY_MUSIC_DIR != MUSIC_DIR:
            dirs.append(LEGACY_MUSIC_DIR)
    tracks: list[Path] = []
    for directory in dirs:
        if not directory.exists():
            continue
        tracks.extend(p for p in directory.iterdir()
                      if p.suffix.lower() in MUSIC_EXTS and p.is_file())
    return sorted(tracks)


# Mood synonyms for filename/sidecar matching (mood-first picking, Phase 4).
MOOD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "emotional": ("piano", "strings", "emotional", "ballad"),
    "action": ("action", "driving", "rock", "energy"),
    "tense": ("dark", "tense", "thriller", "night"),
    "quiet": ("ambient", "quiet", "minimal", "calm"),
    "resolved": ("hope", "resolve", "bright", "upbeat"),
}


def track_mood(track: Path) -> str:
    """Mood of a track: sidecar JSON ``mood`` field wins, then filename tokens."""
    sidecar = track.with_suffix(track.suffix + ".json")
    if sidecar.exists():
        try:
            import json
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            mood = str(meta.get("mood") or "").strip().lower()
            if mood in MOOD_SYNONYMS:
                return mood
        except Exception:  # noqa: BLE001 - a bad sidecar must not break picking
            pass
    name = track.stem.lower()
    for mood, tokens in MOOD_SYNONYMS.items():
        if any(tok in name for tok in tokens):
            return mood
    return ""


def pick_music(part_num: int, music_dir: Path | None = None, *, mood: str = "") -> Path | None:
    """One track per part, deterministically rotated across the arc.

    With a mood, matching tracks rotate among themselves first (deterministic
    within the subset); no match falls back to the global rotation.
    """
    tracks = enumerate_music(music_dir)
    if not tracks:
        return None
    mood = (mood or "").strip().lower()
    if mood in MOOD_SYNONYMS:
        matching = [t for t in tracks if track_mood(t) == mood]
        if matching:
            return matching[(part_num - 1) % len(matching)]
    return tracks[(part_num - 1) % len(tracks)]


# VO warmth chain — must mirror audio_mixer.VO_CHAIN byte-for-byte in treatment
# (highpass rumble -> low-shelf warmth -> gentle compression, before loudnorm).
VO_CHAIN = (
    "highpass=f=70,"
    "equalizer=f=150:t=q:w=1:g=3,"
    "acompressor=threshold=-18dB:ratio=3:attack=10:release=80"
)

# ffmpeg filter graph fragment. Inputs: [voice, music]. Output: `[aout]`.
# Placeholders substituted by `mix_graph()`. Drops to mono before sidechain
# because Kokoro's mono key links to the same channel it ducks.
# `normalize=0` on amix is load-bearing: the default divides by the input count, so a 2-input
# mix halves the voice and the narration arrives 6 dB quieter than in a voice-only render.
# `apad` on the voice lets amix run to the music's length instead of stopping at the last word,
# which is what keeps the bed under the closing call to action.
_MIX_GRAPH = (
    "[{music_index}:a]aloop=loop=-1:size=2e9,atrim=0:duration={dur:.3f},"
    "afade=t=in:st=0:d={fade_in:.2f},"
    "afade=t=out:st={fade_out_start:.3f}:d={fade_out:.2f},"
    "volume={music_db}dB[mix];"
    "[{voice_index}:a]apad,asetpts=PTS-STARTPTS," + VO_CHAIN + ",asplit=2[voice][key];"
    "[mix][key]sidechaincompress=threshold={thf}:ratio={ratio}:"
    "attack={atk}:release={rel}[ducked];"
    "[voice][ducked]amix=inputs=2:dropout_transition=0:normalize=0,"
    "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
)


def mix_graph(
    duration_seconds: float,
    *,
    voice_index: int = 0,
    music_index: int = 1,
    fade_in: float = 1.5,
    fade_out: float = 2.5,
    music_db: float = -26.0,
    threshold_pct: float = 0.04,
    ratio: float = 8.0,
    attack_ms: int = 300,
    release_ms: int = 500,
) -> str:
    """Build the per-run graph string. The `[aout]` label is what the encoder maps.

    `voice_index` / `music_index` exist because the manga pipe puts the rawvideo
    input first: the narration is rarely input 0 in the real graph.
    """
    # Never let the fade-out start before the track does: a bed shorter than the fade would
    # otherwise open already fading.
    fade_out = max(0.1, min(fade_out, duration_seconds / 3))
    fade_start = max(0.0, duration_seconds - fade_out)
    return _MIX_GRAPH.format(
        dur=duration_seconds, fade_in=fade_in, fade_out=fade_out,
        fade_out_start=fade_start, music_db=music_db, thf=threshold_pct,
        ratio=ratio, atk=attack_ms, rel=release_ms,
        voice_index=voice_index, music_index=music_index,
    )


def mood_of_shots(shots) -> str:
    """Seconds-weighted majority mood across shots (explicit mood wins; else the
    genre is mapped via scenes.mood_for_genre when a genre is known)."""
    weights: dict[str, float] = {}
    for shot in shots or []:
        mood = (getattr(shot, "mood", "") or "").strip().lower()
        if not mood:
            try:
                from scenes import mood_for_genre
                mood = mood_for_genre(getattr(shot, "_genre", "") or "")
            except Exception:
                mood = ""
        if mood in MOOD_SYNONYMS:
            weights[mood] = weights.get(mood, 0.0) + float(getattr(shot, "seconds", 3.0) or 3.0)
    if not weights:
        return ""
    return max(weights, key=weights.get)


def synthesize_ambient_bed(
    duration_seconds: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    note_hz: float = 220.0,         # A3 root — kept low so it sits under voice
    fith_hz: float = 330.0,         # perfect fifth
    sub_hz: float = 55.0,           # sub
    bpm: float = 70.0,
    seed: int = 0xC001,
    mood: str = "",
) -> np.ndarray:
    """Local fallback bed: low dark drone + room tone + soft rain, ducked under VO.

    Used when `build/music/` is empty so the mixer code and the ducking graph
    can be heard end-to-end before any real audio is licensed. Atmospheric only —
    no pitched loop a listener could hum. Replace it by dropping CC0 / CC-BY
    files into MUSIC_DIR for a real score.
    """
    # Atmospheric bed (bug fix 5): a low dark drone + slow room tone + filtered
    # rain noise. No pitched pulse train, no chord loop — nothing a listener can
    # hum back as a 2-note beep loop. Everything is damped noise/sine swells
    # under the voice and ducked by the sidechain.
    rng = np.random.default_rng(seed)
    n = int(round(duration_seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    # Sub drone: two detuned sines beating slowly against each other.
    detune = 0.0015
    drone = (
        0.55 * np.sin(2 * np.pi * note_hz * t)
        + 0.55 * np.sin(2 * np.pi * note_hz * (1.0 + detune) * t)
        + 0.35 * np.sin(2 * np.pi * sub_hz * t)
    )
    # Slow swell so the drone breathes over ~20 s instead of sitting flat.
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / 20.0)

    # Room tone: very lowpassed noise at low level (the "place" under the voice).
    room = signal.lfilter(*signal.butter(2, 220.0, btype="low", fs=sample_rate),
                          rng.standard_normal(n)).astype(np.float64)
    room /= max(np.abs(room).max(), 1e-9)

    # Rain: band-passed noise with a slow amplitude wander, kept DOWN in the mix.
    rain = signal.lfilter(*signal.butter(2, [900.0, 5200.0], btype="bandpass",
                                         fs=sample_rate),
                          rng.standard_normal(n)).astype(np.float64)
    rain /= max(np.abs(rain).max(), 1e-9)
    wander = 0.7 + 0.3 * np.sin(2 * np.pi * t / 11.0)

    bed = (drone * swell * 0.42 + room * 0.10 + rain * wander * 0.07).astype(np.float32)
    # Soft-clamp to keep peaks inside ±0.85 so the sidechain doesn't duck too hard.
    bed = np.tanh(bed * 0.85) * 0.85
    return bed.astype(np.float32)


def write_fallback_bed(path: Path, duration_seconds: float, *, seed: int = 0xC001,
                       mood: str = "") -> Path:
    """Synthesise the demo bed to a wav file ffmpeg can ingest.

    Returns the path written. Render never calls this directly: it expects a
    real file from MUSIC_DIR. This helper exists only so option 2 can be
    exercised end-to-end before any music is licensed.
    """
    bed = synthesize_ambient_bed(duration_seconds, seed=seed, mood=mood)
    return write_wav(path, bed)


def credit_for(track: Path) -> str | None:
    """Attribution line for a track, from an optional `<track>.json` sidecar.

    Keyed on the file so the credit travels with the audio:

        {"title": "...", "artist": "...", "license": "CC-BY 4.0", "url": "..."}

    Returns None when there is no sidecar, which is the correct answer for CC0/"no attribution"
    libraries and for the synthesised bed.
    """
    sidecar = track.with_suffix(track.suffix + ".json")
    if not sidecar.exists():
        return None
    try:
        import json
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not read %s (%s)", sidecar, exc)
        return None
    try:
        return MUSIC_NOTE.format(**{k: meta.get(k, "") for k in
                                    ("title", "artist", "license", "url")}).strip()
    except (KeyError, IndexError):
        return None


def resolve_music(part_num: int, duration_seconds: float, *, bed_path: Path,
                  seed: int = 0xC001, mood: str = "") -> tuple[Path, bool]:
    """Pick this part's track (mood-matched when possible), or synthesise the
    fallback bed when none are licensed.

    Returns (path, is_fallback). The flag lets the caller skip an attribution line for the
    generated bed, which needs no credit.
    """
    track = pick_music(part_num, mood=mood)
    if track is not None:
        return track, False
    return write_fallback_bed(bed_path, duration_seconds, seed=seed, mood=mood), True
