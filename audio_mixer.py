"""Audio timeline, foley and final mix graph for the manga-panels renderer.

Why this module exists (the pacing contract it replaces): the old loose joiner
(`audio.join_with_gaps`) left a 0.35 s breath between every spoken line, so a
13-beat short spent over four seconds on nothing, and the only "timing" the
renderer had was each still's planned duration — the panels and the voice drifted
apart because nothing tied a frame to the moment its narration landed.

This module tightens that to one contract:

- **Tight gaps.** Consecutive beats sit `gap_s` (0.12 s, inside the 0.10-0.15 s
  spec window) apart, spoken or silent alike.
- **Timestamps.** Every beat — spoken or silent — gets a `Beat` entry whose
  start/end are sample-accurate at 24 kHz, so the renderer can cut panels to the
  actual voice track instead of planned guesses. A spoken beat lasts exactly its
  narration segment (the narration is never time-scaled to fit a plan); a silent
  beat holds its planned `seconds`, with a `quiet_ma` beat clamped into the
  0.8-1.2 s "ma" (held emotional pause) window.
- **Foley at exact timestamps.** Sound cues are synthesized in NumPy (no sample
  packs, no licensing) and placed at the timestamp the storyboard named, so a
  panel slam lands on the cut it belongs to. A riser *ends* at its timestamp:
  it is the 1.5 s of tension rising *into* the beat, so it starts 1.5 s earlier.
- **One final graph.** `mix_final` returns the ffmpeg filter_complex string that
  mixes the pre-summed voice+foley wav with sidechain-ducked music and lands the
  short at -14 LUFS, 44.1 kHz stereo — the format the encode step consumes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from audio import SAMPLE_RATE

logger = logging.getLogger(__name__)

# Spec windows the global constraints pin down.
GAP_MIN_S, GAP_MAX_S = 0.10, 0.15
QUIET_MIN_S, QUIET_MAX_S = 0.8, 1.2

# Music bed defaults, mirroring music.mix_graph so the manga path and the
# legacy path duck identically.
MUSIC_DB = -18.0
FADE_IN_S = 1.5
FADE_OUT_S = 2.5
DUCK_THRESHOLD = 0.04
DUCK_RATIO = 8.0
DUCK_ATTACK_MS = 300
DUCK_RELEASE_MS = 500

OUTPUT_RATE = 44100


@dataclass
class Beat:
    """One shot's span in the final track, sample-accurate at 24 kHz."""

    start_s: float
    end_s: float
    shot_index: int
    is_quiet: bool  # this shot's layout == "quiet_ma": the intentional held pause


@dataclass
class Timeline:
    """The assembled narration track plus per-beat timing."""

    track: np.ndarray
    beats: list[Beat] = field(default_factory=list)
    total_s: float = 0.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def build_timeline(
    shots: list,
    voiced: list[np.ndarray],
    *,
    gap_s: float = 0.12,
    tail_s: float = 0.6,
    quiet_hold: float = 1.0,
) -> Timeline:
    """Lay the spoken segments onto the full shot list with tight gaps.

    `voiced` holds the narration segments for the spoken beats, in spoken order
    (the same zip convention as `orchestrator.beat_track`: spoken beats are
    `shots` whose `.speech` is non-empty). Every shot — spoken or silent —
    becomes a `Beat`, so the renderer can time panels to the whole timeline.

    A spoken beat lasts exactly its segment (never time-scaled). A silent beat
    holds its planned `shot.seconds`; a `quiet_ma` beat is clamped into the
    0.8-1.2 s window (`quiet_hold` stands in when the plan stated no duration).
    One `tail_s` pad closes the track.
    """
    if not _clamp(gap_s, GAP_MIN_S, GAP_MAX_S) == gap_s:
        logger.warning("gap_s=%.3f outside the 0.10-0.15 s spec window; clamping", gap_s)
        gap_s = _clamp(gap_s, GAP_MIN_S, GAP_MAX_S)

    spoken = [i for i, shot in enumerate(shots) if shot.speech]
    if len(voiced) != len(spoken):
        raise ValueError(
            f"{len(voiced)} voiced segment(s) for {len(spoken)} spoken beat(s)")

    gap_n = int(round(gap_s * SAMPLE_RATE))
    parts: list[np.ndarray] = []
    beats: list[Beat] = []
    cursor = 0  # in samples

    segments = dict(zip(spoken, (np.asarray(v, dtype=np.float32) for v in voiced)))
    for index, shot in enumerate(shots):
        if index:  # the gap belongs before every beat but the first
            parts.append(np.zeros(gap_n, dtype=np.float32))
            cursor += gap_n
        start = cursor
        if index in segments:
            seg = segments[index]
        else:
            hold = shot.seconds
            if shot.layout == "quiet_ma":
                # The intentional "ma": a held pause, never a flash and never a
                # dead stretch. The plan's seconds are honoured when they land
                # in the window; `quiet_hold` stands in for an unstated one.
                hold = _clamp(hold if hold > 0 else quiet_hold, QUIET_MIN_S, QUIET_MAX_S)
                if not QUIET_MIN_S <= shot.seconds <= QUIET_MAX_S and shot.seconds > 0:
                    logger.info("quiet_ma beat planned at %.2fs; held %.2fs",
                                shot.seconds, hold)
            seg = np.zeros(int(round(hold * SAMPLE_RATE)), dtype=np.float32)
        parts.append(seg)
        cursor += seg.size
        beats.append(Beat(start_s=start / SAMPLE_RATE,
                          end_s=cursor / SAMPLE_RATE,
                          shot_index=index,
                          is_quiet=shot.layout == "quiet_ma"))

    tail_n = int(round(tail_s * SAMPLE_RATE))
    parts.append(np.zeros(tail_n, dtype=np.float32))

    track = (np.concatenate(parts) if parts
             else np.zeros(0, dtype=np.float32)).astype(np.float32, copy=False)
    return Timeline(track=track, beats=beats, total_s=track.size / SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Foley: exact-timestamp sound cues, synthesized in NumPy.

def _thump(freq_hz: float, seconds: float, decay: float, amp: float,
           noise: float, rng) -> np.ndarray:
    """A damped low sine with a noise transient on its front edge."""
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    tone = amp * np.sin(2 * np.pi * freq_hz * t) * np.exp(-t * decay)
    transient = np.zeros(n)
    edge = max(1, int(0.012 * SAMPLE_RATE))
    transient[:edge] = noise * rng.standard_normal(edge) * np.exp(
        -np.arange(edge) / (edge / 3.0))
    return (tone + transient).astype(np.float32)


def _panel_slam(rng) -> np.ndarray:
    return _thump(60.0, 0.10, 45.0, 0.9, 0.6, rng)


def _heartbeat(rng) -> np.ndarray:
    one = _thump(55.0, 0.16, 30.0, 0.8, 0.15, rng)
    second = _thump(48.0, 0.16, 30.0, 0.7, 0.15, rng)
    gap = np.zeros(int(0.18 * SAMPLE_RATE), dtype=np.float32)
    out = np.concatenate([one, gap, second])
    return out


def _sub_hit() -> np.ndarray:
    seconds = 0.8
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    return (0.9 * np.sin(2 * np.pi * 40.0 * t) * np.exp(-t * 4.0)).astype(np.float32)


def _paper_swish(rng) -> np.ndarray:
    """Band-passed noise whose passband sweeps upward: the page-turn cue."""
    seconds = 0.25
    n = int(round(seconds * SAMPLE_RATE))
    noise = rng.standard_normal(n)
    # Ten overlapping slices, each band-passed a little higher than the last,
    # crossfaded into one continuous sweep.
    bands = 10
    window = max(8, n // bands)
    out = np.zeros(n, dtype=np.float64)
    for i in range(bands):
        lo, hi = 400.0 * (1.0 + i), 400.0 * (2.0 + i)
        sos = signal.butter(2, [lo, min(hi, SAMPLE_RATE / 2 - 200.0)],
                             btype="bandpass", fs=SAMPLE_RATE, output="sos")
        chunk = signal.sosfilt(sos, noise).astype(np.float64)
        start = int(i * (n - window) / max(1, bands - 1))
        fade = np.hanning(window)
        out[start:start + window] += chunk[:window] * fade
    envelope = np.hanning(n) ** 0.5  # soft in, soft out: paper, not a click
    return (out * envelope / (np.abs(out).max() or 1.0) * 0.35).astype(np.float32)


def _riser() -> np.ndarray:
    """200 -> 2000 Hz over 1.5 s, rising in volume into the beat it ends on."""
    seconds = 1.5
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    freq = 200.0 + (2000.0 - 200.0) * (t / seconds) ** 2
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    amp = 0.05 + 0.45 * (t / seconds) ** 2  # quiet start, arrives hard
    return (amp * np.sin(phase)).astype(np.float32)


_FOLEY_SYNTH = {
    "panel_slam": lambda rng: _panel_slam(rng),
    "paper_swish": lambda rng: _paper_swish(rng),
    "heartbeat": lambda rng: _heartbeat(rng),
    "sub_hit": lambda rng: _sub_hit(),
    "riser": lambda rng: _riser(),
}


def foley(timeline: Timeline, *, sfx_events: list[tuple[float, str]],
          seed: int = 0xF01E) -> np.ndarray:
    """Render the sound cues onto a silent bed the length of the track.

    Each event is `(timestamp_s, name)`. The cue *starts* at its timestamp,
    except `riser`, which *ends* there (it is the lead-in, so it begins 1.5 s
    earlier, clamped at the track start). Unknown names are ignored, not
    crashed on: a storyboard naming a cue this renderer cannot synthesize
    must not take the render down.
    """
    out = np.zeros(timeline.track.size, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for timestamp, name in sfx_events:
        synth = _FOLEY_SYNTH.get(name)
        if synth is None:
            logger.warning("Unknown foley event %r at %.2fs; ignored", name, timestamp)
            continue
        cue = synth(rng)
        if name == "riser":
            start = int(round(timestamp * SAMPLE_RATE)) - cue.size
        else:
            start = int(round(timestamp * SAMPLE_RATE))
        start = max(0, start)  # a riser that would start before the track is clamped
        end = min(out.size, start + cue.size)
        if start >= out.size:
            logger.warning("Foley event %r at %.2fs is past the end; skipped",
                          name, timestamp)
            continue
        length = end - start
        if length < cue.size and name == "riser" and start == 0:
            cue = cue[cue.size - length:]  # keep the arrival, drop the oldest lead-in
        out[start:end] += cue[:length]
    return out


# ---------------------------------------------------------------------------
# Final mix: the ffmpeg graph the encode step consumes.

_VOICE_STEREO = (
    "aresample={rate},pan=stereo|c0=c0|c1=c0,apad,atrim=0:duration={dur:.3f},"
    "asetpts=PTS-STARTPTS"
)

_VOICE_ONLY_GRAPH = (
    "[1:a]" + _VOICE_STEREO + ","
    "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
)

_MIXED_GRAPH = (
    "[1:a]" + _VOICE_STEREO + ",asplit=2[voice][key];"
    "[2:a]aresample={rate},aloop=loop=-1:size=2e9,atrim=0:duration={dur:.3f},"
    "afade=t=in:st=0:d={fade_in:.2f},"
    "afade=t=out:st={fade_out_start:.3f}:d={fade_out:.2f},"
    "volume={music_db}dB[mix];"
    "[mix][key]sidechaincompress=threshold={thf}:ratio={ratio}:"
    "attack={atk}:release={rel}[ducked];"
    "[voice][ducked]amix=inputs=2:dropout_transition=0:normalize=0,"
    "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
)


def mix_final(
    voice: np.ndarray,
    foley_track: np.ndarray,
    music_path: Path | None,
    total_s: float,
) -> str:
    """The ffmpeg `-filter_complex` graph for the finished short.

    Input indices follow the manga pipe layout (manga_renderer._build_ffmpeg_cmd):
    input 0 is the rawvideo pipe, input 1 is the pre-mixed voice+foley wav
    (24 kHz mono) the caller writes by summing `voice` and `foley_track`, and
    input 2 (mixed graph only) is the music file. The voice is resampled to
    44.1 kHz and panned to stereo, the music is looped, trimmed, faded and
    ducked under the voice via `sidechaincompress`, the two are mixed with
    `normalize=0` (so the narration does not drop 6 dB for having a bed), and
    `loudnorm` lands the short at -14 LUFS. Without music the graph is the
    voice alone through the same resample/stereo/loudnorm chain.

    Returns only the graph string; `total_s` is the track's real length, which
    is what the music loop and fades are cut to.
    """
    voice = np.asarray(voice, dtype=np.float32)
    foley_track = np.asarray(foley_track, dtype=np.float32)
    duration = max(total_s, 0.1)

    # apad without a trim makes an infinite stream and amix never finishes, so
    # the padded voice is trimmed to the total exactly like the music loop.
    stereo = _VOICE_STEREO.format(rate=OUTPUT_RATE, dur=duration)

    if music_path is None:
        return _VOICE_ONLY_GRAPH.format(rate=OUTPUT_RATE, dur=duration)

    fade_out = max(0.1, min(FADE_OUT_S, duration / 3))
    return _MIXED_GRAPH.format(
        rate=OUTPUT_RATE, dur=duration,
        fade_in=FADE_IN_S, fade_out=fade_out,
        fade_out_start=max(0.0, duration - fade_out),
        music_db=MUSIC_DB, thf=DUCK_THRESHOLD, ratio=DUCK_RATIO,
        atk=DUCK_ATTACK_MS, rel=DUCK_RELEASE_MS,
    )
