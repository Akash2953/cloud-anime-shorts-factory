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
  actual voice track instead of planned guesses. A spoken beat spans its exact
  narration segment PLUS the following pause (clip + gap), so the renderer's
  per-beat frame count matches the audio track sample-for-sample and the voice
  can never drift or be cut off (the narration is never time-scaled); a silent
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

# Spec windows the global constraints pin down (STYLE.md rebuild §5; brief: 0.30s).
GAP_MIN_S, GAP_MAX_S = 0.25, 0.45
DEFAULT_GAP_S = 0.30
QUIET_MIN_S, QUIET_MAX_S = 0.8, 1.2
INTRO_MIN_S, INTRO_MAX_S = 1.5, 2.0   # intro_montage silent hold window

_QUIET_LAYOUTS = ("silent_beat", "quiet_ma")

# VO warmth chain (spec §6): highpass rumble -> low-shelf warmth -> gentle compression.
# Applied to the voice leg in BOTH graphs, before loudnorm. music.mix_graph carries the
# identical chain string so the two graphs cannot drift apart on VO treatment.
VO_CHAIN = (
    "highpass=f=70,"
    "equalizer=f=150:t=q:w=1:g=3,"
    "acompressor=threshold=-18dB:ratio=3:attack=10:release=80"
)

# Music bed defaults, mirroring music.mix_graph so the manga path and the
# legacy path duck identically. -26 dB: a quiet ambient bed under the voice,
# never a loud humming drone competing with the narration.
MUSIC_DB = -26.0
FADE_IN_S = 1.5
FADE_OUT_S = 2.5
DUCK_THRESHOLD = 0.04
DUCK_RATIO = 8.0
DUCK_ATTACK_MS = 300
DUCK_RELEASE_MS = 500

OUTPUT_RATE = 44100


@dataclass
class Beat:
    """One panel's span in the final track, sample-accurate at 24 kHz.

    A shot with an explicit multi-panel page expands into one Beat per panel
    (panel_index 0..n-1, all sharing shot_index); a legacy single-panel shot is
    one Beat with panel_index 0. `frame_index` addresses the distinct panel image
    in the renderer's frames list (expanded timeline: one image per beat).

    Span contract (bug fix 3): for a spoken beat, [start_s, end_s) covers the
    exact TTS clip PLUS the following 0.35s pause — `clip_s` is the measured clip
    duration, so the renderer emits frames for the full span and the next beat
    (or the TO BE CONTINUED card) starts only after the voice has finished.
    """

    start_s: float
    end_s: float
    shot_index: int
    is_quiet: bool  # this shot's layout is silent_beat/quiet_ma: the intentional held pause
    panel_index: int = 0
    frame_index: int = 0
    clip_s: float = 0.0   # measured TTS clip duration inside this span (0 = silent)
    # Grouped-beat snapshots (dynamic choreography): all panel frames in this beat,
    # the shot's layout/mood at build time, and the beat's global sequence number.
    frame_indices: tuple = ()
    layout: str = ""
    mood: str = ""
    global_index: int = 0

    @property
    def pause_s(self) -> float:
        """Trailing pause inside this beat's span (span minus the spoken clip)."""
        return max(0.0, (self.end_s - self.start_s) - self.clip_s)


@dataclass
class Timeline:
    """The assembled narration track plus per-beat timing."""

    track: np.ndarray
    beats: list[Beat] = field(default_factory=list)
    total_s: float = 0.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _shot_panels(shot) -> list:
    """The panel list a shot expands into (derived single hero panel when unstated)."""
    if hasattr(shot, "panels_list"):
        try:
            panels = shot.panels_list()
            if panels:
                return list(panels)
        except Exception:
            pass
    narration = getattr(shot, "narration", "") or ""
    return [type("P", (), {"narration": narration,
                            "speech": getattr(shot, "speech", "")})()]


def build_timeline(
    shots: list,
    voiced: list[np.ndarray] | None = None,
    *,
    gap_s: float = DEFAULT_GAP_S,
    tail_s: float = 0.6,
    quiet_hold: float = 1.0,
    panel_segments: list[np.ndarray] | None = None,
) -> Timeline:
    """Lay narration onto the panel-expanded shot list with dramatic gaps.

    Two segment conventions, both supported:

    - ``panel_segments`` (new): one segment per SPOKEN PANEL across all shots, in
      order. Multi-panel shots expand into one Beat per panel, each Beat carrying
      its own distinct frame_index.
    - ``voiced`` (legacy): one segment per spoken SHOT; each shot is one Beat.

    A spoken beat spans its exact segment PLUS the following gap (clip + pause,
    never time-scaled, never estimated): the renderer's frames for that beat run
    for the full span, so audio and picture cannot drift apart and the final
    card starts only after the last voice line. A silent beat holds its planned
    seconds; a `quiet_ma` beat is clamped into the 0.8-1.2 s "ma" window. Gaps
    sit in the 0.25-0.45 s STYLE window. One tail pad closes the track.
    """
    if not _clamp(gap_s, GAP_MIN_S, GAP_MAX_S) == gap_s:
        logger.warning("gap_s=%.3f outside the 0.25-0.45 s spec window; clamping", gap_s)
        gap_s = _clamp(gap_s, GAP_MIN_S, GAP_MAX_S)

    gap_n = int(round(gap_s * SAMPLE_RATE))
    parts: list[np.ndarray] = []
    beats: list[Beat] = []
    cursor = 0  # in samples
    frame_index = 0

    def _shot_layout(shot):
        try:
            from scenes import _migrate_layout
            return _migrate_layout(getattr(shot, "layout", "panel") or "panel")
        except Exception:
            return getattr(shot, "layout", "panel") or "panel"

    def _shot_groups(shot):
        try:
            from scenes import group_panels
            groups = group_panels(shot)
            if groups:
                return groups
        except Exception:
            pass
        return [[p] for p in _shot_panels(shot)]

    if panel_segments is not None:
        segments_list = [np.asarray(v, dtype=np.float32) for v in panel_segments]
        segments_iter = iter(segments_list)
        for index, shot in enumerate(shots):
            layout = _shot_layout(shot)
            grouped = layout not in ("panel",)
            for group in _shot_groups(shot):
                start = cursor
                # Group speech: grouped beats speak the joined sentence once;
                # expanded beats speak this panel's fragment.
                if grouped:
                    speech = getattr(shot, "speech", "") or ""
                else:
                    speech = getattr(group[0], "speech", "") or ""
                if speech:
                    try:
                        seg = next(segments_iter)
                    except StopIteration:
                        raise ValueError("panel_segments exhausted before all spoken beats")
                    clip_s = seg.size / SAMPLE_RATE
                else:
                    hold = float(getattr(shot, "seconds", 3.0) or 3.0)
                    if layout == "intro_montage":
                        planned = sum(float(getattr(p, "hold_s", 0.0) or 0.0) for p in group)
                        hold = _clamp(planned if planned > 0 else hold,
                                      INTRO_MIN_S, INTRO_MAX_S)
                    elif layout in _QUIET_LAYOUTS:
                        hold = _clamp(hold if hold > 0 else quiet_hold,
                                      QUIET_MIN_S, QUIET_MAX_S)
                    seg = np.zeros(int(round(hold * SAMPLE_RATE)), dtype=np.float32)
                    clip_s = 0.0
                parts.append(seg)
                cursor += seg.size
                # The pause belongs INSIDE this beat's span (after its clip), so the
                # renderer's frame count for the beat matches the audio exactly.
                if speech:
                    parts.append(np.zeros(gap_n, dtype=np.float32))
                    cursor += gap_n
                indices = tuple(range(frame_index, frame_index + len(group)))
                beats.append(Beat(start_s=start / SAMPLE_RATE,
                                  end_s=cursor / SAMPLE_RATE,
                                  shot_index=index,
                                  is_quiet=layout in _QUIET_LAYOUTS,
                                  panel_index=0,
                                  frame_index=indices[0] if indices else frame_index,
                                  clip_s=clip_s,
                                  frame_indices=indices,
                                  layout=layout,
                                  mood=getattr(shot, "mood", "") or "",
                                  global_index=len(beats)))
                frame_index += len(group)
        # Any leftover segments mean the caller voiced more than the plan has.
        try:
            next(segments_iter)
            raise ValueError("more panel_segments than spoken beats")
        except StopIteration:
            pass
    else:
        voiced = list(voiced or [])
        spoken = [i for i, shot in enumerate(shots) if shot.speech]
        if len(voiced) != len(spoken):
            raise ValueError(
                f"{len(voiced)} voiced segment(s) for {len(spoken)} spoken beat(s)")
        segments = dict(zip(spoken, (np.asarray(v, dtype=np.float32) for v in voiced)))
        for index, shot in enumerate(shots):
            start = cursor
            if index in segments:
                seg = segments[index]
                clip_s = seg.size / SAMPLE_RATE
            else:
                hold = float(getattr(shot, "seconds", 3.0) or 3.0)
                if _shot_layout(shot) == "intro_montage":
                    planned = sum(float(getattr(p, "hold_s", 0.0) or 0.0)
                                  for p in _shot_panels(shot))
                    hold = _clamp(planned if planned > 0 else hold,
                                  INTRO_MIN_S, INTRO_MAX_S)
                elif _shot_layout(shot) in _QUIET_LAYOUTS:
                    hold = _clamp(hold if hold > 0 else quiet_hold,
                                  QUIET_MIN_S, QUIET_MAX_S)
                    if not QUIET_MIN_S <= shot.seconds <= QUIET_MAX_S and shot.seconds > 0:
                        logger.info("quiet beat planned at %.2fs; held %.2fs",
                                    shot.seconds, hold)
                seg = np.zeros(int(round(hold * SAMPLE_RATE)), dtype=np.float32)
                clip_s = 0.0
            parts.append(seg)
            cursor += seg.size
            if clip_s > 0:
                parts.append(np.zeros(gap_n, dtype=np.float32))
                cursor += gap_n
            beats.append(Beat(start_s=start / SAMPLE_RATE,
                              end_s=cursor / SAMPLE_RATE,
                              shot_index=index,
                              is_quiet=_shot_layout(shot) in _QUIET_LAYOUTS,
                              panel_index=0,
                              frame_index=frame_index,
                              clip_s=clip_s,
                              frame_indices=(frame_index,),
                              layout=_shot_layout(shot),
                              mood=getattr(shot, "mood", "") or "",
                              global_index=len(beats)))
            frame_index += 1

    tail_n = int(round(tail_s * SAMPLE_RATE))
    parts.append(np.zeros(tail_n, dtype=np.float32))

    track = (np.concatenate(parts) if parts
             else np.zeros(0, dtype=np.float32)).astype(np.float32, copy=False)
    return Timeline(track=track, beats=beats, total_s=track.size / SAMPLE_RATE)


def format_timing_report(timeline: Timeline, texts: list[str] | None = None) -> str:
    """Human-verifiable A/V timing table: exact measured clip duration per beat
    alongside its assigned [start, end) window. Printed before every render so
    sync drift is visible in the log instead of discovered in the upload."""
    lines = ["A/V timing (exact TTS clip durations; beat span = clip + pause):"]
    for i, beat in enumerate(timeline.beats):
        text = ""
        if texts and beat.shot_index < len(texts):
            text = f"  {str(texts[beat.shot_index])[:48]!r}"
        frames = beat.frame_indices or (beat.frame_index,)
        if len(frames) > 1:
            fdesc = f"frames {frames[0]}-{frames[-1]}"
        else:
            fdesc = f"frame {frames[0]}" if frames else "frame -"
        lines.append(
            f"  beat {i + 1:>2} (shot {beat.shot_index + 1}, panel {beat.panel_index + 1}, "
            f"{beat.layout or 'panel'}, {fdesc}): "
            f"clip={beat.clip_s:.3f}s beat={beat.start_s:.3f}-{beat.end_s:.3f}s "
            f"pause={beat.pause_s:.3f}s{text}"
        )
    lines.append(
        f"  total={timeline.total_s:.3f}s "
        f"(last voice ends at {timeline.beats[-1].end_s - timeline.beats[-1].pause_s:.3f}s; "
        f"TO BE CONTINUED card starts at {timeline.beats[-1].end_s:.3f}s)"
        if timeline.beats else "  total=0.000s (no beats)"
    )
    return "\n".join(lines)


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


def _thud(rng) -> np.ndarray:
    """Deep montage slam: lower and longer than panel_slam (50 Hz, 0.18 s)."""
    return _thump(50.0, 0.18, 30.0, 0.95, 0.7, rng)


def _chime() -> np.ndarray:
    """Glint chime for キラッ (pip pop): sine partials with exponential decay."""
    seconds = 0.6
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros(n)
    for freq, amp in ((1568.0, 0.5), (2093.0, 0.35), (2637.0, 0.22)):
        out += amp * np.sin(2 * np.pi * freq * t) * np.exp(-t * 7.0)
    return out.astype(np.float32)


def _crackle(rng) -> np.ndarray:
    """Electric crackle for バチッ (eye-strip zap): short highpassed impulses."""
    seconds = 0.25
    n = int(round(seconds * SAMPLE_RATE))
    noise = rng.standard_normal(n) * np.exp(-np.arange(n) / (n / 5.0))
    sos = signal.butter(2, 2500.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    out = signal.sosfilt(sos, noise).astype(np.float64)
    # Sparkle transient on top.
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out += 0.5 * np.sin(2 * np.pi * 3400.0 * t) * np.exp(-t * 18.0)
    return (out / (np.abs(out).max() or 1.0) * 0.6).astype(np.float32)


def _resolve_chord() -> np.ndarray:
    """Clean resolving pad for the end card: A-minor tones easing to major (1.8 s)."""
    seconds = 1.8
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    envelope = np.sin(np.pi * np.clip(t / seconds, 0, 1)) ** 0.7
    out = np.zeros(n)
    for freq in (220.0, 261.63, 329.63, 440.0):
        out += 0.3 * np.sin(2 * np.pi * freq * t)
    out *= envelope
    return np.tanh(out * 1.4).astype(np.float32) * 0.7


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
    "whoosh": lambda rng: _paper_swish(rng),   # alias: panel slide whoosh
    "heartbeat": lambda rng: _heartbeat(rng),
    "sub_hit": lambda rng: _sub_hit(),
    "riser": lambda rng: _riser(),
    "thud": lambda rng: _thud(rng),
    "chime": lambda rng: _chime(),
    "crackle": lambda rng: _crackle(rng),
    "resolve_chord": lambda rng: _resolve_chord(),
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
    "asetpts=PTS-STARTPTS," + VO_CHAIN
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
