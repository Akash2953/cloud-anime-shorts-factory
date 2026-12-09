"""End-of-render verification gate (Task 6).

Probes a finished short with ffprobe and checks the invariants the upload depends on:
a 1080x1920 24 fps H.264 video stream, a stereo AAC audio stream, and video/audio
durations that agree within 0.1 s (the frame-count rule in manga_renderer).

Usage:
    python tools/verify_render.py output_short.mp4

Exit code 0 when every check passes, 1 otherwise. Prints one PASS/FAIL line per check
plus the captured values, so a failing run says *which* invariant broke.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path


def probe_streams(path: Path) -> dict:
    """Run ffprobe and return the parsed JSON document."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"ffprobe failed on {path}: {out.stderr.strip()[:200]}")
    return json.loads(out.stdout)


def _stream(streams: list[dict], codec_type: str) -> dict | None:
    for s in streams:
        if s.get("codec_type") == codec_type:
            return s
    return None


def check_duration(seconds: float | None, *, tol_s: float = 0.1) -> bool:
    """A stream duration is usable when it exists and is positive."""
    return seconds is not None and math.isfinite(seconds) and seconds > 0


def verify(path: Path) -> tuple[bool, list[str]]:
    """Check *path* against the short's publish invariants.

    Returns (all_passed, report_lines).
    """
    lines: list[str] = []
    try:
        doc = probe_streams(path)
    except (RuntimeError, json.JSONDecodeError) as exc:
        return False, [f"FAIL probe: {exc}"]

    streams = doc.get("streams") or []
    fmt = doc.get("format") or {}
    video = _stream(streams, "video")
    audio = _stream(streams, "audio")

    def record(ok: bool, label: str, detail: str) -> None:
        lines.append(f"{'PASS' if ok else 'FAIL'} {label}: {detail}")

    # --- video stream -------------------------------------------------------
    if video is None:
        record(False, "video stream", "no video stream found")
        v_dur = a_dur = None
    else:
        w, h = video.get("width"), video.get("height")
        record((w, h) == (1080, 1920), "resolution", f"{w}x{h}, expected 1080x1920")
        record(video.get("codec_name") == "h264", "video codec",
               f"{video.get('codec_name')}, expected h264")
        fps_raw = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
        try:
            num, den = fps_raw.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        record(abs(fps - 24.0) < 0.5, "frame rate", f"{fps:.2f} fps, expected 24")
        v_dur = float(video["duration"]) if video.get("duration") else None

    # --- audio stream -------------------------------------------------------
    if audio is None:
        record(False, "audio stream", "no audio stream found")
        a_dur = None
        v_dur = float(video["duration"]) if video and video.get("duration") else None
    else:
        record(audio.get("codec_name") == "aac", "audio codec",
               f"{audio.get('codec_name')}, expected aac")
        ch = audio.get("channels")
        record(ch == 2, "audio channels", f"{ch}, expected 2 (stereo)")
        sr = audio.get("sample_rate")
        record(str(sr) == "44100", "sample rate", f"{sr}, expected 44100")
        a_dur = float(audio["duration"]) if audio.get("duration") else None

    # --- A/V duration agreement ----------------------------------------------
    fmt_dur = float(fmt["duration"]) if fmt.get("duration") else None
    if v_dur is not None and a_dur is not None:
        delta = abs(v_dur - a_dur)
        record(delta < 0.1, "A/V duration sync",
               f"video {v_dur:.3f}s vs audio {a_dur:.3f}s (delta {delta:.3f}s, tol 0.1s)")
    else:
        record(False, "A/V duration sync",
               f"missing durations (video={v_dur}, audio={a_dur})")
    if fmt_dur is not None:
        lines.append(f"INFO container duration: {fmt_dur:.3f}s")

    ok = all(line.startswith(("PASS", "INFO")) for line in lines)
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else Path("output_short.mp4")
    if not path.exists():
        print(f"FAIL exists: {path} not found")
        return 1
    ok, lines = verify(path)
    for line in lines:
        print(line)
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
