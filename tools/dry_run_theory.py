"""Local dry-run render of one Jujutsu Kaisen theory Short — NO upload, NO API keys.

Builds a synthetic 5-beat plan (~105 words / ~40s), procedural panel art, and
speech-shaped tone clips, renders through the real factory.render_video +
build_mix (124 BPM theory bed), then verifies duration/streams with ffprobe
and extracts 8 keyframes for visual inspection.

Usage: python3 tools/dry_run_theory.py [--full] [--out DIR]
  default: 540x960 @15fps (fast sanity); --full: 1080x1920 @30fps (production size)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory

BEATS = [
    "Sukuna was never one person in Chapter 1.",                                  # B1 hook (8w)
    "Chapter 1 calls the finger a cursed object, never a human body.",            # B2 clue
    "The narrator separates the vessel from the name twice in two chapters.",     # B2 clue
    "The name predates the boy it possessed in that shrine.",                     # B3 deduction
    "The vessel answers a second voice buried inside his own head.",              # B3 deduction
    "That reframes the heart swap in Chapter 2 completely for everyone.",         # B3/B4 turn
    "Two identities hid in one cursed object all along.",                         # B4 punch 1
    "The boy was just the door it opened.",                                       # B4 punch 2
    "Gege never shows us the original body, ever.",                               # B4 punch 3
    "Did Gege plan Sukuna from Chapter 1, or is this a reach?",                   # B5 debate
]


def _panel(i: int, path: Path) -> None:
    """Procedural source art: grey washes + pure-red blob (must snap to #DA291C)."""
    rng = np.random.default_rng(100 + i)
    base = np.tile(np.linspace(60, 230, 720).astype(np.uint8), (1280, 1))
    if i % 3 == 1:
        base = base.T.copy()[:1280, :720] if base.T.shape[0] >= 1280 else base
        base = np.resize(base, (1280, 720))
    img = Image.fromarray(np.stack([base] * 3, 2)).convert("RGB")
    d = ImageDraw.Draw(img)
    d.ellipse([300, 420, 560, 680], fill=(255, 0, 0))          # saturated red -> vermilion
    d.rectangle([80 + i * 30, 900, 640, 960], fill=(20, 20, 20))
    for k in range(9):                                          # hatching / speedline-ish strokes
        y = 120 + k * 90 + (i * 13) % 40
        d.line([(60, y), (660, y + 120)], fill=(10, 10, 10), width=5)
    d.ellipse([180 + (i * 47) % 300, 200, 380 + (i * 47) % 300, 400], outline=(15, 15, 15), width=8)
    if i == 0:  # Beat-1 character figure: full head + hair in the upper third, clear headroom above
        d.ellipse([270, 150, 450, 330], fill=(245, 245, 245), outline=(10, 10, 10), width=10)  # head
        d.pieslice([255, 120, 465, 260], start=180, end=360, fill=(15, 15, 15))                # hair
        d.ellipse([320, 225, 345, 250], fill=(10, 10, 10))                                     # eye L
        d.ellipse([375, 225, 400, 250], fill=(10, 10, 10))                                     # eye R
        d.rectangle([240, 330, 480, 520], fill=(30, 30, 30))                                   # shoulders
    img.save(path)


def _voice_like(words: int, i: int) -> np.ndarray:
    """Syllable-shaped AM tone burst sized to the line (stand-in for Kokoro)."""
    dur = max(0.6, words / 2.6)
    n = int(dur * factory.SAMPLE_RATE)
    t = np.arange(n) / factory.SAMPLE_RATE
    rng = np.random.default_rng(50 + i)
    car = np.sin(2 * np.pi * (150 + i * 12) * t) + 0.4 * np.sin(2 * np.pi * 330 * t)
    env = np.abs(np.sin(2 * np.pi * 4.5 * t + rng.random())) ** 1.5
    env *= np.minimum(1.0, np.minimum(t / 0.05, np.maximum(0.0, dur - t) / 0.05))
    return (car * env * 0.35).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="1080x1920 @30fps production size")
    ap.add_argument("--out", type=Path, default=Path("dry_run"))
    a = ap.parse_args()
    size, fps = ((1080, 1920), 30) if a.full else ((540, 960), 15)
    a.out.mkdir(parents=True, exist_ok=True)
    frames_dir = a.out / "frames"; frames_dir.mkdir(exist_ok=True)
    shots = [factory.Shot(b, f"symbolic panel {i}", i == 0) for i, b in enumerate(BEATS)]
    plan = factory.Plan("Sukuna Was NEVER One Person", "original sorcerer silhouette, markings, dark coat",
                        shots, genre="Mystery", hook_card="NEVER ONE PERSON", source_id="curated-sukuna-never-one",
                        visual_subject={"anime_title": "Jujutsu Kaisen", "character_name": "Sukuna",
                                        "character_visual_spec": "wild spiked hair, facial markings, dark high-collar coat"},
                        tts_pronunciation_map={"Sukuna": "Soo-koo-nah", "Gege": "Geh-geh"})
    print("score:", json.dumps(factory.score_script(plan)["overall"]))
    frames = []
    for i in range(len(BEATS)):
        p = frames_dir / f"shot_{i:02d}.png"; _panel(i, p); frames.append(p)
        frames[-1] = p
        # run source art through the production halftone pass, as make_images does
        hal = factory.halftone_manga_filter(Image.open(p).convert("RGB")); hal.save(p)
    clips = [_voice_like(len(b.split()), i) for i, b in enumerate(BEATS)]
    track, durations = factory.build_mix(clips, "theory")
    out = a.out / "theory_short.mp4"
    factory.render_video(plan, frames, track, durations, out, size=size, fps=fps)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(out)],
        capture_output=True, text=True, check=True).stdout)
    dur = float(probe["format"]["duration"])
    kinds = [s["codec_type"] for s in probe["streams"]]
    print(f"duration={dur:.1f}s streams={kinds} size={size} fps={fps} words={sum(len(b.split()) for b in BEATS)}")
    assert 30 <= dur <= 55 and "video" in kinds and "audio" in kinds, (dur, kinds)
    kf = a.out / "keyframes"; kf.mkdir(exist_ok=True)
    for k in range(8):
        at = dur * (k + 0.5) / 8
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{at:.2f}", "-i", str(out),
                        "-frames:v", "1", str(kf / f"frame_{k:02d}.png")], check=True)
    print(f"wrote {out} + 8 keyframes in {kf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
