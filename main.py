"""CLI: python main.py [--render-only] [--from-plan PLAN.json]"""
import argparse
import logging
from pathlib import Path

from factory import render_from_plan, run

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Cloud Anime Shorts Factory")
    ap.add_argument("--render-only", action="store_true", help="render locally, skip YouTube upload")
    ap.add_argument("--plan-only", action="store_true",
                    help="plan + score only; print the scorecard, generate no images/TTS")
    ap.add_argument("--from-plan", type=Path, default=None,
                    help="render-only from an existing plan.json (skips LLM + image API calls + upload)")
    ap.add_argument("--frames-dir", type=Path, default=Path("build/frames"),
                    help="directory of panel PNGs for --from-plan (or output dir for generated frames)")
    ap.add_argument("--voice-wav", type=Path, default=None,
                    help="optional pre-recorded narration WAV (24kHz mono) for --from-plan")
    ap.add_argument("--voice", default=None, help="Override TTS voice (e.g. en-US-AndrewNeural, en-US-SteffanNeural, am_michael)")
    ap.add_argument("--tts-backend", choices=("auto", "edge", "kokoro", "synthetic"), default="auto",
                    help="TTS backend when using --from-plan without --voice-wav")
    ap.add_argument("--out", type=Path, default=Path("output_short.mp4"), help="output MP4 path")
    ap.add_argument("--size", default="1080x1920", help="output WxH (e.g. 1080x1920 or 540x960)")
    ap.add_argument("--fps", type=int, default=30, help="output frame rate (default 30)")
    ap.add_argument("--no-foley", action="store_true", help="disable KOMA ONE procedural cut foley")
    a = ap.parse_args()
    if a.from_plan is not None:
        w, h = (int(x) for x in a.size.lower().split("x", 1))
        render_from_plan(
            a.from_plan,
            frames_dir=a.frames_dir,
            out=a.out,
            voice_wav=a.voice_wav,
            tts_backend=a.tts_backend,
            voice=a.voice,
            size=(w, h),
            fps=a.fps,
            foley=not a.no_foley,
        )
    else:
        run(render_only=a.render_only, plan_only=a.plan_only, out=a.out, frames_dir=a.frames_dir)
