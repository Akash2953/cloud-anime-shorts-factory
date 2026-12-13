"""CLI: python main.py [--render-only]"""
import argparse
import logging

from factory import run

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Cloud Anime Shorts Factory (rewrite)")
    ap.add_argument("--render-only", action="store_true", help="render, skip YouTube upload")
    ap.add_argument("--plan-only", action="store_true",
                    help="plan + score only; print the scorecard, generate no images/TTS")
    a = ap.parse_args()
    run(render_only=a.render_only, plan_only=a.plan_only)
