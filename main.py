"""CLI: python main.py [--render-only]"""
import argparse
import logging

from factory import run

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Cloud Anime Shorts Factory (rewrite)")
    ap.add_argument("--render-only", action="store_true", help="render, skip YouTube upload")
    a = ap.parse_args()
    run(render_only=a.render_only)
