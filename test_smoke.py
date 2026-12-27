"""Offline smoke: fake plan/images/TTS, real Pillow+ffmpeg render. Run: python -m pytest -q"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import factory


def _fake_plan(cfg):
    # STRONG-scoring fixture (see tests/test_story_scorer.py) so the score gate passes.
    lines = [
        "Mina sold her voice for 12 letters.",
        "At 3am the brass box on Harrow Lane clicked shut by itself.",
        "It held 12 only.",
        "Every letter bore her name in dark blue ink that morning before sunrise.",
        "None at all.",
        "Tomorrow she woke with no voice left at all that cold morning.",
        "She couldn't speak.",
        "Mina knocked 9 times on Harrow Lane's heavy brass door.",
        "The 9th knock opened it.",
        "Inside, 12 letters waited beside a knotted red ribbon.",
        "She burned the ribbon, kept the letters, and couldn't speak her name.",
        "Now Mina writes, and her voice lives in every letter she saved.",
    ]
    return factory.Plan("The Voice She Sold", "a girl in a red coat",
                        [factory.Shot(t, f"scene {i}", i % 3 == 0) for i, t in enumerate(lines)])


def _fake_images(plan, cfg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(len(plan.shots)):
        p = out_dir / f"shot_{i:02d}.png"
        Image.new("RGB", (270, 480), (40 + 60 * i, 80, 140)).save(p)
        paths.append(p)
    return paths


def _fake_tts(texts, voice):  # 0.5s sine per line
    t = np.arange(factory.SAMPLE_RATE // 2) / factory.SAMPLE_RATE
    return [0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32) for _ in texts]


class Smoke(unittest.TestCase):
    def test_parse_plan_rejects_garbage(self):
        with self.assertRaises(ValueError):
            factory.parse_plan('{"title":"x","shots":[]}')
        payload = json.dumps({
            "title": "T", "character": "c",
            "shots": [{"narration": f"Beat {i} keeps the tense story moving forward without any filler words at all.",
                       "image_prompt": "b"} for i in range(5)],
        })
        p = factory.parse_plan(f"```json\n{payload}\n```")
        self.assertEqual(p.title, "T")

    def test_track_pause_math(self):
        track, durs = factory.build_track([np.zeros(factory.SAMPLE_RATE, dtype=np.float32)] * 2)
        self.assertAlmostEqual(len(track) / factory.SAMPLE_RATE, sum(durs) - factory.PAUSE_S, places=3)

    def test_same_day_guard(self):
        st = {"published": [{"date": "2026-12-13", "title": "t", "video_id": "v"}]}
        self.assertTrue(factory.already_today(st, "2026-12-13"))
        self.assertFalse(factory.already_today(st, "2026-12-14"))

    def test_end_to_end_render(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "clip.mp4"
            factory.run(render_only=True, cfg=factory.Config(),
                        plan_fn=_fake_plan, image_fn=_fake_images, tts_fn=_fake_tts,
                        out=out, frames_dir=Path(d) / "frames", state_path=Path(d) / "state.json")
            # artefact must be a real playable mp4: video+audio streams, ~expected duration
            self.assertTrue(out.exists() and out.stat().st_size > 10_000)
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                    "stream=codec_type,width,height", "-show_entries", "format=duration",
                                    "-of", "json", str(out)], capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            info = json.loads(probe.stdout)
            kinds = {s["codec_type"] for s in info.get("streams", [])}
            self.assertIn("video", kinds); self.assertIn("audio", kinds)
            vid = next(s for s in info["streams"] if s["codec_type"] == "video")
            self.assertEqual((vid["width"], vid["height"]), (factory.W, factory.H))
            expected = 12 * 0.8  # 12 fake beats x (0.5s clip + 0.3s pause)
            self.assertTrue(expected * 0.7 < float(info["format"]["duration"]) < expected * 1.3,
                            info["format"]["duration"])


if __name__ == "__main__":
    unittest.main()
