"""Manga renderer + mandatory mix tests. Run from repo root: python -m pytest tests/ -q"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


class TestPresets(unittest.TestCase):
    def test_genre_mappings(self):
        self.assertEqual(factory.genre_preset("Horror"), {"genre": "Horror", "spot": "#DC143C",
                                                         "particles": "ash", "mood": "dark_pulse"})
        self.assertEqual(factory.genre_preset("Sci-Fi")["spot"], "#19C2D8")
        self.assertEqual(factory.genre_preset("Sci-Fi")["particles"], "sparks")
        t = factory.genre_preset("Mystery")
        self.assertEqual((t["spot"], t["particles"], t["mood"]), ("#E8930C", "rain", "noir_bass"))
        self.assertEqual(len(factory.GENRE_PRESETS), 10)  # top-10 anime genres
        self.assertEqual(factory.genre_preset("Comedy")["spot"], "#FFC400")
        self.assertEqual(factory.genre_preset("Slice of Life")["spot"], "#7FB069")
        self.assertEqual(factory.genre_preset("Action")["particles"], "sparks")

    def test_fantasy_azure_or_gold_deterministic(self):
        a = factory.genre_preset("Fantasy", "Alpha").__getitem__("spot")
        self.assertIn(a, ("#2E7CF6", "#E8A317"))
        self.assertEqual(a, factory.genre_preset("Fantasy", "Alpha")["spot"])
        self.assertEqual(factory.genre_preset("Fantasy", "Alpha")["particles"], "embers")

    def test_unknown_genre_inferred(self):
        self.assertEqual(factory.genre_preset("bogus", "a haunted attic ghost story")["genre"], "Horror")
        self.assertEqual(factory.genre_preset("")["genre"], "Mystery")
        self.assertEqual(factory.genre_preset("bogus", "a dragon and a magic sword quest")["genre"], "Fantasy")

    def test_voice_map_covers_all_genres(self):
        for genre in factory.GENRE_PRESETS:
            for gender in ("male", "female", "neutral"):
                plan = factory.Plan("T", "c", [], genre=genre, protagonist_gender=gender)
                self.assertIn(factory.voice_for_plan(plan, factory.Config()), factory.VOICE_MAP.values())


class TestAudioMix(unittest.TestCase):
    def test_bed_ducked_25db_under_speech(self):
        voice = np.repeat(np.sin(np.arange(factory.SAMPLE_RATE) / factory.SAMPLE_RATE * 440) * 0.3,
                          1).astype(np.float32)
        bed = factory.synth_bed("dark_pulse", 1.0)
        gain = factory._duck_gain(voice, bed)
        db = 20 * np.log10((_rms(bed * gain) + 1e-12) / (_rms(voice) + 1e-12))
        self.assertTrue(-21 <= db <= -18, db)  # theory mix target -19.5dB

    def test_foley_spikes_at_beat_starts(self):
        durations = [1.0, 1.0, 1.0]
        foley = factory.synth_foley(durations, climax_idx=1)
        sr = factory.SAMPLE_RATE
        for start in (0.0, 1.0, 2.0):
            seg = foley[int(start * sr):int(start * sr) + sr // 10]
            self.assertGreater(_rms(seg), 0.05, start)
        quiet = foley[int(0.8 * sr):int(0.9 * sr)]  # between slam and midpoint whoosh tail
        climax = _rms(foley[sr:sr + sr // 10])
        normal = _rms(foley[sr // 10:2 * sr // 10])
        self.assertGreater(climax, normal)

    def test_build_mix_never_silent_and_voice_present(self):
        clips = [np.sin(np.arange(factory.SAMPLE_RATE // 2) / factory.SAMPLE_RATE * 220).astype(np.float32) * 0.3] * 2
        mixed, durs = factory.build_mix(clips, "noir_bass")
        self.assertEqual(len(durs), 2)
        self.assertGreater(_rms(mixed), 0.01)
        self.assertLessEqual(float(np.abs(mixed).max()), 0.9)


class TestBedAudibility(unittest.TestCase):
    def test_dark_beds_have_audible_midrange_energy(self):
        sr = factory.SAMPLE_RATE
        for mood in ("dark_pulse", "noir_bass"):
            bed = factory.synth_bed(mood, 3.0).astype(np.float64)
            spec = np.abs(np.fft.rfft(bed * np.hanning(len(bed)))) ** 2
            freqs = np.fft.rfftfreq(len(bed), 1 / sr)
            mid = float(spec[(freqs >= 150) & (freqs <= 4000)].sum() / spec.sum())
            self.assertGreater(mid, 0.25, (mood, mid))  # sub-150Hz-only beds are inaudible on phones

    def test_bed_audible_in_pause_windows_of_mix(self):
        sr = factory.SAMPLE_RATE
        t = np.arange(sr // 2) / sr
        clips = [(0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)] * 3
        mixed, _ = factory.build_mix(clips, "dark_pulse")
        voice_rms = _rms(mixed[:sr // 2])
        pause_rms = _rms(mixed[int(0.52 * sr):int(0.60 * sr)])  # beat-1 pause (0.5s clip + PAUSE_S pause)
        self.assertGreater(pause_rms, 0.002)
        db = 20 * np.log10(pause_rms / voice_rms)
        self.assertTrue(-30 <= db <= -10, db)  # sidechain recovers in pauses; bed still under speech


class TestMangaRender(unittest.TestCase):
    def _render(self, tmp: Path):
        plan = factory.Plan("The Voice She Sold", "a girl in a red coat", [
            factory.Shot("Mina sold her voice for 12 letters.", "a girl at a brass box", True),
            factory.Shot("The final letter arrived unsigned.", "an envelope", False),
        ], genre="Horror", hook_card="IT ATE MY MEMORIES")
        frames = []
        grad = np.tile(np.arange(540, dtype=np.uint8), (960, 1))
        for i in range(2):  # luminance ramp 0-255: ink posterizes most of it to grey, tints only shadows
            p = tmp / f"s{i}.png"
            Image.fromarray(np.stack([grad, grad, grad], axis=2)).save(p)
            frames.append(p)
        track = np.zeros(factory.SAMPLE_RATE * 2, dtype=np.float32)
        out = tmp / "clip.mp4"
        factory.render_video(plan, frames, track, [1.0, 1.0], out, size=(270, 480), fps=8)
        return out

    def _grab(self, mp4: Path, at: float, dest: Path):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(mp4),
                        "-frames:v", "1", str(dest)], check=True)
        return np.asarray(Image.open(dest).convert("RGB")).astype(int)

    def test_paper_ink_spot_and_hook_card(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = self._render(tmp)
            f0 = self._grab(out, 0.05, tmp / "f0.png")       # inside 0-1.8s flash (scaled: beat1)
            f1 = self._grab(out, 1.5, tmp / "f1.png")        # after flash: beat 2
            h, w = f0.shape[:2]
            # warm paper corners
            self.assertTrue(np.allclose(f0[2, 2], factory.PAPER, atol=12), f0[2, 2])
            # hook card present at t=0 in safe zone (y 230-1440 scaled), absent later.
            # accent crimson pixels in card band:
            band0 = f0[int(h * 0.12):int(h * 0.22), :int(w * 0.79)]
            band1 = f1[int(h * 0.12):int(h * 0.22), :int(w * 0.79)]
            exact0 = int(((np.abs(band0 - (220, 20, 60)) < 30).all(axis=2)).sum())
            exact1 = int(((np.abs(band1 - (220, 20, 60)) < 30).all(axis=2)).sum())
            self.assertGreater(exact0, 100, exact0)
            self.assertLess(exact1, exact0 * 0.3, (exact0, exact1))
            # panel is B&W ink + spot wash: many near-grey pixels, no raw pure-blue frame color
            panel = f1[int(h * 0.3):int(h * 0.55), int(w * 0.2):int(w * 0.8)]
            grey = (np.abs(panel[:, :, 0] - panel[:, :, 2]) < 12)
            self.assertGreater(float(grey.mean()), 0.3)
            # narration box above y=1440 scaled (0.75*h): bottom strip stays paper-colored
            self.assertTrue(np.allclose(f1[int(h * 0.97), w // 2], factory.PAPER, atol=25), f1[int(h * 0.97), w // 2])


class TestScreentoneAndAnimation(unittest.TestCase):
    def test_screentone_flat_grey_becomes_dots_not_uniform(self):
        out = np.asarray(factory._ink_panel(Image.new("RGB", (128, 128), (128, 128, 128)))).astype(int)
        self.assertTrue(bool((out[:, :, 0] == out[:, :, 2]).all()))  # pure B/W dots
        black_frac = float((out[:, :, 0] < 128).mean())
        self.assertTrue(0.2 < black_frac < 0.8, black_frac)  # dotted midtone, not flat grey

    def test_screentone_gradient_polarity(self):
        grad = np.tile(np.linspace(0, 255, 128).astype(np.uint8), (128, 1))
        out = np.asarray(factory._ink_panel(Image.fromarray(np.stack([grad] * 3, 2)))).astype(int)
        self.assertLess(float(out[:, :16, 0].mean()), 80)    # dark end stays black
        self.assertGreater(float(out[:, -16:, 0].mean()), 175)  # light end stays paper-white

    def _render3(self, tmp: Path):
        plan = factory.Plan("The Voice She Sold", "Mina", [
            factory.Shot("Mina sold her voice for 12 letters.", "box", True),
            factory.Shot("She grabbed the brake lever and ripped it backward.", "lever", True),
            factory.Shot("Now Mina writes, and her voice lives on.", "letter", False),
        ], genre="Horror", hook_card="IT ATE MY MEMORIES")
        grad = np.tile(np.arange(540, dtype=np.uint8), (960, 1))
        frames = []
        for i in range(3):
            p = tmp / f"s{i}.png"
            Image.fromarray(np.stack([grad] * 3, 2)).save(p)
            frames.append(p)
        factory.render_video(plan, frames, np.zeros(factory.SAMPLE_RATE * 4, dtype=np.float32),
                             [1.0, 2.0, 1.0], tmp / "c.mp4", size=(270, 480), fps=8)
        return tmp / "c.mp4"

    def test_ink_in_wipe_reveals_panel(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d); out = self._render3(tmp)
            def grab(at):
                p = tmp / f"g{at}.png"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(out),
                                "-frames:v", "1", str(p)], check=True)
                return np.asarray(Image.open(p).convert("RGB")).astype(int)
            h, w = 480, 270
            strip = lambda a: a[int(h * 0.3):int(h * 0.45), int(w * 0.05):int(w * 0.18)]
            paper_frac = lambda a: float((np.abs(strip(a) - factory.PAPER).sum(axis=2) < 60).mean())
            self.assertGreater(paper_frac(grab(0.0)), 0.8)   # panel not yet inked-in (left side)
            # revealed by mid-beat: ink dots cover far more than at t=0 (absolute level
            # varies with the per-tile crop variant; the drop is the ink-in signal)
            self.assertLess(paper_frac(grab(0.5)), paper_frac(grab(0.0)) - 0.2)

    def test_burst_split_lines_on_climax_beat(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d); out = self._render3(tmp)
            p = tmp / "burst.png"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2.6", "-i", str(out),
                            "-frames:v", "1", str(p)], check=True)
            arr = np.asarray(Image.open(p).convert("RGB")).astype(int)
            h, w = arr.shape[:2]
            panel = arr[int(h * 0.15):int(h * 0.60), int(w * 0.1):int(w * 0.9)]
            col_means = panel.mean(axis=(0, 2))
            self.assertLess(float(col_means.min()), 70)  # a solid ink split line exists late in the beat


if __name__ == "__main__":
    unittest.main()
