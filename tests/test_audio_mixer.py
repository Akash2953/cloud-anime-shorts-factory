"""audio_mixer: tight-gap timeline, exact-timestamp foley, final mix graph.

The contract under test:
- beats sit 0.25-0.45 s apart (STYLE window; default 0.35 s)
- a quiet_ma beat holds 0.8-1.2 s of intentional silence
- every beat (spoken or silent) is timed sample-accurately at 24 kHz
- foley events land at their exact timestamps, unknown names are ignored
- the final graph ducks music under the voice and lands at -14 LUFS stereo
"""

import unittest
from pathlib import Path

import numpy as np

from audio import SAMPLE_RATE
from audio_mixer import Beat, Timeline, build_timeline, foley, mix_final
from scenes import Shot


def sine(seconds: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    n = int(round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def spoken_shot(narration: str, **kw) -> Shot:
    return Shot(narration=narration, shot_size="medium", place="a rooftop",
                action="she waits", story_object="no object",
                narrative_role="build_tension", **kw)


def quiet_shot(seconds: float) -> Shot:
    return Shot(narration="none", shot_size="wide", place="the lantern garden",
                action="the city holds still", story_object="no object",
                narrative_role="emotional_beat", layout="quiet_ma",
                seconds=seconds)


def silent_shot(seconds: float, layout: str = "panel") -> Shot:
    return Shot(narration="none", shot_size="insert", place="a still frame",
                action="nothing moves", story_object="no object",
                narrative_role="evidence", layout=layout, seconds=seconds)


def window_rms(x: np.ndarray, start_s: float, end_s: float) -> float:
    a, b = int(start_s * SAMPLE_RATE), int(end_s * SAMPLE_RATE)
    seg = x[a:b]
    return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size else 0.0


class TestBuildTimeline(unittest.TestCase):
    def test_three_voiced_beats_with_style_gaps(self):
        shots = [spoken_shot(f"Beat {i} line of narration here.") for i in range(3)]
        voiced = [sine(1.0), sine(0.8), sine(1.2)]
        tl = build_timeline(shots, voiced)

        self.assertIsInstance(tl, Timeline)
        self.assertEqual(len(tl.beats), 3)
        for beat, seg in zip(tl.beats, voiced):
            self.assertIsInstance(beat, Beat)
            self.assertFalse(beat.is_quiet)
            # Span contract (bug fix 3): beat span = exact clip + 0.30s pause inside it.
            a = int(round(beat.start_s * SAMPLE_RATE))
            self.assertAlmostEqual(beat.clip_s, seg.size / SAMPLE_RATE, places=6)
            self.assertAlmostEqual(beat.end_s - beat.start_s,
                                   seg.size / SAMPLE_RATE + 0.30, places=6)
            self.assertTrue(np.allclose(tl.track[a:a + seg.size], seg, atol=1e-6))

        b0, b1, b2 = tl.beats
        # Beats tile back-to-back (pause lives inside each span, not between spans).
        self.assertAlmostEqual(b1.start_s, b0.end_s, places=6)
        self.assertAlmostEqual(b2.start_s, b1.end_s, places=6)
        for beat in tl.beats:
            self.assertGreaterEqual(beat.pause_s, 0.25)
            self.assertLessEqual(beat.pause_s, 0.45)

    def test_total_is_beats_plus_gaps_plus_tail(self):
        shots = [spoken_shot(f"Beat {i} narration.") for i in range(3)]
        voiced = [sine(1.0), sine(1.0), sine(1.0)]
        tl = build_timeline(shots, voiced, gap_s=0.35, tail_s=0.6)
        # Every spoken beat carries its pause inside its span: 3*(1.0+0.35) + tail.
        expected = 3 * (1.0 + 0.35) + 0.6
        self.assertAlmostEqual(tl.total_s, expected, places=6)
        self.assertEqual(tl.track.size, int(round(expected * SAMPLE_RATE)))

    def test_track_ends_with_the_tail_pad_of_silence(self):
        shots = [spoken_shot("One beat only, spoken.")]
        tl = build_timeline(shots, [sine(1.0)], tail_s=0.6)
        beat = tl.beats[0]
        tail = tl.track[int(round(beat.end_s * SAMPLE_RATE)):]
        self.assertEqual(tail.size, int(0.6 * SAMPLE_RATE))
        self.assertAlmostEqual(float(np.abs(tail).max()), 0.0, places=6)

    def test_quiet_beat_clamped_into_hold_window(self):
        shots = [spoken_shot("Opening line spoken."),
                 quiet_shot(seconds=0.2),
                 quiet_shot(seconds=5.0),
                 spoken_shot("Closing line spoken.")]
        voiced = [sine(1.0), sine(1.0)]
        tl = build_timeline(shots, voiced)
        quiet_beats = [b for b in tl.beats if b.is_quiet]
        self.assertEqual(len(quiet_beats), 2)
        for beat in quiet_beats:
            hold_samples = (int(round(beat.end_s * SAMPLE_RATE))
                            - int(round(beat.start_s * SAMPLE_RATE)))
            self.assertGreaterEqual(hold_samples, int(0.8 * SAMPLE_RATE))
            self.assertLessEqual(hold_samples, int(1.2 * SAMPLE_RATE))
            # the hold is silence in the track
            a, b = int(beat.start_s * SAMPLE_RATE), int(beat.end_s * SAMPLE_RATE)
            self.assertAlmostEqual(float(np.abs(tl.track[a:b]).max()), 0.0, places=6)

    def test_every_shot_gets_a_beat_in_order(self):
        shots = [spoken_shot("A spoken beat."),
                 quiet_shot(1.0),
                 silent_shot(2.0, layout="panel"),
                 spoken_shot("Another spoken beat.")]
        tl = build_timeline(shots, [sine(0.5), sine(0.5)])
        self.assertEqual(len(tl.beats), 4)
        self.assertEqual([b.shot_index for b in tl.beats], [0, 1, 2, 3])
        self.assertEqual([b.is_quiet for b in tl.beats], [False, True, False, False])
        # non-quiet silent beat holds its planned seconds
        third = tl.beats[2]
        self.assertAlmostEqual(third.end_s - third.start_s, 2.0, places=6)

    def test_beat_times_are_sample_accurate(self):
        shots = [spoken_shot("A."), silent_shot(1.0), spoken_shot("B.")]
        tl = build_timeline(shots, [sine(0.7), sine(0.7)])
        for beat in tl.beats:
            self.assertAlmostEqual(beat.start_s * SAMPLE_RATE,
                                   round(beat.start_s * SAMPLE_RATE), places=6)
            self.assertAlmostEqual(beat.end_s * SAMPLE_RATE,
                                   round(beat.end_s * SAMPLE_RATE), places=6)

    def test_voiced_count_mismatch_is_refused(self):
        shots = [spoken_shot("A."), spoken_shot("B.")]
        with self.assertRaises(ValueError):
            build_timeline(shots, [sine(0.5)])


class TestFoley(unittest.TestCase):
    def _timeline(self, seconds: float = 4.0) -> Timeline:
        shots = [spoken_shot("One long spoken beat.")]
        return build_timeline(shots, [sine(seconds)])

    def test_output_matches_track_length(self):
        tl = self._timeline()
        out = foley(tl, sfx_events=[(1.0, "panel_slam")])
        self.assertEqual(out.size, tl.track.size)
        self.assertEqual(out.dtype, np.float32)

    def test_panel_slam_lands_at_its_timestamp(self):
        tl = self._timeline()
        out = foley(tl, sfx_events=[(0.50, "panel_slam")])
        at = window_rms(out, 0.50, 0.60)
        before = window_rms(out, 0.00, 0.45)
        after = window_rms(out, 0.70, 1.50)
        self.assertGreater(at, 10 * max(before, 1e-9))
        self.assertLess(at, 50 * max(after, 1e-9) if after > 0 else float("inf"))
        self.assertGreater(at, 0.01)

    def test_every_event_type_is_audible(self):
        tl = self._timeline(8.0)
        events = [(1.0, "panel_slam"), (2.0, "paper_swish"),
                  (3.0, "heartbeat"), (4.0, "sub_hit"), (6.0, "riser")]
        out = foley(tl, sfx_events=events)
        for t, name in events:
            lo, hi = t, min(t + 1.0, 8.0)
            if name == "riser":
                lo, hi = max(0.0, t - 1.5), t + 0.05
            seg = out[int(lo * SAMPLE_RATE):int(hi * SAMPLE_RATE)]
            self.assertGreater(float(np.abs(seg).max()), 0.01,
                               f"{name} produced no energy")

    def test_riser_ends_at_its_timestamp(self):
        tl = self._timeline(4.0)
        out = foley(tl, sfx_events=[(3.0, "riser")])
        during = window_rms(out, 2.2, 2.95)
        before = window_rms(out, 0.0, 1.0)
        after = window_rms(out, 3.1, 3.9)
        self.assertGreater(during, 20 * max(before, 1e-9))
        self.assertLess(after, 0.2 * during)

    def test_unknown_event_names_are_ignored(self):
        tl = self._timeline()
        out = foley(tl, sfx_events=[(1.0, "mystery_boom"), (2.0, "panel_slam")])
        # the unknown event added nothing at its timestamp
        self.assertAlmostEqual(window_rms(out, 0.95, 1.15), 0.0, places=6)
        # the known one still landed (the slam is at 2.0)
        self.assertGreater(window_rms(out, 2.0, 2.1), 0.01)

    def test_event_past_the_end_is_skipped(self):
        tl = self._timeline(2.0)
        out = foley(tl, sfx_events=[(5.0, "panel_slam")])
        self.assertEqual(out.size, tl.track.size)


class TestMixFinal(unittest.TestCase):
    def test_the_ambient_bed_sits_at_minus_26_db(self):
        import audio_mixer
        self.assertEqual(audio_mixer.MUSIC_DB, -26.0)
    def _args(self, total: float = 10.0):
        voice = sine(total)
        fol = np.zeros_like(voice)
        return voice, fol, total

    def test_graph_with_music(self):
        voice, fol, total = self._args()
        graph = mix_final(voice, fol, Path("assets/music/track.wav"), total)
        self.assertIn("sidechaincompress", graph)
        self.assertIn("44100", graph)
        self.assertIn("loudnorm=I=-14", graph)
        self.assertIn("[aout]", graph)
        self.assertIn("normalize=0", graph)
        self.assertIn("aloop", graph)
        self.assertIn("TP=-1.5", graph)

    def test_graph_without_music_is_voice_only(self):
        voice, fol, total = self._args()
        graph = mix_final(voice, fol, None, total)
        self.assertIn("44100", graph)
        self.assertIn("loudnorm=I=-14", graph)
        self.assertIn("[aout]", graph)
        self.assertNotIn("sidechaincompress", graph)
        self.assertNotIn("aloop", graph)
        # Regression: _VOICE_STEREO once escaped the duration as {{dur:.3f}}, which
        # .format() emitted literally, so ffmpeg rejected the whole graph.
        self.assertNotIn("{", graph)
        self.assertNotIn("}", graph)
        self.assertIn(f"atrim=0:duration={total:.3f}", graph)
        # Voice is input 1 in the manga pipe layout (0 is the rawvideo pipe).
        self.assertIn("[1:a]", graph)

    def test_graph_references_both_inputs_by_index(self):
        voice, fol, total = self._args()
        graph = mix_final(voice, fol, Path("m.wav"), total)
        # Manga pipe layout: 0 = rawvideo pipe, 1 = voice wav, 2 = music file.
        self.assertIn("[1:a]", graph)
        self.assertIn("[2:a]", graph)

    def test_stereo_output(self):
        voice, fol, total = self._args()
        for music in (Path("m.wav"), None):
            graph = mix_final(voice, fol, music, total)
            self.assertIn("stereo", graph)


if __name__ == "__main__":
    unittest.main()
