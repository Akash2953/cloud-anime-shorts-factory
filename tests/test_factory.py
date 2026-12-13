"""State fingerprinting, narration joining, and duplicate-prevention contracts."""

import unittest
from state import compute_fingerprint, parse_state, save_state


class TestNarrationJoin(unittest.TestCase):
    """`audio.join_with_gaps` is deleted; the same join contract now lives in
    `audio_mixer.build_timeline` (legacy per-shot `voiced` convention)."""

    def test_gaps_and_cue_times(self):
        import numpy as np
        from audio import SAMPLE_RATE
        from audio_mixer import build_timeline
        from scenes import Shot

        def shot(text):
            return Shot(narration=text, shot_size="medium", place="a rooftop",
                        action="she waits", story_object="no object",
                        narrative_role="build_tension")

        shots = [shot("First line spoken."), shot("Second line spoken.")]
        segs = [np.ones(SAMPLE_RATE, dtype=np.float32),      # 1.0s
                np.ones(SAMPLE_RATE * 2, dtype=np.float32)]  # 2.0s
        tl = build_timeline(shots, segs)   # default gap 0.30 (inside each span), tail 0.6
        self.assertEqual([round(b.start_s, 6) for b in tl.beats], [0.0, 1.30])
        self.assertAlmostEqual(tl.total_s, (1 + 0.30) + (2 + 0.30) + 0.6, places=3)   # 4.20
        self.assertAlmostEqual(len(tl.track) / SAMPLE_RATE, 4.20, places=3)


class TestShortsFactory(unittest.TestCase):
    def test_fingerprint(self):
        fp1 = compute_fingerprint("hello", ["url1", "url2"])
        fp2 = compute_fingerprint("hello", ["url1", "url2"])
        fp3 = compute_fingerprint("world", ["url1", "url2"])
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)
        self.assertTrue(fp1.startswith("hash32:"))

    def test_state_persistence(self):
        st = {"processed": ["hash32:123"], "daily": {"2026-11-07": {"uploads": 1}}}
        raw = save_state(st)
        parsed = parse_state(raw)
        self.assertEqual(parsed, st)


if __name__ == "__main__":
    unittest.main()
