"""The pre-render gate: every panel must have a real, distinct, portrait image.

A missing, tiny, blank or cloned frame used to render as a dashed-empty page at
the climax. The gate refuses to render instead.
"""

import unittest

import numpy as np
from PIL import Image


def _write(tmp_path, name, color, size=(400, 600)):
    p = tmp_path / name
    Image.new("RGB", size, color).save(p)
    return p


def _noise(tmp_path, name, seed=0):
    arr = np.random.default_rng(seed).integers(0, 255, (600, 400, 3), dtype=np.uint8)
    p = tmp_path / name
    Image.fromarray(arr).save(p)
    return p


class TestFrameGate(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = Path(tempfile.mkdtemp())

    def test_a_missing_frame_is_reported(self):
        from frame_gate import validate_frames
        gaps = validate_frames([self.tmp / "nope.png"])
        assert gaps and "missing" in gaps[0].lower()

    def test_a_blank_cream_frame_is_reported(self):
        from frame_gate import validate_frames
        p = _write(self.tmp, "blank.png", (244, 240, 230))
        gaps = validate_frames([p])
        assert gaps and "blank" in gaps[0].lower()

    def test_two_identical_frames_in_one_beat_are_reported(self):
        from frame_gate import validate_frames
        a = _noise(self.tmp, "a.png", seed=1)
        b = self.tmp / "b.png"
        b.write_bytes(a.read_bytes())
        gaps = validate_frames([a, b], beats=[(0, 0), (0, 1)])
        assert gaps and "identical" in gaps[0].lower()

    def test_a_good_frame_passes(self):
        from frame_gate import validate_frames
        p = _noise(self.tmp, "good.png", seed=2)
        assert validate_frames([p]) == []

    def test_a_landscape_frame_is_reported(self):
        from frame_gate import validate_frames
        p = _write(self.tmp, "wide.png", (120, 120, 120), size=(600, 400))
        gaps = validate_frames([p])
        assert gaps and "portrait" in gaps[0].lower()

    def test_assert_raises_with_the_bad_panels_named(self):
        from frame_gate import assert_frames_valid
        with self.assertRaises(RuntimeError) as err:
            assert_frames_valid([self.tmp / "nope.png"])
        self.assertIn("missing", str(err.exception).lower())


if __name__ == "__main__":
    unittest.main()
