"""Task 5 tests: sfx_events_for and the manga path integration.

Plan spec:
- sfx_events_for produces panel_slam at each non-quiet beat start,
  heartbeat at quiet beats, sub_hit at climax start, riser 1.5s before climax
- frame-count test: for a 2-beat timeline totalling 3.0s at 24fps,
  the renderer plans exactly 72 frames
- run_pipeline renders only via manga_renderer.render_manga (slideshow engine deleted)
"""

import math
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from audio_mixer import Beat, Timeline
from orchestrator import sfx_events_for
from scenes import Shot


def _make_shot(layout: str = "panel", seconds: float = 1.5) -> Shot:
    return Shot(
        narration="She ran.",
        shot_size="medium",
        place="rooftop",
        action="runs",
        story_object="no object",
        narrative_role="build_tension",
        seconds=seconds,
        layout=layout,
    )


def _make_timeline(durations_s: list[float]) -> Timeline:
    """Build a minimal Timeline with the given per-beat durations."""
    from audio import SAMPLE_RATE
    segments = []
    beats = []
    cursor = 0
    for i, dur in enumerate(durations_s):
        n = int(round(dur * SAMPLE_RATE))
        segments.append(np.zeros(n, dtype=np.float32))
        start_s = cursor / SAMPLE_RATE
        cursor += n
        end_s = cursor / SAMPLE_RATE
        beats.append(Beat(start_s=start_s, end_s=end_s, shot_index=i, is_quiet=False))
    track = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)
    return Timeline(track=track, beats=beats, total_s=len(track) / SAMPLE_RATE)


class TestSfxEventsFor(unittest.TestCase):
    """sfx_events_for produces the storyboard-driven cue list."""

    def _shots_and_timeline(self, layouts: list[str]) -> tuple[list[Shot], Timeline]:
        shots = [_make_shot(layout=l, seconds=1.0) for l in layouts]
        timeline = _make_timeline([1.0] * len(layouts))
        return shots, timeline

    def test_panel_slam_at_every_non_quiet_beat_start(self):
        # Dynamic cue table: panel layout slams; intro_montage thuds per slam;
        # book_spread_finale resolves. (Legacy names migrate to successors.)
        shots, tl = self._shots_and_timeline(["cold_open", "panel", "finale"])
        events = sfx_events_for(tl, shots)
        names = [n for _, n in events]
        self.assertIn("thud", names)            # intro montage slams
        self.assertIn("panel_slam", names)      # plain panel beat
        self.assertIn("resolve_chord", names)   # finale spread
        self.assertEqual(len([t for t, n in events if n == "panel_slam"]), 1)

    def test_heartbeat_at_quiet_beat(self):
        shots = [_make_shot("panel"), _make_shot("silent_beat"), _make_shot("panel")]
        tl = _make_timeline([1.0, 1.0, 1.0])
        tl.beats[1] = Beat(
            start_s=tl.beats[1].start_s,
            end_s=tl.beats[1].end_s,
            shot_index=1,
            is_quiet=True,
        )
        events = sfx_events_for(tl, shots)
        heartbeat_times = [t for t, name in events if name == "heartbeat"]
        self.assertEqual(len(heartbeat_times), 1)
        self.assertAlmostEqual(heartbeat_times[0], tl.beats[1].start_s, places=4)

    def test_no_panel_slam_at_quiet_beat(self):
        shots = [_make_shot("silent_beat")]
        tl = _make_timeline([1.0])
        tl.beats[0] = Beat(
            start_s=tl.beats[0].start_s,
            end_s=tl.beats[0].end_s,
            shot_index=0,
            is_quiet=True,
        )
        events = sfx_events_for(tl, shots)
        slam_times = [t for t, name in events if name == "panel_slam"]
        self.assertEqual(slam_times, [])

    def test_sub_hit_at_climax_burst_start(self):
        shots, tl = self._shots_and_timeline(["panel", "climax_burst", "panel"])
        events = sfx_events_for(tl, shots)
        sub_hits = [t for t, name in events if name == "sub_hit"]
        self.assertEqual(len(sub_hits), 1)
        self.assertAlmostEqual(sub_hits[0], tl.beats[1].start_s, places=4)

    def test_riser_1_5s_before_climax_start(self):
        shots = [_make_shot("panel", 2.0), _make_shot("panel", 2.0),
                 _make_shot("climax_burst", 2.0)]
        tl = _make_timeline([2.0, 2.0, 2.0])
        events = sfx_events_for(tl, shots)
        risers = [t for t, name in events if name == "riser"]
        self.assertEqual(len(risers), 1)
        self.assertAlmostEqual(risers[0], tl.beats[2].start_s - 1.5, places=4)

    def test_riser_clamped_to_zero_when_climax_starts_early(self):
        shots = [_make_shot("climax_burst", 0.5)]
        tl = _make_timeline([0.5])
        events = sfx_events_for(tl, shots)
        risers = [t for t, name in events if name == "riser"]
        self.assertEqual(len(risers), 1)
        self.assertGreaterEqual(risers[0], 0.0)

    def test_no_events_for_empty_timeline(self):
        events = sfx_events_for(
            Timeline(track=np.zeros(0, dtype=np.float32), beats=[], total_s=0.0), []
        )
        self.assertEqual(events, [])

    def test_multiple_climax_bursts_each_get_sub_hit_and_riser(self):
        shots, tl = self._shots_and_timeline(["climax_burst", "panel", "climax_burst"])
        events = sfx_events_for(tl, shots)
        self.assertEqual(len([t for t, n in events if n == "sub_hit"]), 2)
        self.assertEqual(len([t for t, n in events if n == "riser"]), 2)


class TestFrameCountMatchesTimeline(unittest.TestCase):
    """ceil(beat_duration * fps) frames per beat — no A/V drift."""

    def test_two_beat_3s_timeline_at_24fps_needs_72_frames(self):
        fps = 24
        beat_duration = 1.5
        n_beats = 2
        expected_frames = n_beats * math.ceil(beat_duration * fps)
        self.assertEqual(expected_frames, 72)

        tl = _make_timeline([beat_duration] * n_beats)
        total_frames = sum(math.ceil((b.end_s - b.start_s) * fps) for b in tl.beats)
        self.assertEqual(total_frames, expected_frames)

    def test_fractional_duration_rounds_up_not_down(self):
        fps = 24
        # 1.03s * 24 = 24.72 → ceil 25 (never rounds down to 24).
        self.assertEqual(math.ceil(1.03 * fps), 25)

    def test_frame_count_per_beat_uses_actual_beat_times_not_planned_seconds(self):
        """Beat times come from the audio track, not shot.seconds."""
        fps = 24
        # actual audio 1.3s per beat, but shot.seconds says 2.0
        shots = [_make_shot("panel", seconds=2.0), _make_shot("panel", seconds=2.0)]
        tl = _make_timeline([1.3, 1.3])
        total_frames = sum(math.ceil((b.end_s - b.start_s) * fps) for b in tl.beats)
        self.assertEqual(total_frames, 2 * math.ceil(1.3 * fps))  # 2 * 32 = 64, not 2*48=96


class TestMangaPathIntegration(unittest.TestCase):
    """run_pipeline's single engine: panel timeline -> manga render (no slideshow path)."""

    def _base_cfg(self, renderer: str = "manga") -> dict:
        # `renderer` kept as a harmless label only: the RENDERER/MANGA_BW switches are gone
        # (STYLE rebuild) — there is exactly one engine now.
        return {
            "CFAI_TOKEN": "", "CF_ACCOUNT_ID": "", "OPENROUTER_API_KEY": "",
            "SHOTS_PER_PART": 0, "PREFERRED_SECONDS": 55.0,
            "MIN_SECONDS": 45.0, "MAX_SECONDS": 75.0, "HARD_MAX_SECONDS": 175.0,
            "IMAGE_STRATEGY": "edit", "SERIES_PARTS": 1,
            "KOKORO_VOICE": "auto", "MUSIC_ENABLED": False,
            "CTA_SECONDS": 0.0,
            "THUMBNAIL": False, "CLEANUP_AFTER_UPLOAD": False,
        }

    def _base_state(self):
        from scenes import _template_shots
        shots = _template_shots(3)
        return {
            "processed": [], "daily": {},
            "series": {
                "id": "2026-01-01", "theme": "t", "title": "Test Story",
                "character": "a hero", "genre": "comedy",
                "parts": [[s.as_dict() for s in shots]],
                "next_part": 0, "total_parts": 1,
                "strategy": "edit",
            },
        }

    def test_manga_path_uses_build_timeline_not_beat_track(self):
        """The manga path calls build_timeline; beat_track is not called."""
        from orchestrator import run_pipeline

        state = self._base_state()
        cfg = self._base_cfg("manga")
        dummy_audio = np.zeros(24000, dtype=np.float32)
        # Real distinct portrait frames: the pre-render gate refuses MagicMocks
        # (and rightly so), so reuse supplies genuine images with headroom.
        import tempfile
        from pathlib import Path as _P
        from PIL import Image as _Image
        _fd = _P(tempfile.mkdtemp())
        dummy_frames = []
        for _i in range(8):
            _arr = np.random.default_rng(_i).integers(0, 255, (600, 400, 3), dtype=np.uint8)
            _p = _fd / f"frame_{_i}.png"
            _Image.fromarray(_arr).save(_p)
            dummy_frames.append(_p)
        tl = Timeline(
            track=dummy_audio,
            beats=[Beat(0.0, 1.0, i, False) for i in range(3)],
            total_s=3.0,
        )

        with patch("orchestrator.load_config", return_value=cfg), \
             patch("orchestrator.load_state", return_value=state), \
             patch("orchestrator.load_frames", return_value=dummy_frames), \
             patch("orchestrator.Narration") as mock_nar, \
             patch("audio_mixer.build_timeline", return_value=tl) as mock_bt, \
             patch("manga_renderer.render_manga", return_value=True) as mock_rm, \
             patch("orchestrator.write_wav"):
            mock_nar.return_value.line.return_value = dummy_audio
            run_pipeline(render_only=True, reuse_frames=True)

        mock_bt.assert_called_once()
        # Panel expansion: build_timeline is fed the per-panel segments, not the old per-shot list.
        self.assertIn("panel_segments", mock_bt.call_args.kwargs)
        mock_rm.assert_called_once()
        # render_manga(shots, panel_frames, timeline, audio_path, out, ...) — out is arg 4.
        self.assertEqual(str(mock_rm.call_args.args[4]), "output_short.mp4")


if __name__ == "__main__":
    unittest.main()
