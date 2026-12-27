"""Plumbing tests: gate boundaries, provider chains, upload/state, config, beds, ink.
Offline only (fakes/stubs at module seams). Run from repo root: python -m pytest tests/ -q"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory
from story_scorer import score_script

WEAK_BEATS = [
    "Today, in this video, we will explore the impossible truth about the mysterious ledger that nobody could ever explain to anyone at all.",
    "She walked slowly into the dark room and felt a presence watching her from somewhere that she could not quite identify at the time.",
    "He told her that a presence was there and that unspeakable things happened whenever the ledger opened itself during the night hours.",
]
STRONG_BEATS = [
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
PARSEABLE_BEATS = [f"Beat {i} keeps story moving forward." for i in range(12)]  # 72 words


def _plan(title, beats):
    return factory.Plan(title, "a girl in a red coat",
                        [factory.Shot(b, f"scene {i}", False) for i, b in enumerate(beats)])


def _score(overall, worst):
    dims = {"HOOK": worst, "PACING": 90, "BURSTINESS": 90, "SPECIFICITY": 90, "PACKAGING": 90}
    return {"overall": overall, "verdict": "STRONG", "weakest": "HOOK",
            "dimensions": {k: {"score": v, "detail": "d", "fix_hint": "f"} for k, v in dims.items()}}


def _png_bytes(color=(200, 40, 40)):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


class _StreamResponse:
    def __init__(self, lines, status_code=200):
        self.status_code = status_code
        self._lines = lines
        self.text = ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        return iter(self._lines)


def _plan_json():
    return json.dumps({"title": "The Voice She Sold", "genre": "Horror",
                       "hook_card": "IT ATE MY MEMORIES", "character": "Mina, red coat",
                       "shots": [{"narration": b, "image_prompt": "scene", "character": False}
                                 for b in PARSEABLE_BEATS]})


class TestGateBoundaries(unittest.TestCase):
    def test_boundaries(self):
        plan = _plan("T", STRONG_BEATS)
        factory.enforce_gate(plan, _score(70.0, 55))            # exactly at both thresholds: pass
        with self.assertRaises(RuntimeError):
            factory.enforce_gate(plan, _score(69.9, 90))        # overall just under
        with self.assertRaises(RuntimeError):
            factory.enforce_gate(plan, _score(95.0, 54))        # one dead dimension

    def test_gate_runs_before_any_generation_spend(self):
        calls = []
        def fake_plan(cfg):
            return _plan("The Glass Ledger", WEAK_BEATS)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                factory.run(render_only=True, cfg=factory.Config(plan_candidates=1),
                            plan_fn=fake_plan,
                            image_fn=lambda *a: calls.append("image"),
                            tts_fn=lambda *a: calls.append("tts"),
                            state_path=Path(d) / "state.json", out=Path(d) / "o.mp4",
                            frames_dir=Path(d) / "f")
        self.assertEqual(calls, [])


class TestImprovePlan(unittest.TestCase):
    def test_repair_exhaustion_call_count_and_best_retained(self):
        made, calls = [], []
        def gen(prompt, temp):
            calls.append(prompt)
            p = _plan("The Glass Ledger", WEAK_BEATS)
            made.append(p)
            return p
        plan, score = factory.improve_plan(factory.Config(plan_candidates=2), gen_fn=gen)
        self.assertEqual(len(calls), 2 + factory.REPAIR_ROUNDS)
        self.assertIs(plan, made[0])

    def test_failed_candidate_after_success_keeps_incumbent(self):
        state = {"n": 0}
        def gen(prompt, temp):
            state["n"] += 1
            if state["n"] > 1:
                raise RuntimeError("provider dead")
            return _plan("The Voice She Sold", STRONG_BEATS)
        plan, score = factory.improve_plan(factory.Config(plan_candidates=3), gen_fn=gen)
        self.assertEqual(plan.title, "The Voice She Sold")

    def test_gate_passing_candidate_beats_higher_scoring_gate_failing_one(self):
        # B: overall passes gate but scores lower than a dead-dimension A — B must win.
        a = _plan("The Glass Ledger", WEAK_BEATS)      # low overall, fails anyway; replaced below via score stub
        b = _plan("The Voice She Sold", STRONG_BEATS)
        seq = iter([a, b])
        # Force A to score high overall but with a dead dimension by stubbing score_script once.
        real = factory.score_script
        def fake_score(plan):
            if plan is a:
                s = _score(82.0, 45)
                s["verdict"] = "STRONG"
                return s
            return real(plan)
        with mock.patch.object(factory, "score_script", fake_score):
            plan, score = factory.improve_plan(factory.Config(plan_candidates=2),
                                               gen_fn=lambda prompt, temp: next(seq))
        self.assertIs(plan, b)


class TestProviderChains(unittest.TestCase):
    def test_plan_chain_falls_through_in_order(self):
        sentinel = _plan("The Voice She Sold", STRONG_BEATS)
        order = []
        def boom(name):
            def fn(cfg, prompt, temp):
                order.append(name)
                raise RuntimeError(f"{name} down")
            return fn
        def ok(cfg, prompt, temp):
            order.append("openrouter")
            return sentinel
        with mock.patch.object(factory, "_plan_antigravity", boom("antigravity")), \
             mock.patch.object(factory, "_plan_openrouter", ok), \
             mock.patch.object(factory, "_plan_agnes", boom("agnes")):
            self.assertIs(factory.plan_story(factory.Config()), sentinel)
        self.assertEqual(order, ["antigravity", "openrouter"])  # text sequence: AG -> OR -> Agnes

    def test_plan_chain_all_fail_lists_providers(self):
        def boom(cfg, prompt, temp):
            raise RuntimeError("down")
        with mock.patch.object(factory, "_plan_antigravity", boom), \
             mock.patch.object(factory, "_plan_openrouter", boom), \
             mock.patch.object(factory, "_plan_agnes", boom):
            with self.assertRaises(RuntimeError) as ctx:
                factory.plan_story(factory.Config())
        for n in ("antigravity", "openrouter", "agnes"):
            self.assertIn(n, str(ctx.exception))

    def test_openrouter_walks_models_past_429_and_stub(self):
        valid = _plan_json()
        def resp(status, payload=None, text=""):
            return SimpleNamespace(status_code=status, text=text,
                                   json=lambda: (_ for _ in ()).throw(ValueError("no json")) if payload is None else payload)
        seq = [resp(429, text="busy"),
               resp(200, {"choices": [{"message": {"content": "only three words"}}]}),
               resp(200, {"choices": [{"message": {"content": valid}}]})]
        cfg = factory.Config(openrouter_key="k", openrouter_models=("m1", "m2", "m3"))
        with mock.patch.object(factory.requests, "post", side_effect=lambda *a, **k: seq.pop(0)):
            plan = factory._plan_openrouter(cfg, "prompt", 0.9)
        self.assertEqual(plan.title, "The Voice She Sold")
        self.assertEqual(seq, [])

    def test_image_chain_is_antigravity_then_agnes_only(self):
        png = _png_bytes()
        self.assertFalse(hasattr(factory, "_or_image"))  # OpenRouter removed from image chain
        with mock.patch.object(factory, "_ag_image", side_effect=RuntimeError("ag down")), \
             mock.patch.object(factory, "_agnes_image", lambda cfg, p, r: png):
            self.assertEqual(factory._shot_image(factory.Config(), "p", b"ref"), png)

    def test_image_chain_rejects_non_image_bytes(self):
        png = _png_bytes()
        with mock.patch.object(factory, "_ag_image", return_value=b"<html>403 page</html>"), \
             mock.patch.object(factory, "_agnes_image", return_value=png):
            self.assertEqual(factory._shot_image(factory.Config(), "p", None), png)


class TestAntigravityAuth(unittest.TestCase):
    def test_ag_stream_sends_consumer_cli_headers(self):
        lines = [b'data: {"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}}']
        cfg = factory.Config(ag_refresh_token="r", ag_client_id="i", ag_project_id="p")
        with mock.patch.object(factory, "_ag_token", return_value="tok"), \
             mock.patch.object(factory.requests, "post", return_value=_StreamResponse(lines)) as post:
            body = factory._ag_stream(cfg, "gemini-helium-high", {"contents": []}, "agent", 60)
        headers = post.call_args.kwargs["headers"]
        self.assertTrue(headers["User-Agent"].startswith("antigravity/cli/1.6.2 "))
        self.assertEqual(headers["X-Aicode-Account-Track"], "consumer")
        self.assertEqual(factory._body_text(body), "ok")

    def test_plan_antigravity_tries_helium_then_hydrogen(self):
        valid = _plan_json()
        seen = []

        def fake_stream(cfg, model, request, request_type, timeout):
            seen.append(model)
            if model == "gemini-helium-high":
                raise RuntimeError("403")
            return {"candidates": [{"content": {"parts": [{"text": valid}]}}]}

        with mock.patch.object(factory, "_ag_stream", fake_stream):
            plan = factory._plan_antigravity(
                factory.Config(ag_text_model="gemini-helium-high,gemini-4-hydrogen-sonar"), "p", 0.9)
        self.assertEqual(seen, ["gemini-helium-high", "gemini-4-hydrogen-sonar"])
        self.assertEqual(plan.title, "The Voice She Sold")

    def test_plan_nim_parses_sse_delta(self):
        valid = _plan_json()
        lines = [f'data: {json.dumps({"choices": [{"delta": {"content": valid[:40]}}]})}'.encode(),
                 f'data: {json.dumps({"choices": [{"delta": {"content": valid[40:]}}]})}'.encode(),
                 b"data: [DONE]"]
        with mock.patch.object(factory.requests, "post", return_value=_StreamResponse(lines)) as post:
            plan = factory._plan_nim(factory.Config(nvidia_key="k"), "p", 0.9)
        self.assertEqual(plan.title, "The Voice She Sold")
        self.assertEqual(post.call_args.kwargs["json"]["model"], factory._NIM_MODELS[0]["model"])

    def test_plan_chain_falls_through_to_nim(self):
        sentinel = _plan("The Voice She Sold", STRONG_BEATS)

        def boom(cfg, prompt, temp):
            raise RuntimeError("down")

        with mock.patch.object(factory, "_plan_antigravity", boom), \
             mock.patch.object(factory, "_plan_openrouter", boom), \
             mock.patch.object(factory, "_plan_agnes", boom), \
             mock.patch.object(factory, "_plan_nim", lambda cfg, prompt, temp: sentinel):
            self.assertIs(factory.plan_story(factory.Config(nvidia_key="k")), sentinel)

    def test_load_config_strips_bom_from_secrets(self):
        env = {"NVIDIA_API_KEY": "\ufeffnim-key", "ANTIGRAVITY_TEXT_MODEL": "\ufeffgemini-helium-high"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = factory.load_config()
        self.assertEqual(cfg.nvidia_key, "nim-key")
        self.assertEqual(cfg.ag_text_model, "gemini-helium-high")


class TestCloneGuard(unittest.TestCase):
    def test_action_clone_retries_full_chain_when_other_providers_dead(self):
        def fake_named(cfg, prompt, reference, exclude=(), hero=False):
            if "Completely different" in prompt:
                if exclude:  # other providers quota-dead on the excluding retry
                    raise RuntimeError("429 quota exhausted")
                return "agnes", _png_bytes((0, 0, 200))  # same provider, new prompt: fresh frame
            return "agnes", _png_bytes((200, 0, 0))      # stubborn clone every normal call
        plan = factory.Plan("T", "Mina in a red coat", [
            factory.Shot("Mina waits at Harrow Lane in the rain.", "portrait of Mina", True),
            factory.Shot("Mina grabs the brake lever and rips it backward.", "Mina grabbing lever", True),
        ])
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(factory, "_shot_image_named", fake_named):
                paths = factory.make_images(plan, factory.Config(agnes_key="k"), Path(d))
            hashes = [p.read_bytes() for p in paths]
        self.assertNotEqual(hashes[0], hashes[1])


class TestQuotaLog(unittest.TestCase):
    def test_log_quotas_parses_buckets_and_skips_without_creds(self):
        cfg = factory.Config(ag_refresh_token="r", ag_client_id="i", ag_project_id="p")
        fake = SimpleNamespace(status_code=200, json=lambda: {"buckets": [
            {"modelId": "gemini-3.1-flash-image", "remainingFraction": 0.42, "resetTime": "2026-12-13T19:16:29Z"},
            {"modelId": "unrelated-model", "remainingFraction": 1}]})
        with mock.patch.object(factory, "_ag_token", return_value="tok"), \
             mock.patch.object(factory.requests, "post", return_value=fake) as post:
            factory._log_quotas(cfg)  # must not raise on the payload shape
        self.assertIn("retrieveUserQuota", post.call_args[0][0])
        factory._log_quotas(factory.Config())  # no credentials: silent no-op


class TestTheorySpec(unittest.TestCase):
    def test_spec_file_and_planner_injection(self):
        root = Path(__file__).resolve().parent.parent
        text = (root / "THEORY_SPEC.md").read_text(encoding="utf-8")
        self.assertIn("Canon-Contradiction Theory", text)
        self.assertIn("Sukuna Was NEVER One Person", text)
        self.assertIn("r/Jujutsushi", text)
        self.assertIn("#DA291C", text)
        self.assertIn("65–75", text)
        captured = {}

        def fake_ag(cfg, prompt, temp):
            captured["prompt"] = prompt
            return _plan("Sukuna Was NEVER One Person", STRONG_BEATS)

        with mock.patch.object(factory, "_plan_antigravity", fake_ag):
            factory.plan_story(factory.Config())
        self.assertIn("THEORY SPEC", captured["prompt"])
        self.assertIn("Canon-Contradiction", captured["prompt"])
        self.assertIn("symbolic objects", captured["prompt"])
        self.assertNotIn("Story seed for THIS attempt only", captured["prompt"])
        with mock.patch.object(factory, "_plan_antigravity", fake_ag):
            factory.plan_story(factory.Config(), prompt=captured["prompt"])
        self.assertEqual(captured["prompt"].count("THEORY SPEC"), 1)

    def test_image_prompts_are_rewritten_to_symbolic_ink(self):
        plan = factory.parse_plan(json.dumps({
            "title": "Sukuna Was NEVER One Person",
            "genre": "Mystery",
            "hook_card": "NEVER ONE PERSON",
            "character": "a pink-haired boy with tattoos",
            "shots": [
                {"narration": "Sukuna was never truly one person at all in the canon story.",
                 "image_prompt": "close-up of Sukuna's copyrighted face smiling",
                 "character": True},
                {"narration": "Chapter 1 already split the name in two across the old shrine.",
                 "image_prompt": "anime screenshot of a shrine",
                 "character": False},
                {"narration": "Did Gege plan this from Chapter 1, or is it really a reach?",
                 "image_prompt": "hands holding a split mask",
                 "character": False},
                {"narration": "The dark vessel carried a second voice that nobody heard clearly.",
                 "image_prompt": "two shadows on a wall diagram",
                 "character": False},
                {"narration": "Every careful fan missed the quiet clue hidden inside that first panel.",
                 "image_prompt": "open manga book with spine",
                 "character": False},
                {"narration": "The final panel reveals the split mask hidden beneath the old shrine floor.",
                 "image_prompt": "split mask under shrine stones",
                 "character": False},
            ],
        }))
        hero = plan.shots[0]  # hybrid: panel 1 = original stylized character, never named/copyrighted
        self.assertTrue(hero.character)
        self.assertIn("stylized seinen manga character illustration", hero.image_prompt.lower())
        self.assertNotIn("sukuna", hero.image_prompt.lower())
        self.assertNotIn("copyrighted", hero.image_prompt.lower())
        for shot in plan.shots[1:]:  # panels 2+: symbolic evidence only
            low = shot.image_prompt.lower()
            self.assertIn("symbolic", low)
            self.assertIn("#da291c", low)
            self.assertNotIn("anime screenshot of", low)
            self.assertFalse(shot.character)


class TestDigestInjection(unittest.TestCase):
    def test_plan_story_injects_digest_once(self):
        captured = {}
        def fake_ag(cfg, prompt, temp):
            captured["prompt"] = prompt
            return _plan("T", STRONG_BEATS)
        with mock.patch.object(factory, "_plan_antigravity", fake_ag):
            factory.plan_story(factory.Config())
        self.assertIn("STYLE DIGEST", captured["prompt"])
        self.assertIn("#F4F0E6", captured["prompt"])
        self.assertIn("intro_montage", captured["prompt"])
        # repair-shaped prompt already carrying the block must not double-inject
        with mock.patch.object(factory, "_plan_antigravity", fake_ag):
            factory.plan_story(factory.Config(), prompt=captured["prompt"])
        self.assertEqual(captured["prompt"].count("STYLE DIGEST"), 1)


class TestUpstreamTools(unittest.TestCase):
    def test_hook_formula_classification(self):
        from story_scorer import classify_hook
        self.assertTrue(classify_hook("Never delete Room 404 files or you will lose everything"))
        self.assertEqual(classify_hook("97% of people quit before video 30"), "The Statistic")

    def test_packaging_no_number_and_shared_hook_card(self):
        from story_scorer import score_plan
        r = score_plan("the silent thing", STRONG_BEATS)
        self.assertIn("no number", r["dimensions"]["PACKAGING"]["detail"])
        r2 = score_plan("The Voice She Sold", STRONG_BEATS, hook_card="SOLD VOICE")
        self.assertIn("repeats title words", r2["dimensions"]["PACKAGING"]["detail"])

    def test_vendored_swipe_and_retention_tools_run(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as d:
            data = [{"channel": "A", "title": t, "views": v, "url": "u"} for t, v in
                    [("97% of people quit before video 30", 400000), ("a", 10000), ("b", 12000), ("c", 11000)]]
            data += [{"channel": "B", "title": "x", "views": v, "url": "u"} for v in (5000, 6000, 5500, 5200)]
            (Path(d) / "c.json").write_text(json.dumps(data))
            out = subprocess.run([sys.executable, str(root / "tools" / "swipe.py"), str(Path(d) / "c.json")],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("The Statistic", out.stdout)
            csv = "\n".join([f"{s},{max(20, 100 - s * 2)}" for s in range(0, 61, 5)])
            (Path(d) / "r.csv").write_text(csv)
            out = subprocess.run([sys.executable, str(root / "tools" / "retention.py"), str(Path(d) / "r.csv")],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("HOOK", out.stdout.upper())


class TestUploadAndState(unittest.TestCase):
    def test_upload_video_happy_path_and_privacy(self):
        seen = {}
        def fake_post(url, **kw):
            if "oauth2" in url:
                return SimpleNamespace(status_code=200, json=lambda: {"access_token": "tok"}, text="")
            seen["init"] = kw.get("json")
            return SimpleNamespace(status_code=200, headers={"Location": "https://up.example/s"},
                                   json=lambda: {}, text="")
        def fake_put(url, **kw):
            seen["put"] = True
            return SimpleNamespace(status_code=200, json=lambda: {"id": "VID1"}, text="")
        cfg = factory.Config(yt_client_id="i", yt_client_secret="s", yt_refresh_token="r", privacy="private")
        with tempfile.TemporaryDirectory() as d:
            mp4 = Path(d) / "v.mp4"; mp4.write_bytes(b"fake-mp4")
            with mock.patch.object(factory.requests, "post", fake_post), \
                 mock.patch.object(factory.requests, "put", fake_put):
                self.assertEqual(factory.upload_video(cfg, mp4, "T" * 200, "desc"), "VID1")
        self.assertEqual(seen["init"]["status"]["privacyStatus"], "private")
        self.assertEqual(len(seen["init"]["snippet"]["title"]), 100)
        self.assertTrue(seen["put"])

    def test_record_atomic_and_corrupt_quarantine(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            factory.record({"published": []}, p, "T", "V", today="2026-12-13")
            self.assertEqual(json.loads(p.read_text())["published"][0]["video_id"], "V")
            self.assertFalse(p.with_suffix(".json.tmp").exists())
            p.write_text("{corrupt")
            st = factory.load_state(p)
            self.assertEqual(st, {"published": []})
            self.assertTrue(list(Path(d).glob("state.json.corrupt-*")))

    def test_run_guard_skips_planning_when_published_today(self):
        called = []
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            factory.record({"published": []}, p, "T", "V", today=factory.date.today().isoformat())
            factory.run(cfg=factory.Config(), plan_fn=lambda cfg: called.append(1),
                        state_path=p, out=Path(d) / "o.mp4")
        self.assertEqual(called, [])


class TestConfigAndParse(unittest.TestCase):
    def test_config_parsing_and_clamps(self):
        with mock.patch.object(factory, "load_dotenv", lambda *a: None), \
             mock.patch.dict(os.environ, {"SHOTS_PER_SHORT": "ten", "PLAN_CANDIDATES": "0",
                                          "PUBLISH_PRIVACY": "bogus"}, clear=True):
            cfg = factory.load_config()
        self.assertEqual(cfg.shots, 12)
        self.assertEqual(cfg.plan_candidates, 1)
        self.assertEqual(cfg.privacy, "private")
        with mock.patch.object(factory, "load_dotenv", lambda *a: None), \
             mock.patch.dict(os.environ, {"SHOTS_PER_SHORT": "100", "OPENROUTER_MODELS": "a, b,,c"}, clear=True):
            cfg = factory.load_config()
        self.assertEqual(cfg.shots, 20)
        self.assertEqual(cfg.openrouter_models, ("a", "b", "c"))

    def test_parse_plan_character_string_false_and_caps(self):
        payload = {"title": "T", "genre": "Horror", "hook_card": "ONE TWO THREE FOUR FIVE SIX",
                   "character": "Mina",
                   "shots": [{"narration": "Mina sold her voice for 12 letters at the old Harrow Lane shop last night.",
                              "image_prompt": "box", "character": "false"},
                             {"narration": "It held 12 only, wrapped in dark blue ink and a knotted red ribbon.",
                              "image_prompt": "letters"},
                             {"narration": "None at all remained inside the brass box after midnight that cold morning.",
                              "image_prompt": "dark"},
                             {"narration": "Mina knocked 9 times and the heavy brass door opened slowly for her.",
                              "image_prompt": "door"},
                             {"narration": "The dark shopkeeper smiled and quietly locked the heavy brass box forever.",
                              "image_prompt": "shop"},
                             {"narration": "missing prompt shot"},
                             {"narration": " ".join(["word"] * 30), "image_prompt": "too long"}]}
        plan = factory.parse_plan(json.dumps(payload))
        self.assertEqual(len(plan.shots), 5)          # invalid + overlong dropped
        self.assertTrue(plan.shots[0].character)      # hybrid rule: shot 1 is always the hero panel
        self.assertEqual(plan.hook_card, "ONE TWO THREE FOUR FIVE")


class TestBedsAndInk(unittest.TestCase):
    def test_all_mood_beds_wellformed(self):
        moods = {p["mood"] for p in factory.GENRE_PRESETS.values()} | {"unknown_mood"}
        for mood in moods:
            bed = factory.synth_bed(mood, 2.0)
            self.assertTrue(abs(len(bed) - 2 * factory.SAMPLE_RATE) <= 2, (mood, len(bed)))
            self.assertTrue(np.all(np.isfinite(bed)), mood)
            self.assertGreater(float(np.sqrt(np.mean(bed.astype(np.float64) ** 2))), 0.01, mood)
            self.assertLessEqual(float(np.abs(bed).max()), 0.51, mood)
            self.assertLess(abs(float(bed[0])), 0.01, mood)  # fade-in

    def test_build_mix_wiring_reconstructed(self):
        t = np.arange(factory.SAMPLE_RATE // 2) / factory.SAMPLE_RATE
        clips = [(0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)] * 2
        mixed, durs = factory.build_mix(clips, "synth")
        voice, d2 = factory.build_track(clips, twist_silence_s=0.18)
        n = int(sum(d2) * factory.SAMPLE_RATE)
        voice = np.pad(voice, (0, max(0, n - len(voice))))[:n].astype(np.float64)
        bed = factory.synth_bed("synth", n / factory.SAMPLE_RATE)
        bed = np.pad(bed, (0, max(0, n - len(bed))))[:n].astype(np.float64)
        bed_sc = factory._sidechain(bed, voice)
        expected = voice + bed_sc * factory._duck_gain(voice, bed_sc)  # no beat foley
        expected = np.tanh(expected * 1.15) * 0.89  # soft limiter
        np.testing.assert_allclose(mixed, expected.astype(np.float32), atol=1e-6)

    def test_ink_panel_on_saturated_colour(self):
        img = Image.new("RGB", (64, 64))
        px = img.load()
        for y in range(64):
            for x in range(64):
                px[x, y] = (250, 10, 10) if x < 32 else (10, 10, 10)  # saturated red | black
        out = np.asarray(factory._ink_panel(img)).astype(int)
        bright = out[:, :32]   # red -> luma mid: posterized grey, NOT saturated red
        self.assertLess(float(bright[:, :, 0].mean() - bright[:, :, 2].mean()), 60)
        dark = out[:, 32:]     # black -> PURE grey ink: zero spot tint over artwork (STYLE §2/§10)
        self.assertLess(float(np.abs(dark[:, :, 0] - dark[:, :, 2]).max()), 2)
        self.assertTrue(bool((out[:, :, 0] == out[:, :, 1]).all() and (out[:, :, 1] == out[:, :, 2]).all()))


class TestLayoutsAndCleanText(unittest.TestCase):
    def test_full_width_panels_36px_margins_at_1080(self):
        for i, n in ((0, 10), (5, 10), (8, 10), (9, 10)):
            for kind, rect, off in factory._panel_layouts(i, n, 1080, 1920):
                self.assertGreaterEqual(rect[0], 36, (i, kind))       # inside 36px paper margins
                self.assertLessEqual(rect[2], 1080 - 36, (i, kind))
                self.assertLess(rect[0], rect[2], (i, kind))

    def test_layout_variety(self):
        kinds = [k for i in range(10) for k, _r, _o in factory._panel_layouts(i, 10, 1080, 1920)]
        self.assertEqual(kinds[0], "hero")  # KOMA opener: right-leaning hero panel
        self.assertIn("eyestrip", kinds)
        self.assertIn("impact", kinds)
        self.assertEqual(kinds[-1], "page_right")  # book-spread finale
        self.assertIn("page_left", kinds)
        intro = factory._panel_layouts(0, 10, 1080, 1920)
        self.assertEqual(intro[1][2], 1)  # margin strip = NEXT beat's different image

    def test_sfx_only_on_impact_beats(self):
        sfx_beats = [i for i in range(10) if factory._sfx_for(i, 10)]
        self.assertEqual(sfx_beats, [0, 5, 7, 8, 9])
        self.assertIsNone(factory._sfx_for(3, 10))

    def test_clean_text_catches_name_variant_and_duplicates(self):
        from story_scorer import clean_text_issues
        issues = clean_text_issues("Shiibuya Station", ["She crossed Shiibuya with a ticket.",
                                                         "The Shibuya sign flickered twice.",
                                                         "She saw the the sign and ran."])
        self.assertTrue(any("two ways" in s for s in issues), issues)
        self.assertTrue(any("duplicated" in s for s in issues), issues)
        self.assertEqual(clean_text_issues("The Voice She Sold", STRONG_BEATS), [])

    def test_filler_beat_penalized_in_pacing(self):
        from story_scorer import score_plan
        beats = list(STRONG_BEATS)
        beats[5] = "Run."  # disconnected 1-word filler
        r = score_plan("The Voice She Sold", beats)
        self.assertIn("filler", r["dimensions"]["PACING"]["detail"])


class TestHookTiming(unittest.TestCase):
    def test_flash_window_pinned_at_1_8s(self):
        def exact_count(arr):
            # card interior only: card sits in the 8% headroom above the panel
            h, w = arr.shape[:2]
            band = arr[int(h * 0.08):int(h * 0.12), int(w * 0.15):int(w * 0.7)]
            return int(((np.abs(band - (220, 20, 60)) < 30).all(axis=2)).sum())
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "s0.png").write_bytes(_png_bytes())
            (tmp / "s1.png").write_bytes(_png_bytes((40, 40, 200)))
            plan = factory.Plan("The Voice She Sold", "Mina", [
                factory.Shot("Mina sold her voice for 12 letters.", "box", True),
                factory.Shot("The final letter arrived unsigned and warm.", "envelope", False),
            ], genre="Horror", hook_card="IT ATE MY MEMORIES")
            out = tmp / "c.mp4"
            factory.render_video(plan, [tmp / "s0.png", tmp / "s1.png"],
                                 np.zeros(factory.SAMPLE_RATE * 4, dtype=np.float32),
                                 [3.0, 1.0], out, size=(270, 480), fps=8)
            def grab(at):
                p = tmp / f"g{at}.png"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(out),
                                "-frames:v", "1", str(p)], check=True)
                return np.asarray(Image.open(p).convert("RGB")).astype(int)
            self.assertLess(exact_count(grab(1.7)), 30)
            self.assertLess(exact_count(grab(1.9)), 30)


if __name__ == "__main__":
    unittest.main()
