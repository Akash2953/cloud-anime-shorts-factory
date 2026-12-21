#!/usr/bin/env python3
"""list_ag_models.py - which Gemini image models can THIS Antigravity auth actually call?

    python3 tools/list_ag_models.py        # needs AG secrets in env/.env (CI: repo secrets)

Sources (best-effort each, failures logged not fatal):
  1. Antigravity retrieveUserQuota buckets (cloudcode-pa) — modelIds this account is entitled to.
  2. Antigravity fetchAvailableModels (daily-cloudcode-pa) — IDE model catalog.
  3. Gemini API GET /v1beta/models with GEMINI_API_KEY — image-generation models on the key.
Prints the image-model subset of each plus counts. Never prints tokens.
"""
import argparse
import io
import json
import os
import sys
import uuid
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factory  # noqa: E402
import requests  # noqa: E402


def extract_image_models(payload) -> list[str]:
    """Pull image-model ids out of quota-bucket / model-catalog payloads (pure; testable)."""
    found: list[str] = []

    def _add(mid):
        if isinstance(mid, str) and mid and ("image" in mid.lower() or "nano" in mid.lower() or "banana" in mid.lower()):
            if mid not in found:
                found.append(mid)

    if isinstance(payload, dict):
        for b in payload.get("buckets") or []:
            if isinstance(b, dict):
                _add(b.get("modelId"))
        models = payload.get("models")
        if isinstance(models, dict):
            for k in models:
                _add(k)
        elif isinstance(models, list):
            for m in models:
                if isinstance(m, dict):
                    _add(m.get("id") or m.get("name") or m.get("modelId"))
                elif isinstance(m, str):
                    _add(m)
    return found


def _all_model_ids(payload) -> list[str]:
    ids = []
    if isinstance(payload, dict):
        for b in payload.get("buckets") or []:
            if isinstance(b, dict) and b.get("modelId"):
                ids.append(b["modelId"])
        models = payload.get("models")
        if isinstance(models, dict):
            ids += list(models)
        elif isinstance(models, list):
            ids += [m.get("id") or m.get("name") for m in models if isinstance(m, dict)]
    return [i for i in ids if i]


def generation_test(cfg, model: str) -> bool:
    """One real AG image generation through the production request path; validates bytes/dims."""
    from PIL import Image
    prompt = ("original seinen manga illustration, one simple object: a banana on warm cream "
              "paper, black ink halftone, no text")
    try:
        data = factory._ag_image(replace(cfg, ag_image_model=model), prompt, None)
    except Exception as e:  # noqa: BLE001
        print(f"GENERATE TEST {model}: FAILED: {e}")
        return False
    if not factory._valid_image(data):
        print(f"GENERATE TEST {model}: FAILED: invalid image bytes ({len(data)}B)")
        return False
    with Image.open(io.BytesIO(data)) as im:
        print(f"GENERATE TEST {model}: OK {len(data)} bytes, size={im.size}, mode={im.mode}")
    return True


def text_test(cfg, model: str) -> bool:
    """One real AG text call through the production stream path; validates non-empty text."""
    prompt = "Reply with the single word: ok"
    try:
        body = factory._ag_stream(replace(cfg, ag_text_model=model), prompt, {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0}}, "agent", timeout=60)
    except Exception as e:  # noqa: BLE001
        print(f"TEXT TEST {model}: FAILED: {e}")
        return False
    text = factory._body_text(body).strip()
    if not text:
        print(f"TEXT TEST {model}: FAILED: empty text")
        return False
    print(f"TEXT TEST {model}: OK {text[:80]!r}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-generate", default="", help="also try one real generation with this model id")
    ap.add_argument("--test-text", default="", help="comma-separated text model ids to test with one call each")
    a = ap.parse_args()
    cfg = factory.load_config()
    test_model = a.test_generate or os.environ.get("TEST_MODEL", "")
    ok = False
    if cfg.ag_refresh_token and cfg.ag_client_id and cfg.ag_project_id:
        headers = {"Authorization": f"Bearer {factory._ag_token(cfg)}",
                   "Content-Type": "application/json", "User-Agent": factory._AG_UA}
        try:
            r = requests.post("https://cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
                              headers=headers, json={"project": cfg.ag_project_id}, timeout=30)
            print(f"AG quota: HTTP {r.status_code}")
            if r.status_code == 200:
                ok = True
                data = r.json() or {}
                print(f"  buckets total: {len(_all_model_ids(data))}")
                print(f"  all bucket modelIds: {sorted(set(_all_model_ids(data)))}")
                print(f"  IMAGE models ({len(extract_image_models(data))}): {extract_image_models(data)}")
        except Exception as e:  # noqa: BLE001
            print(f"AG quota failed: {e}", file=sys.stderr)
        for body in ({"project": cfg.ag_project_id, "requestId": str(uuid.uuid4()), "request": {}},
                     {"project": cfg.ag_project_id}):
            try:
                r = requests.post("https://daily-cloudcode-pa.googleapis.com/v1internal:fetchAvailableModels",
                                  headers=headers, json=body, timeout=30)
                print(f"AG fetchAvailableModels: HTTP {r.status_code}")
                if r.status_code == 200:
                    ok = True
                    data = r.json() or {}
                    print(f"  models total: {len(_all_model_ids(data))}")
                    print(f"  all modelIds: {sorted(set(_all_model_ids(data)))}")
                    print(f"  IMAGE models ({len(extract_image_models(data))}): {extract_image_models(data)}")
                    break
            except Exception as e:  # noqa: BLE001
                print(f"AG fetchAvailableModels failed: {e}", file=sys.stderr)
    else:
        print("AG credentials not set (local env/.env or CI secrets required)", file=sys.stderr)

    if cfg.gemini_key:
        try:
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?key=" + cfg.gemini_key, timeout=30)
            print(f"Gemini API models: HTTP {r.status_code}")
            if r.status_code == 200:
                ok = True
                models = (r.json() or {}).get("models") or []
                img = [m.get("name", "").removeprefix("models/")
                       for m in models
                       if "image" in (m.get("name", "") + "".join(m.get("supportedGenerationMethods") or [])).lower()
                       or "nano" in m.get("name", "").lower() or "banana" in m.get("name", "").lower()]
                print(f"  IMAGE models ({len(img)}): {sorted(set(img))}")
        except Exception as e:  # noqa: BLE001
            print(f"Gemini models failed: {e}", file=sys.stderr)
    else:
        print("GEMINI_API_KEY not set — skipped Gemini API listing", file=sys.stderr)
    if test_model:
        ok = generation_test(cfg, test_model) and ok
    test_text = a.test_text or os.environ.get("TEST_TEXT", "")
    for model in (m.strip() for m in test_text.split(",") if m.strip()):
        ok = text_test(cfg, model) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
