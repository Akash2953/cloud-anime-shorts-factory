import importlib.util
import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(module_name):
    path = ROOT / "kaggle" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"cloud_anime_kaggle_{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_loads_missing_secrets_without_overriding_env(monkeypatch, capsys):
    bootstrap = _load("bootstrap")
    for name in bootstrap.KAGGLE_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "existing-client")

    class FakeClient:
        def get_secret(self, name):
            if name == "GITHUB_PAT":
                return "fake-pat"
            if name == "YOUTUBE_REFRESH_TOKEN":
                raise RuntimeError("missing secret")
            return ""

    fake = types.SimpleNamespace(UserSecretsClient=FakeClient)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake)
    bootstrap.load_secrets()

    assert os.environ["GITHUB_PAT"] == "fake-pat"
    assert os.environ["YOUTUBE_CLIENT_ID"] == "existing-client"
    assert "YOUTUBE_REFRESH_TOKEN" not in os.environ
    assert "fake-pat" not in capsys.readouterr().out


def test_bootstrap_defaults_preserve_explicit_values(monkeypatch):
    bootstrap = _load("bootstrap")
    for name in bootstrap.DEFAULT_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TTS_BACKEND", "kokoro")
    monkeypatch.setenv("PLAN_CANDIDATES", "5")
    bootstrap.configure_env()
    assert os.environ["ANTIGRAVITY_TEXT_MODEL"] == "gemini-helium-high,gemini-4-hydrogen-sonar"
    assert os.environ["ANTIGRAVITY_ENABLED"] == "true"
    assert os.environ["NIM_ENABLED"] == "true"
    assert os.environ["TTS_BACKEND"] == "kokoro"
    assert os.environ["PLAN_CANDIDATES"] == "5"
    assert os.environ["REDDIT_THEORY_FETCH"] == "1"


def test_configure_git_does_not_embed_pat(monkeypatch, tmp_path):
    bootstrap = _load("bootstrap")
    askpass = tmp_path / "askpass.sh"
    monkeypatch.setattr(bootstrap, "ASKPASS_PATH", askpass)
    monkeypatch.setenv("GITHUB_PAT", "fake-pat")
    bootstrap.configure_git()
    assert "fake-pat" not in askpass.read_text(encoding="utf-8")
    assert askpass.stat().st_mode & 0o777 == 0o700
    assert os.environ["GIT_ASKPASS"] == str(askpass)
    assert os.environ["GIT_TERMINAL_PROMPT"] == "0"


def test_injected_env_does_not_override_existing(monkeypatch):
    bootstrap = _load("bootstrap")
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "existing")
    monkeypatch.setattr(bootstrap, "_INJECTED_ENV", {"GITHUB_PAT": "injected", "YOUTUBE_CLIENT_ID": "other"})
    bootstrap.apply_injected_env()
    assert os.environ["GITHUB_PAT"] == "injected"
    assert os.environ["YOUTUBE_CLIENT_ID"] == "existing"


def test_bootstrap_rerun_from_deleted_repo_dir_survives(monkeypatch, tmp_path):
    bootstrap = _load("bootstrap")
    repo_dir = tmp_path / "missing" / "repo"
    monkeypatch.setattr(bootstrap, "REPO_DIR", repo_dir)
    monkeypatch.setattr(bootstrap, "load_secrets", lambda: None)
    monkeypatch.setattr(bootstrap, "configure_env", lambda: None)
    monkeypatch.setattr(bootstrap, "configure_git", lambda: None)
    monkeypatch.setenv("GITHUB_PAT", "fake-pat")
    monkeypatch.chdir(tmp_path)

    seen_cwds = []

    class Result:
        returncode = 0

    def fake_run(cmd, check=False):
        seen_cwds.append(os.getcwd())
        if cmd[:2] == ["git", "clone"]:
            repo_dir.mkdir(parents=True, exist_ok=True)
        return Result()

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    assert bootstrap.main() == 0
    assert seen_cwds[0] == str(repo_dir.parent)
    assert bootstrap.main() == 0
    assert seen_cwds[2] == str(repo_dir.parent)


def test_bootstrap_requires_github_pat(monkeypatch, capsys):
    bootstrap = _load("bootstrap")
    monkeypatch.delenv("GITHUB_PAT", raising=False)
    monkeypatch.setattr(bootstrap, "load_secrets", lambda: None)
    monkeypatch.setattr(bootstrap, "configure_env", lambda: None)
    assert bootstrap.main() == 1
    assert "GITHUB_PAT" in capsys.readouterr().out


def test_notebook_entrypoint_returns_success_without_system_exit(monkeypatch):
    bootstrap = _load("bootstrap")
    source = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    footer = source[source.rindex('if __name__ == "__main__":'):]
    monkeypatch.setattr(bootstrap, "main", lambda: 0)
    namespace = vars(bootstrap).copy()
    namespace["__name__"] = "__main__"

    exec(footer, namespace)


def test_kaggle_metadata_uses_notebook_matching_bootstrap():
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["kernel_type"] == "notebook"
    assert meta["code_file"] == "bootstrap.ipynb"
    assert meta["is_private"] is True
    assert meta["enable_internet"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["id"].endswith("cloud-anime-shorts-pipeline")
    notebook = json.loads((ROOT / "kaggle" / meta["code_file"]).read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert [cell["cell_type"] for cell in notebook["cells"]] == ["code"]
    code_cell = notebook["cells"][0]
    assert code_cell["outputs"] == []
    assert code_cell["execution_count"] is None
    source = code_cell["source"]
    if isinstance(source, list):
        source = "".join(source)
    assert source == (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")


def test_fonts_available_requires_latin_and_cjk(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    latin = tmp_path / "DejaVuSans.ttf"
    cjk = tmp_path / "NotoSansCJK-Bold.ttc"
    latin.write_bytes(b"latin")
    cjk.write_bytes(b"cjk")
    monkeypatch.setattr(pipeline, "LATIN_FONT_PATHS", (latin,))
    monkeypatch.setattr(pipeline, "CJK_FONT_PATHS", (cjk,))

    assert pipeline._fonts_available() is True
    cjk.unlink()
    assert pipeline._fonts_available() is False


def test_setup_runtime_installs_missing_system_packages(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    monkeypatch.setattr(pipeline, "_fonts_available", lambda: False)
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: calls.append(cmd) or 0)

    pipeline.setup_runtime()

    assert calls == [
        ["apt-get", "update", "-qq"],
        ["apt-get", "install", "-y", "-qq", "ffmpeg", "fonts-dejavu-core", "fonts-noto-cjk"],
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
    ]


def test_setup_runtime_skips_system_packages_when_available(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(pipeline, "_fonts_available", lambda: True)
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: calls.append(cmd) or 0)

    pipeline.setup_runtime()

    assert calls == [[sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]]


def test_run_pipeline_runs_offline_tests_then_main(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: calls.append(cmd) or 0)

    pipeline.run_pipeline()

    assert calls == [
        [sys.executable, "-m", "pytest", "-q"],
        [sys.executable, "main.py"],
    ]


def test_commit_state_commits_and_pushes_only_state_files(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "used_theories.json").write_text("{}", encoding="utf-8")
    (tmp_path / "output_short.mp4").write_bytes(b"not committed")
    calls = []

    class Changed:
        returncode = 1

    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: calls.append(cmd) or 0)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *args, **kwargs: Changed())

    assert pipeline.commit_state() is True
    assert calls[0] == ["git", "add", "-f", "--", "state.json", "data/used_theories.json"]
    assert calls[1] == [
        "git", "-c", "user.name=kaggle-bot", "-c", "user.email=kaggle-bot@users.noreply.github.com",
        "commit", "-m", "state: daily short published [skip ci]", "--",
        "state.json", "data/used_theories.json",
    ]
    assert calls[2] == ["git", "push"]
    assert all("output_short.mp4" not in " ".join(cmd) for cmd in calls)


def test_commit_state_skips_when_unchanged(monkeypatch, tmp_path):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    calls = []

    class Clean:
        returncode = 0

    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: calls.append(cmd) or 0)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *args, **kwargs: Clean())

    assert pipeline.commit_state() is False
    assert calls == [["git", "add", "-f", "--", "state.json"]]


def test_failed_pipeline_does_not_commit_state(monkeypatch, tmp_path, capsys):
    pipeline = _load("pipeline")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    for key in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"):
        monkeypatch.setenv(key, "test-" + key)
    monkeypatch.setattr(pipeline, "setup_runtime", lambda: None)
    monkeypatch.setattr(pipeline, "run", lambda cmd, check=True: (_ for _ in ()).throw(RuntimeError("failed")))
    committed = []
    monkeypatch.setattr(pipeline, "commit_state", lambda: committed.append(True))

    assert pipeline.main() == 1
    assert committed == []
    assert "test-YOUTUBE_CLIENT_SECRET" not in capsys.readouterr().out


def test_main_missing_youtube_credentials_fails_before_runtime(monkeypatch, capsys):
    pipeline = _load("pipeline")
    for key in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    called = []
    monkeypatch.setattr(pipeline, "setup_runtime", lambda: called.append(True))

    assert pipeline.main() == 1
    assert called == []
    output = capsys.readouterr().out
    assert "YOUTUBE_CLIENT_ID" in output
    assert "YOUTUBE_CLIENT_SECRET" in output
    assert "YOUTUBE_REFRESH_TOKEN" in output
