"""Restart-safe one-time test runs and the Ollama 7B generation backend (owner, 10 Dec 2026, "Fix both, freeze Friday").

- Every model answer in a test run is cached per answer (JSONL, fsynced) under a git-ignored path, keyed by a hash of
  (model, full prompt, generation settings). The cache file carries the run's name, timestamp, config hash and commit;
  a cache from another run, config or commit is refused, never reused.
- `--resume` continues the section's own logged start (same timestamp, config hash and commit) instead of logging a
  new run. It logs a "resumed" event; that event never counts as a run, so AC8.1's one-time rule and the re-run
  approval path are unchanged.
- `--backend ollama` generates RAG, closed-book and red-team answers with the configured Ollama tag
  (qwen2.5:7b-instruct) and fails before anything is logged if Ollama or the tag is missing;
  it never falls back to 0.5B or extractive.

All tests use fixtures and fakes. Nothing here reads the sealed test split, the held-out RAG questions, the hard,
outsider or red-team sets, and nothing reaches the network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tradelens import guard
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
SETTINGS = {"temperature": 0, "top_k": 1, "seed": 42, "num_predict": 220}


def _root(tmp_path):
    (tmp_path / "coord").mkdir()
    (tmp_path / "coord/DECISIONS.md").write_text("# Decisions\n", encoding="utf-8")
    return tmp_path


def _header(run):
    return {key: run[key] for key in ("name", "timestamp", "config_hash", "git_commit")}


def _log(root):
    path = root / CFG["eval"]["test_run_log"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Killed(Exception):
    """Stands in for a WSL restart in the middle of a section."""


def _model(calls, kill_after=None):
    def factory():
        def generate(prompt):
            if kill_after is not None and len(calls) >= kill_after:
                raise Killed
            calls.append(prompt)
            return f"answer to {prompt}"

        return generate

    return factory


PROMPTS = [f"prompt {i}" for i in range(6)]


# ---------- per-answer cache ----------


def test_cache_key_covers_model_prompt_and_settings():
    from tradelens import answer_cache

    key = answer_cache.cache_key("qwen2.5:7b-instruct", "p", SETTINGS)
    assert key == answer_cache.cache_key("qwen2.5:7b-instruct", "p", dict(SETTINGS))
    assert key != answer_cache.cache_key("qwen2.5:3b-instruct", "p", SETTINGS)
    assert key != answer_cache.cache_key("qwen2.5:7b-instruct", "p ", SETTINGS)
    assert key != answer_cache.cache_key("qwen2.5:7b-instruct", "p", {**SETTINGS, "num_predict": 64})


def test_cache_writes_each_answer_as_it_is_produced(tmp_path):
    from tradelens import answer_cache

    run = {"name": "rag", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g"}
    path = tmp_path / "cache/rag.jsonl"
    cache = answer_cache.AnswerCache(path, _header(run))
    calls = []
    generate = cache.wrap(_model(calls, kill_after=3), model="m", settings=SETTINGS)
    with pytest.raises(Killed):
        for prompt in PROMPTS:
            generate(prompt)
    # the three answers produced before the kill are already on disk
    assert answer_cache.AnswerCache(path, _header(run)).size == 3


def test_kill_and_resume_does_not_regenerate_and_matches_an_uninterrupted_run(tmp_path):
    from tradelens import answer_cache

    run = {"name": "rag", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g"}
    clean_calls = []
    clean = answer_cache.AnswerCache(tmp_path / "clean.jsonl", _header(run))
    expected = [clean.wrap(_model(clean_calls), model="m", settings=SETTINGS)(p) for p in PROMPTS]

    path = tmp_path / "killed.jsonl"
    first_calls = []
    generate = answer_cache.AnswerCache(path, _header(run)).wrap(_model(first_calls, 4), model="m", settings=SETTINGS)
    with pytest.raises(Killed):
        [generate(p) for p in PROMPTS]
    assert first_calls == PROMPTS[:4]

    second_calls = []
    resumed = answer_cache.AnswerCache(path, _header(run))
    generate = resumed.wrap(_model(second_calls), model="m", settings=SETTINGS)
    assert [generate(p) for p in PROMPTS] == expected
    assert second_calls == PROMPTS[4:]  # nothing produced before the kill is generated again
    assert (resumed.hits, resumed.misses) == (4, 2)


def test_cache_factory_is_not_built_when_every_answer_is_cached(tmp_path):
    """A resumed classifier run must not reload a Qwen model whose answers are all cached."""
    from tradelens import answer_cache

    run = {"name": "classifier", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g"}
    path = tmp_path / "c.jsonl"
    answer_cache.AnswerCache(path, _header(run)).wrap(_model([]), model="m", settings=SETTINGS)("p")

    def factory():
        raise AssertionError("model loaded although its answers are cached")

    generate = answer_cache.AnswerCache(path, _header(run)).wrap(factory, model="m", settings=SETTINGS)
    assert generate("p") == "answer to p"


def test_a_torn_last_line_is_dropped_and_the_cache_stays_readable(tmp_path):
    from tradelens import answer_cache

    run = {"name": "rag", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g"}
    path = tmp_path / "c.jsonl"
    generate = answer_cache.AnswerCache(path, _header(run)).wrap(_model([]), model="m", settings=SETTINGS)
    generate("a")
    generate("b")
    with path.open("a", encoding="utf-8") as file:
        file.write('{"key": "half-writ')  # power cut in the middle of a write
    cache = answer_cache.AnswerCache(path, _header(run))
    assert cache.size == 2
    calls = []
    generate = cache.wrap(_model(calls), model="m", settings=SETTINGS)
    generate("c")
    assert calls == ["c"]
    assert answer_cache.AnswerCache(path, _header(run)).size == 3


@pytest.mark.parametrize("field", ["name", "timestamp", "config_hash", "git_commit"])
def test_a_cache_from_another_run_config_or_commit_is_refused(field, tmp_path):
    from tradelens import answer_cache, testrun

    run = {"name": "rag", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g"}
    path = tmp_path / "c.jsonl"
    answer_cache.AnswerCache(path, _header(run)).wrap(_model([]), model="m", settings=SETTINGS)("p")
    with pytest.raises(testrun.RerunRefused):
        answer_cache.AnswerCache(path, {**_header(run), field: "other"})


def test_cache_dir_is_git_ignored():
    import subprocess

    cache_dir = CFG["eval"]["cache_dir"]
    probe = f"{cache_dir}/rag_20261211T090000Z.jsonl"
    out = subprocess.run(["git", "check-ignore", "-q", probe], cwd=REPO, check=False)
    assert out.returncode == 0, f"{cache_dir} must be git-ignored: it holds sealed test answers"


# ---------- resume of a logged start ----------


def test_resume_reuses_the_logged_start_and_logs_one_resumed_event(tmp_path, monkeypatch):
    from tradelens import answer_cache, testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    run = testrun.start(CFG, "rag", root=root)
    cache = answer_cache.AnswerCache(testrun.cache_path(CFG, run, root=root), _header(run))
    generate = cache.wrap(_model([], kill_after=2), model="m", settings=SETTINGS)
    with pytest.raises(Killed):
        [generate(p) for p in PROMPTS]

    resumed = testrun.resume(CFG, "rag", root=root)
    assert _header(resumed) == _header(run)
    assert resumed["seeds"] == run["seeds"]
    log = _log(root)
    starts = [entry for entry in log if entry.get("event", "start") == "start"]
    events = [entry for entry in log if entry.get("event") == "resumed"]
    assert len(starts) == 1 and len(events) == 1
    assert events[0]["name"] == "rag" and events[0]["timestamp"] == run["timestamp"]
    assert events[0]["cached_answers"] == 2 and events[0]["resumed_at"]

    payload = {"rows": [1, 2]}
    path = testrun.finish(CFG, resumed, payload, root=root)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["payload"] == payload
    assert doc["provenance"]["resumed"] == [{"resumed_at": events[0]["resumed_at"], "cached_answers": 2}]


def test_a_resumed_event_never_counts_as_a_run(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    run = testrun.start(CFG, "rag", root=root)
    resumed = testrun.resume(CFG, "rag", root=root)
    testrun.resume(CFG, "rag", root=root)  # a second restart is still the same run
    testrun.finish(CFG, resumed, {}, root=root)
    with pytest.raises(testrun.RerunRefused, match="1 time"):
        testrun.start(CFG, "rag", root=root)  # one-time rule unchanged: a new run needs owner approval
    with (root / "coord/DECISIONS.md").open("a", encoding="utf-8") as f:
        f.write("- Re-run approved: rag (owner, reason: grading sheet lost)\n")
    monkeypatch.setenv("TRADELENS_RERUN", "rag")
    second = testrun.start(CFG, "rag", root=root)
    assert second["timestamp"] != run["timestamp"]


def test_resume_refuses_a_finished_run(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    testrun.finish(CFG, testrun.start(CFG, "quant", root=root), {}, root=root)
    with pytest.raises(testrun.RerunRefused, match="finished"):
        testrun.resume(CFG, "quant", root=root)


def test_resume_refuses_when_nothing_was_started(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    with pytest.raises(testrun.RerunRefused):
        testrun.resume(CFG, "rag", root=root)
    assert not (root / CFG["eval"]["test_run_log"]).exists()


def test_resume_refuses_another_commit(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    testrun.start(CFG, "rag", root=root)
    monkeypatch.setattr(testrun, "git_commit", lambda: "0" * 40)
    with pytest.raises(testrun.RerunRefused, match="commit"):
        testrun.resume(CFG, "rag", root=root)


def test_resume_refuses_another_config(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    testrun.start(CFG, "rag", root=root)
    monkeypatch.setattr(testrun, "config_hash", lambda cfg: "f" * 64)
    with pytest.raises(testrun.RerunRefused, match="config"):
        testrun.resume(CFG, "rag", root=root)


def test_resume_needs_the_freeze(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    testrun.start(CFG, "rag", root=root)
    monkeypatch.delenv("FREEZE")
    with pytest.raises(guard.SealedSplitError):
        testrun.resume(CFG, "rag", root=root)


def test_rag_reads_cards_from_the_quant_start_not_a_resumed_event(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "scripts"))
    import run_test_eval

    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    log = root / CFG["eval"]["test_run_log"]
    log.parent.mkdir(parents=True)
    start = {"name": "quant", "timestamp": "20261211T090000Z", "config_hash": "c", "git_commit": "g", "path": "x"}
    event = {**start, "event": "resumed", "resumed_at": "20261211T091500Z", "cached_answers": 0}
    log.write_text(json.dumps(start) + "\n" + json.dumps(event) + "\n", encoding="utf-8")
    entries = [e for e in testrun.read_log(log) if e.get("event", "start") == "start"]
    assert entries == [start]
    assert run_test_eval.latest_start(testrun.read_log(log), "quant") == start


# ---------- Ollama 7B generation backend ----------


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


TAGS = {
    "models": [
        {
            "name": "qwen2.5:7b-instruct",
            "digest": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
            "details": {"format": "gguf", "family": "qwen2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
        }
    ]
}


def test_config_names_the_ollama_generation_model():
    assert CFG["llm"]["ollama_model"] == "qwen2.5:7b-instruct"


def test_ollama_model_info_records_digest_and_quantisation(monkeypatch):
    import requests

    from tradelens import local_ollama

    monkeypatch.setattr(requests, "get", lambda url, timeout: _Response(TAGS))
    info = local_ollama.ollama_model_info("qwen2.5:7b-instruct")
    assert info["tag"] == "qwen2.5:7b-instruct"
    assert info["digest"] == TAGS["models"][0]["digest"]
    assert info["quantization_level"] == "Q4_K_M" and info["parameter_size"] == "7.6B"


@pytest.mark.parametrize("failure", ["unreachable", "missing_tag"])
def test_ollama_model_info_fails_loudly(failure, monkeypatch):
    import requests

    from tradelens import local_ollama

    def get(url, timeout):
        if failure == "unreachable":
            raise requests.ConnectionError("connection refused")
        return _Response({"models": [{"name": "qwen2.5:3b-instruct", "digest": "x", "details": {}}]})

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(local_ollama.OllamaUnavailable):
        local_ollama.ollama_model_info("qwen2.5:7b-instruct")


def test_ollama_generate_is_greedy_chat_with_the_ask_prompt_split(monkeypatch):
    import requests

    from tradelens import llm, local_ollama

    calls = []

    def post(url, json, timeout):
        calls.append((url, json))
        return _Response({"message": {"content": "  an answer  "}})

    monkeypatch.setattr(requests, "post", post)
    generate = local_ollama.make_ollama_generate(CFG)
    prompt = "Rules here.\n\nContext:\n[chunk] text\n\nQuestion: q"
    assert generate(prompt) == "an answer"
    url, body = calls[0]
    assert url.endswith("/api/chat")
    assert body["model"] == CFG["llm"]["ollama_model"] and body["stream"] is False
    assert body["messages"] == llm.chat_messages(prompt)
    options = body["options"]
    assert options["temperature"] == 0 and options["top_k"] == 1 and options["seed"] == 42
    assert options["num_predict"] == CFG["llm"]["max_new_tokens"]
    assert options == local_ollama.ollama_settings(CFG)


def test_ollama_settings_match_the_recorded_dev_7b_runs():
    """Dev closed-book and llm_compare runs used num_ctx 4096; the test run must use the same settings."""
    from tradelens import local_ollama

    settings = local_ollama.ollama_settings(CFG)
    assert settings["num_ctx"] == 4096


def test_run_test_eval_refuses_before_logging_when_ollama_is_missing(monkeypatch, capsys):
    """In-process with every sealed loader stubbed: the backend check must fail before testrun.start()."""
    sys.path.insert(0, str(REPO / "scripts"))
    import run_test_eval

    from tradelens import local_ollama, testrun

    def forbidden(*args, **kwargs):
        raise AssertionError("nothing may be logged or read when the generation backend is unavailable")

    def unavailable(tag, *args, **kwargs):
        raise local_ollama.OllamaUnavailable(f"{tag} is not served by Ollama")

    monkeypatch.setenv("FREEZE", "1")
    monkeypatch.setattr(testrun, "require_freeze_answer", lambda **kwargs: None)
    monkeypatch.setattr(testrun, "start", forbidden)
    monkeypatch.setattr(testrun, "resume", forbidden)
    monkeypatch.setattr(run_test_eval, "_quant_cards", lambda cfg: None)
    monkeypatch.setattr(run_test_eval, "_rag", forbidden)
    monkeypatch.setattr(run_test_eval, "_redteam", forbidden)
    monkeypatch.setattr(local_ollama, "ollama_model_info", unavailable)
    for name in ("rag", "redteam"):
        monkeypatch.setattr(sys, "argv", ["run_test_eval.py", name, "--backend", "ollama"])
        assert run_test_eval.main() == 2
    assert "ollama" in capsys.readouterr().err.lower()


def test_run_test_eval_cli_offers_ollama_and_resume():
    import subprocess

    for name in ("quant", "rag", "redteam", "classifier"):
        out = subprocess.run(
            [sys.executable, "scripts/run_test_eval.py", name, "--help"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr
        assert "--resume" in out.stdout
        if name in ("rag", "redteam"):
            assert "ollama" in out.stdout


def test_resume_without_freeze_is_still_sealed(tmp_path):
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "FREEZE"}
    out = subprocess.run(
        [sys.executable, "scripts/run_test_eval.py", "rag", "--backend", "ollama", "--resume"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 2
    assert "sealed" in out.stderr.lower()


# ---------- preflight ----------


def test_preflight_needs_no_freeze_and_never_opens_sealed_files(monkeypatch, capsys):
    """The preflight lists the commands in order and never reads rag_test.yaml, hard/outsider/redteam or 2025 rows."""
    import builtins
    import io

    sys.path.insert(0, str(REPO / "scripts"))
    import preflight_test_eval

    sealed = ("rag_test.yaml", "hard.csv", "hard_ambiguous.csv", "outsider", "redteam.csv")
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if any(name in str(file) for name in sealed):
            raise AssertionError(f"preflight opened a sealed file: {file}")
        return real_open(file, *args, **kwargs)

    def no_klines(*args, **kwargs):
        raise AssertionError("preflight must not load kline rows")

    monkeypatch.delenv("FREEZE", raising=False)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(guard, "load_klines", no_klines)
    monkeypatch.setattr(preflight_test_eval, "ollama_check", lambda cfg: (True, "qwen2.5:7b-instruct Q4_K_M"))
    monkeypatch.setattr(sys, "argv", ["preflight_test_eval.py"])
    preflight_test_eval.main()
    out = capsys.readouterr().out
    order = [out.find(f"run_test_eval.py {name}") for name in ("quant", "redteam", "rag", "classifier")]
    assert all(i >= 0 for i in order), out
    assert order == sorted(order), "commands must be listed quant → redteam → rag → classifier"
    assert "--backend ollama" in out


@pytest.mark.parametrize(
    ("option", "changed"),
    [
        ("backend", "cpu"),
        ("skip_prompt", True),
        ("quant_run", "20261212T090000Z"),
        ("ollama_digests", {"model": "changed"}),
    ],
)
def test_cache_refuses_a_changed_run_option(tmp_path, option, changed):
    from tradelens import answer_cache

    path = tmp_path / "answers.jsonl"
    options = dict(backend="ollama", skip_prompt=False, quant_run="20261211T090000Z", ollama_digests={"model": "old"})
    answer_cache.AnswerCache(path, {"options": options})
    with pytest.raises(answer_cache.CacheMismatch, match=rf"options\.{option}"):
        answer_cache.AnswerCache(path, {"options": options | {option: changed}})


def test_runner_options_pin_quant_start_and_check_the_current_digest(tmp_path, monkeypatch):
    from argparse import Namespace

    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import run_test_eval

    from tradelens import answer_cache, local_ollama

    monkeypatch.setattr(run_test_eval, "_REPO_ROOT", tmp_path)
    log = tmp_path / CFG["eval"]["test_run_log"]
    log.parent.mkdir(parents=True)
    starts = [{"name": "quant", "timestamp": f"202612{day}T090000Z"} for day in (11, 12)]
    for start in starts:
        cards = tmp_path / run_test_eval.archive_cfg(CFG, start)["cards"]["dir"]
        cards.mkdir(parents=True)
        (cards / "index.json").write_text("{}", encoding="utf-8")
    log.write_text(json.dumps(starts[0]) + "\n", encoding="utf-8")
    args = Namespace(name="rag", backend="ollama")
    monkeypatch.setattr(local_ollama, "ollama_model_info", lambda tag: {"digest": "old"})
    original = run_test_eval._run_options(CFG, args)
    original_cards = args.quant_cards
    cache = tmp_path / "answers.jsonl"
    answer_cache.AnswerCache(cache, {"options": original})
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(starts[1]) + "\n")
        file.write(json.dumps(starts[1] | {"event": "finished"}) + "\n")
    assert run_test_eval._run_options(CFG, args)["quant_run"] == starts[1]["timestamp"]
    assert run_test_eval._run_options(CFG, args, original) == original
    assert args.quant_cards == original_cards

    monkeypatch.setattr(local_ollama, "ollama_model_info", lambda tag: {"digest": "new"})
    resumed = run_test_eval._run_options(CFG, args, original)
    with pytest.raises(answer_cache.CacheMismatch, match="ollama_digests"):
        answer_cache.AnswerCache(cache, {"options": resumed})


def test_finished_event_refuses_resume_even_after_result_is_deleted(tmp_path, monkeypatch):
    from tradelens import testrun
    from tradelens.data import sha256_file

    monkeypatch.setattr(guard, "require_frozen", lambda *args: None)
    root = _root(tmp_path)
    run = testrun.start(CFG, "quant", root=root)
    path = testrun.finish(CFG, run, {}, root=root)
    finished = testrun.read_log(testrun.finished_log_path(CFG, root=root))
    assert finished[-1] == {
        "event": "finished",
        "name": "quant",
        "timestamp": run["timestamp"],
        "sha256": sha256_file(path),
        "path": str(path.relative_to(root)),
    }
    path.unlink()
    with pytest.raises(testrun.RerunRefused, match="finished"):
        testrun.resume(CFG, "quant", root=root)


def test_runner_refuses_to_resume_without_a_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import run_test_eval

    from tradelens import testrun

    monkeypatch.setattr(guard, "require_frozen", lambda *args: None)
    root = _root(tmp_path)
    testrun.start(CFG, "quant", root=root)
    monkeypatch.setattr(testrun, "require_freeze_answer", lambda: None)
    real_lock, real_cache_path, real_resumable_start = testrun.lock, testrun.cache_path, testrun.resumable_start
    monkeypatch.setattr(testrun, "lock", lambda: real_lock(root=root))
    monkeypatch.setattr(testrun, "resumable_start", lambda cfg, name: real_resumable_start(cfg, name, root=root))
    monkeypatch.setattr(testrun, "cache_path", lambda cfg, entry: real_cache_path(cfg, entry, root=root))
    monkeypatch.setattr(sys, "argv", ["run_test_eval.py", "quant", "--resume"])
    assert run_test_eval.main() == 2
    assert "cache is missing" in capsys.readouterr().err
    assert len(_log(root)) == 1


@pytest.mark.parametrize(
    "payload",
    [{"done": False, "message": {"content": "partial"}}, {"done": True, "message": {}}],
)
def test_ollama_refuses_incomplete_answers(monkeypatch, payload):
    import requests

    from tradelens import local_ollama

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: _Response(payload))
    with pytest.raises(local_ollama.OllamaUnavailable, match="incomplete"):
        local_ollama.make_ollama_generate(CFG)("question")


def test_ollama_accepts_a_completed_empty_answer(monkeypatch):
    import requests

    from tradelens import local_ollama

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: _Response({"done": True, "message": {"content": ""}}))
    assert local_ollama.make_ollama_generate(CFG)("question") == ""


# ---------- second adversarial review (10 Dec): pinned digest, fail-closed generation ----------


def test_ollama_answer_is_refused_when_the_tag_changes_weights_mid_run(monkeypatch):
    import requests

    from tradelens import local_ollama

    digests = iter(["pinned", "repulled"])
    monkeypatch.setattr(local_ollama, "ollama_model_info", lambda tag: {"digest": next(digests)})
    monkeypatch.setattr(
        requests, "post", lambda url, json, timeout: _Response({"done": True, "message": {"content": "a"}})
    )
    generate = local_ollama.make_ollama_generate(CFG, digest="pinned")
    with pytest.raises(local_ollama.OllamaUnavailable, match="changed"):
        generate("p")  # checked before and after the request: the second check sees the new weights


def test_classifier_ollama_adapter_refuses_incomplete_replies_and_changed_weights(monkeypatch):
    import requests

    from tradelens import intent_models as im
    from tradelens import local_ollama

    monkeypatch.setattr(local_ollama, "ollama_model_info", lambda tag: {"digest": "pinned"})
    monkeypatch.setattr(
        requests, "post", lambda url, json, timeout: _Response({"done": False, "message": {"content": "momentum"}})
    )
    with pytest.raises(local_ollama.OllamaUnavailable):
        im.ollama_generate_fn("qwen2.5:7b-instruct", CFG, digest="pinned")("p")
    monkeypatch.setattr(local_ollama, "ollama_model_info", lambda tag: {"digest": "other"})
    with pytest.raises(local_ollama.OllamaUnavailable, match="changed"):
        im.ollama_generate_fn("qwen2.5:7b-instruct", CFG, digest="pinned")("p")


def test_cpu_generation_failure_leaves_the_section_unfinished():
    """Ask/closed-book swallow generator errors per row; the runner must still refuse to publish."""
    from argparse import Namespace

    sys.path.insert(0, str(REPO / "scripts"))
    import run_test_eval

    args = Namespace(generation_error=None)
    calls = []

    def broken(prompt):
        calls.append(prompt)
        raise RuntimeError("model failed to load")

    strict = run_test_eval._fail_closed(args, broken)
    with pytest.raises(RuntimeError):
        strict("a")
    with pytest.raises(RuntimeError):
        strict("b")  # later calls are refused without generating
    assert calls == ["a"] and isinstance(args.generation_error, RuntimeError)
