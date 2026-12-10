"""Authorize and record one-time held-out evaluations."""

import fcntl
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens import guard
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config
from tradelens.data import sha256_file

_TIMESTAMP = "%Y%m%dT%H%M%SZ"


class RerunRefused(RuntimeError):
    """The held-out run failed an authorization check."""


def require_freeze_answer(*, root: Path = _REPO_ROOT) -> None:
    """Require the owner's written freeze answer."""
    questions = root / "coord" / "QUESTIONS.md"
    if questions.is_file() and re.search(
        r"^[ \t]*\*\*Answer:\*\*[ \t]+(?i:freeze)(?=[ \t]|$)", questions.read_text(encoding="utf-8"), re.MULTILINE
    ):
        return
    raise RerunRefused("The owner must record '**Answer:** freeze' in coord/QUESTIONS.md.")


def read_log(path: Path) -> list[dict]:
    """Read the recorded run events, or return an empty ledger if absent."""
    try:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
    except FileNotFoundError:
        return []


def _starts(entries: list[dict], name: str) -> list[dict]:
    return [entry for entry in entries if entry["name"] == name and entry.get("event", "start") == "start"]


def latest_start(entries: list[dict], name: str) -> dict | None:
    starts = _starts(entries, name)
    return starts[-1] if starts else None


def run_header(run: dict) -> dict:
    return {key: run[key] for key in ("name", "timestamp", "config_hash", "git_commit")}


def finished_log_path(cfg: dict, *, root: Path = _REPO_ROOT) -> Path:
    """Completion records (result checksum) live beside the start ledger, which keeps one line per start/resume."""
    log = root / cfg["eval"]["test_run_log"]
    return log.with_name(f"{log.stem}_finished.jsonl")


def cache_path(cfg: dict, run: dict, *, root: Path = _REPO_ROOT) -> Path:
    return root / cfg["eval"]["cache_dir"] / f"{run['name']}_{run['timestamp']}.jsonl"


def _append_event(log: Path, entry: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete ledger so a restart cannot leave a partial event.
    with TemporaryDirectory(dir=log.parent) as temp_dir:
        staged = Path(temp_dir) / log.name
        with staged.open("wb") as file:
            if log.exists():
                previous = log.read_bytes()
                file.write(previous)
                if previous and not previous.endswith(b"\n"):
                    file.write(b"\n")
            file.write((json.dumps(entry, sort_keys=True) + "\n").encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        staged.replace(log)
    fd = os.open(log.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def lock(*, root: Path = _REPO_ROOT) -> Iterator[None]:
    """Serialize CLI evaluations across authorization, scoring, and publication."""
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _require_run_config(cfg: dict, name: str) -> None:
    if cfg["eval"] != load_config()["eval"]:
        raise RerunRefused("The eval config must match the shipped config.")
    guard.require_frozen(f"Test run {name!r}")


def _seeds(cfg: dict) -> list[int]:
    return list(cfg.get("project", {}).get("seeds", cfg.get("seeds", [42, 43, 44])))


def start(cfg: dict, name: str, *, root: Path = _REPO_ROOT) -> dict:
    """Check the evaluation config, freeze flag, and approvals, then log the run."""
    _require_run_config(cfg, name)
    log = root / cfg["eval"]["test_run_log"]
    previous = _starts(read_log(log), name)
    n_prev = len(previous)
    if n_prev:
        approval = re.compile(rf"^\s*(?:[-*+]\s+)?Re-run approved: {re.escape(name)} \(owner, reason: \s*\S.*\)\s*$")
        decisions = root / "coord" / "DECISIONS.md"
        n_approved = 0
        if os.environ.get("TRADELENS_RERUN") == name and decisions.is_file():
            n_approved = sum(bool(approval.match(line)) for line in decisions.read_text(encoding="utf-8").splitlines())
        if n_approved < n_prev:
            raise RerunRefused(
                f"Test run {name!r} has already completed {n_prev} time(s). "
                f"Record one '- Re-run approved: {name} (owner, reason: <non-empty reason>)' line per re-run "
                f"in coord/DECISIONS.md, then set TRADELENS_RERUN={name}."
            )

    timestamp = datetime.now(UTC)
    results_dir = root / cfg["eval"]["results_dir"]
    # Approved re-runs can start in the same second as a previous run.
    used = {entry.get("timestamp") for entry in previous}
    while (
        timestamp.strftime(_TIMESTAMP) in used
        or (results_dir / f"{name}_{timestamp.strftime(_TIMESTAMP)}.json").exists()
    ):
        timestamp += timedelta(seconds=1)
    run = {
        "name": name,
        "timestamp": timestamp.strftime(_TIMESTAMP),
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seeds": _seeds(cfg),
    }
    # Log the start, not the finish: a run that crashes after seeing test data still counts as a run (AC8.1).
    entry = run_header(run)
    entry["path"] = str((results_dir / f"{name}_{run['timestamp']}.json").relative_to(root, walk_up=True))
    _append_event(log, entry)
    return run


def _resumable_start(cfg: dict, name: str, entries: list[dict], root: Path) -> dict:
    entry = latest_start(entries, name)
    if entry is None:
        raise RerunRefused(f"Test run {name!r} has no logged start to resume.")
    finished = any(
        event["name"] == name and event["timestamp"] == entry["timestamp"]
        for event in read_log(finished_log_path(cfg, root=root))
    )
    if finished or (root / entry["path"]).exists():
        raise RerunRefused(f"Test run {name!r} is already finished.")
    if entry["config_hash"] != config_hash(cfg):
        raise RerunRefused(f"Test run {name!r} was started with a different config.")
    if entry["git_commit"] != git_commit():
        raise RerunRefused(f"Test run {name!r} was started at a different commit.")
    return entry


def resumable_start(cfg: dict, name: str, *, root: Path = _REPO_ROOT) -> dict:
    """Find the start a CLI resume can continue before inspecting its cache."""
    _require_run_config(cfg, name)
    return _resumable_start(cfg, name, read_log(root / cfg["eval"]["test_run_log"]), root)


def resume(cfg: dict, name: str, *, root: Path = _REPO_ROOT, options: dict | None = None) -> dict:
    """Continue the latest unfinished start for this config and commit."""
    from tradelens.answer_cache import AnswerCache

    _require_run_config(cfg, name)
    log = root / cfg["eval"]["test_run_log"]
    entries = read_log(log)
    entry = _resumable_start(cfg, name, entries, root)
    header = run_header(entry)
    path = cache_path(cfg, header, root=root)
    if options is not None:
        cached_answers = AnswerCache(path, header | {"options": options}, require_existing=True).size
    else:
        cached_answers = AnswerCache(path, header).size if path.exists() else 0
    history = [
        {"resumed_at": event["resumed_at"], "cached_answers": event["cached_answers"]}
        for event in entries
        if event.get("event") == "resumed" and event["name"] == name and event["timestamp"] == entry["timestamp"]
    ]
    current = {"resumed_at": datetime.now(UTC).strftime(_TIMESTAMP), "cached_answers": cached_answers}
    _append_event(log, {"event": "resumed", "name": name, "timestamp": entry["timestamp"], **current})
    return {**header, "seeds": _seeds(cfg), "resumed": [*history, current]}


def finish(cfg: dict, run: dict, payload: dict, *, root: Path = _REPO_ROOT) -> Path:
    """Publish the result file of a run that start() has already logged."""
    settings = cfg["eval"]
    path = root / settings["results_dir"] / f"{run['name']}_{run['timestamp']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        staged.write_text(
            json.dumps({"provenance": run, "payload": payload}, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        with staged.open("rb") as file:
            os.fsync(file.fileno())
        os.link(staged, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _append_event(
        finished_log_path(cfg, root=root),
        {
            "event": "finished",
            "name": run["name"],
            "timestamp": run["timestamp"],
            "sha256": sha256_file(path),
            "path": str(path.relative_to(root, walk_up=True)),
        },
    )
    return path
