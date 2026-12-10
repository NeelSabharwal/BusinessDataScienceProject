"""Durable per-answer storage for a single locked evaluation run."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens.testrun import RerunRefused


class CacheMismatch(RerunRefused):
    """The cache header does not match the requested run."""


def cache_key(model: str, prompt: str, settings: dict) -> str:
    data = json.dumps({"model": model, "prompt": prompt, "settings": settings}, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _write_line(file, entry: dict) -> None:
    file.write(json.dumps(entry, sort_keys=True) + "\n")
    file.flush()
    os.fsync(file.fileno())


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir_durable(path: Path) -> None:
    if path.is_dir():
        return
    _mkdir_durable(path.parent)
    path.mkdir(exist_ok=True)
    _fsync_directory(path.parent)


def _read_header(file, path: Path) -> dict:
    try:
        line = file.readline()
        stored = json.loads(line).get("header") if line.endswith(b"\n") else None
    except (ValueError, AttributeError):
        stored = None
    if not isinstance(stored, dict):
        raise CacheMismatch(f"Invalid answer cache header in {path}")
    return stored


def _missing_cache(path: Path) -> CacheMismatch:
    return CacheMismatch(f"Answer cache is missing at {path}. The owner must decide how to proceed.")


def read_header(path: Path) -> dict:
    """Read the stored protocol without opening the cache for writes."""
    try:
        with path.open("rb") as file:
            return _read_header(file, path)
    except FileNotFoundError as exc:
        raise _missing_cache(path) from exc


def _differing_fields(stored: dict, expected: dict) -> list[str]:
    return sorted(
        key
        for key in stored.keys() | expected.keys()
        if key not in stored or key not in expected or stored[key] != expected[key]
    )


class AnswerCache:
    def __init__(self, path: Path, header: dict, *, require_existing: bool = False):
        self.path = Path(path)
        self.hits = 0
        self.misses = 0
        self._answers: dict[str, str] = {}
        if require_existing or self.path.exists():
            try:
                self._read(header)
            except FileNotFoundError as exc:
                raise _missing_cache(self.path) from exc
        else:
            _mkdir_durable(self.path.parent)
            with TemporaryDirectory(dir=self.path.parent) as temp_dir:
                staged = Path(temp_dir) / self.path.name
                with staged.open("w", encoding="utf-8") as file:
                    _write_line(file, {"header": header})
                os.link(staged, self.path)
                _fsync_directory(self.path.parent)

    def _read(self, header: dict) -> None:
        with self.path.open("r+b") as file:
            stored = _read_header(file, self.path)
            if stored != header:
                fields = _differing_fields(stored, header)
                if (
                    "options" in fields
                    and isinstance(stored.get("options"), dict)
                    and isinstance(header.get("options"), dict)
                ):
                    fields.remove("options")
                    fields.extend(f"options.{key}" for key in _differing_fields(stored["options"], header["options"]))
                raise CacheMismatch(f"Answer cache header differs in {', '.join(fields)} at {self.path}")

            header_end = file.tell()
            end = file.seek(0, os.SEEK_END)
            file.seek(header_end)
            while file.tell() < end:
                offset = file.tell()
                line = file.readline()
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("Incomplete JSONL line")
                    entry = json.loads(line)
                except ValueError:
                    if file.tell() != end:
                        raise
                    file.truncate(offset)
                    file.flush()
                    os.fsync(file.fileno())
                    break
                self._answers[entry["key"]] = entry["answer"]

    @property
    def size(self) -> int:
        return len(self._answers)

    def wrap(self, factory: Callable[[], Callable[[str], str]], *, model: str, settings: dict) -> Callable[[str], str]:
        generate = None
        settings = dict(settings)

        def cached_generate(prompt: str) -> str:
            nonlocal generate
            key = cache_key(model, prompt, settings)
            if key in self._answers:
                self.hits += 1
                return self._answers[key]
            self.misses += 1
            if generate is None:
                generate = factory()
            answer = generate(prompt)
            with self.path.open("a", encoding="utf-8") as file:
                _write_line(file, {"key": key, "model": model, "answer": answer})
            self._answers[key] = answer
            return answer

        return cached_generate
