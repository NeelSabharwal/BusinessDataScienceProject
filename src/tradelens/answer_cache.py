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


class AnswerCache:
    def __init__(self, path: Path, header: dict):
        self.path = Path(path)
        self.hits = 0
        self.misses = 0
        self._answers: dict[str, str] = {}
        if self.path.exists():
            self._read(header)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.path.parent) as temp_dir:
                staged = Path(temp_dir) / self.path.name
                with staged.open("w", encoding="utf-8") as file:
                    _write_line(file, {"header": header})
                os.link(staged, self.path)

    def _read(self, header: dict) -> None:
        with self.path.open("r+b") as file:
            try:
                line = file.readline()
                stored = json.loads(line).get("header") if line.endswith(b"\n") else None
            except (ValueError, AttributeError):
                stored = None
            if not isinstance(stored, dict):
                raise CacheMismatch(f"Invalid answer cache header in {self.path}")
            if stored != header:
                fields = sorted(key for key in stored.keys() | header.keys() if stored.get(key) != header.get(key))
                raise CacheMismatch(f"Answer cache header differs in {', '.join(fields)} at {self.path}")

            end = file.seek(0, os.SEEK_END)
            file.seek(len(line))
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
