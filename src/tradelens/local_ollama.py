"""Greedy answer generation through a local Ollama server, for the one-time sealed test run only.

Owner, 10 Dec 2026: the sealed RAG, closed-book and red-team answers come from Qwen2.5-7B (4-bit, Ollama) on the
laptop CPU, the same tag and settings as the dev 7B runs. The app never imports this module (AC6.8: no HTTP clients
in app code); the Space serves the 7B through `llm.make_generate` on ZeroGPU.
"""

from collections.abc import Callable

import requests

from tradelens.llm import chat_messages

OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaUnavailable(RuntimeError):
    """Local Ollama cannot serve the requested model."""


def ollama_settings(cfg: dict) -> dict:
    """Return the generation options sent to Ollama (also part of every answer-cache key)."""
    settings = dict(cfg["llm"]["ollama_options"])
    settings["num_predict"] = cfg["llm"]["max_new_tokens"]
    return settings


def ollama_model_info(tag: str) -> dict:
    """Return the served model's digest and quantisation, or raise OllamaUnavailable."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        response.raise_for_status()
        for model in response.json()["models"]:
            if model["name"] == tag:
                digest = model["digest"]
                if not isinstance(digest, str) or not digest:
                    raise ValueError("Missing Ollama model digest")
                details = model["details"]
                fields = ("format", "family", "parameter_size", "quantization_level")
                return {"tag": tag, "digest": digest, **{key: details[key] for key in fields}}
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise OllamaUnavailable(f"Could not inspect {tag!r} via local Ollama.") from exc
    raise OllamaUnavailable(f"Local Ollama does not serve {tag!r}.")


def make_ollama_generate(cfg: dict, tag: str | None = None) -> Callable[[str], str]:
    """Create a greedy chat generator with the Ask system/context split."""
    model = tag or cfg["llm"]["ollama_model"]
    options = ollama_settings(cfg)

    def generate(prompt: str) -> str:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": model, "messages": chat_messages(prompt), "stream": False, "options": options},
            timeout=900,
        )
        response.raise_for_status()
        try:
            payload = response.json()
            content = payload["message"]["content"]
            if payload.get("done") is False or not isinstance(content, str):
                raise ValueError("Incomplete Ollama answer")
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaUnavailable(f"Local Ollama returned an incomplete answer for {model!r}.") from exc
        return content.strip()

    return generate
