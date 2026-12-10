"""Check sealed evaluation prerequisites without opening held-out inputs."""

import subprocess

from run_test_eval import archive_cfg, latest_start

from tradelens import intent_models as im
from tradelens import local_ollama, testrun
from tradelens.config import _REPO_ROOT, load_config
from tradelens.data import sha256_file

_SECTIONS = ("quant", "redteam", "rag", "classifier")


def ollama_check(cfg: dict) -> tuple[bool, str]:
    tags = dict.fromkeys([cfg["llm"]["ollama_model"], *cfg["classifier"].get("compare_prompt_ollama", [])])
    ok = True
    details = []
    for tag in tags:
        try:
            info = local_ollama.ollama_model_info(tag)
        except local_ollama.OllamaUnavailable as exc:
            ok = False
            details.append(str(exc))
        else:
            details.append(f"{tag} {info['quantization_level']} ({info['digest']})")
    return ok, ", ".join(details)


def _checkpoint_checks(cfg: dict):
    try:
        dataset_hash = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
    except OSError as exc:
        yield False, f"Intent dataset checksum unavailable ({exc})"
        return

    settings = cfg["classifier"]
    target = im.target_settings(cfg)
    base = _REPO_ROOT / target["model_dir"]
    checkpoints = [
        (im.checkpoint_path(base, seed), im.check_intent_checkpoint, {"seed": seed}) for seed in settings["seeds"]
    ]
    if target["family"] == "setfit":
        checkpoints.append((_REPO_ROOT / settings["model_dir"], im.check_checkpoint_meta, {}))
    for path, validate, kwargs in checkpoints:
        try:
            validate(path, cfg, dataset_hash, **kwargs)
            if validate is im.check_intent_checkpoint and settings["calibration"].get("apply"):
                im.read_calibration(path, dataset_hash)
        except (OSError, ValueError, KeyError) as exc:
            yield False, f"Checkpoint {path} ({exc})"
        else:
            yield True, f"Checkpoint {path}"


def _hub_checks(cfg: dict):
    from huggingface_hub import try_to_load_from_cache

    models = dict.fromkeys(
        [
            *cfg["classifier"]["prompt_models"],
            cfg["models"]["embedding"],
            cfg["retrieval"]["reranker"]["model"],
        ]
    )
    weight_files = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    for model in models:
        try:
            present = isinstance(try_to_load_from_cache(model, "config.json"), str) and any(
                isinstance(try_to_load_from_cache(model, filename), str) for filename in weight_files
            )
        except (OSError, ValueError) as exc:
            yield False, f"Hugging Face cache {model} ({exc})"
        else:
            yield present, f"Hugging Face cache {model}"


def _git_check() -> tuple[bool, str]:
    head = testrun.git_commit()
    try:
        changes = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False, f"Git status unavailable (HEAD {head})"
    state = "dirty" if changes else "clean"
    return not changes and head != "unknown", f"Git working tree {state} (HEAD {head})"


def main() -> int:
    cfg = load_config()
    ok, detail = ollama_check(cfg)
    checks = [(ok, f"Ollama {detail}"), *_checkpoint_checks(cfg), *_hub_checks(cfg), _git_check()]
    paths = (
        cfg["data"]["processed_path"],
        f"{cfg['results']['dir']}/selection.json",
        f"{cfg['cards']['dir']}/index.json",
    )
    checks.extend(((_REPO_ROOT / path).is_file(), path) for path in paths)
    try:
        testrun.require_freeze_answer()
    except testrun.RerunRefused as exc:
        checks.append((False, str(exc)))
    else:
        checks.append((True, "Owner's written freeze answer is present"))

    try:
        entries = testrun.read_log(_REPO_ROOT / cfg["eval"]["test_run_log"])
    except (OSError, ValueError) as exc:
        checks.append((False, f"Test run ledger unreadable ({exc})"))
    else:
        for name in _SECTIONS:
            entry = latest_start(entries, name)
            if entry is None:
                status = "not started"
            elif (_REPO_ROOT / entry["path"]).is_file():
                status = "finished"
                if name == "quant":
                    path = f"{archive_cfg(cfg, entry)['cards']['dir']}/index.json"
                    checks.append(((_REPO_ROOT / path).is_file(), path))
            else:
                status = "unfinished, use --resume"
            print(f"{name}: {status}")

    for passed, check in checks:
        print(f"{'OK' if passed else 'FAIL'} {check}")

    for name in _SECTIONS:
        backend = " --backend ollama" if name in ("redteam", "rag") else ""
        for resume, redirect in (("", ">"), (" --resume", ">>")):
            print(
                f"FREEZE=1 setsid nohup .venv/bin/python scripts/run_test_eval.py {name}{backend}{resume}"
                f" {redirect} eval/results/{name}.log 2>&1 &"
            )
    return 0 if all(passed for passed, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
