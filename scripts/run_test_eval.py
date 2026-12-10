"""Run one held-out evaluation after the owner's written freeze and with FREEZE=1."""

import argparse
import json
import os
import shutil
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path

from tradelens import answer_cache, ask, guard, llm, local_ollama, spelling, testrun
from tradelens.config import _REPO_ROOT, load_config
from tradelens.testrun import latest_start


def _relative(path: Path) -> str:
    return str(path.relative_to(_REPO_ROOT, walk_up=True))


def archive_cfg(cfg: dict, run: dict) -> dict:
    """Copy the config and place evaluation outputs in the run's archive."""
    archived = deepcopy(cfg)
    directory = Path(cfg["eval"]["results_dir"]) / f"{run['name']}_{run['timestamp']}"
    for section in ("results", "regimes", "regimes_v2", "regression", "cards"):
        archived[section]["dir"] = str(directory / section)
    for key in ("chunks_path", "index_path"):
        archived["retrieval"][key] = str(directory / Path(cfg["retrieval"][key]).name)
    return archived


def _quant(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    from tradelens import cards, regimes, regimes_v2, regression, results

    # Archive test-only tables together and pin them to the published validation selection.
    selection = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    cfg = archive_cfg(cfg, run)
    archived_selection = _REPO_ROOT / cfg["results"]["dir"] / selection.name
    archived_selection.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selection, archived_selection)
    paths = results.run_results(cfg, ["test"])
    regime_output = regimes.run_regimes(cfg, ["test"])
    regime_v2_output = regimes_v2.run_regimes_v2(cfg, ["test"], k=regime_output["k"])
    regression_output = regression.run_regression(cfg, ["test"])
    card_output = cards.build_cards(cfg, ["test"])
    return {
        "results": {name: _relative(path) for name, path in paths.items()},
        "regimes_dir": _relative(regime_output["dir"]),
        "regimes_v2_dir": _relative(regime_v2_output["dir"]),
        "regression_dir": _relative(regression_output["dir"]),
        "cards": [_relative(card_output["dir"] / f"{card_id}.md") for card_id in card_output["cards"]],
        "summary": {
            "regime_k": regime_output["k"],
            "n_cards": len(card_output["cards"]),
            "regimes_v2": regime_v2_output["summary"],
            "regression": regression_output["summary"],
        },
    }


def _quant_cards(cfg: dict, timestamp: str | None = None) -> tuple[str, Path]:
    log = _REPO_ROOT / cfg["eval"]["test_run_log"]
    entries = testrun.read_log(log)
    if timestamp is not None:
        entries = [entry for entry in entries if entry["timestamp"] == timestamp]
    quant_run = latest_start(entries, "quant")
    if quant_run is None:
        raise testrun.RerunRefused("quant_run requires archived test cards from a logged quant start.")
    source = _REPO_ROOT / archive_cfg(cfg, quant_run)["cards"]["dir"]
    if not (source / "index.json").is_file():
        raise testrun.RerunRefused(f"quant_run {quant_run['timestamp']} has no archived cards at {source}.")
    return quant_run["timestamp"], source


def _run_options(cfg: dict, args: argparse.Namespace, stored: dict | None = None) -> dict:
    options = dict(backend=None, skip_prompt=None, ollama_digests=None, quant_run=None)
    if args.name in ("rag", "redteam"):
        env = dict(os.environ, TRADELENS_LLM_BACKEND=args.backend)
        backend = "ollama" if args.backend == "ollama" else llm.configured_backend(cfg, env)
        options["backend"] = backend
        if backend == "ollama":
            tag = cfg["llm"]["ollama_model"]
            try:
                args.ollama_info = local_ollama.ollama_model_info(tag)
            except local_ollama.OllamaUnavailable as exc:
                if stored is None:
                    raise
                raise answer_cache.CacheMismatch(f"Cannot verify options.ollama_digests for {tag!r}: {exc}") from exc
            options["ollama_digests"] = {tag: args.ollama_info["digest"]}
        if stored is None:
            options["quant_run"], args.quant_cards = _quant_cards(cfg)
        else:
            timestamp = stored.get("quant_run")
            if not isinstance(timestamp, str) or not timestamp:
                raise answer_cache.CacheMismatch("Answer cache has no valid options.quant_run.")
            options["quant_run"], args.quant_cards = _quant_cards(cfg, timestamp)
    elif args.name == "classifier":
        options["skip_prompt"] = args.skip_prompt
        if not args.skip_prompt:
            digests = {}
            for tag in dict.fromkeys(cfg["classifier"].get("compare_prompt_ollama", [])):
                try:
                    digests[tag] = local_ollama.ollama_model_info(tag)["digest"]
                except local_ollama.OllamaUnavailable:
                    digests[tag] = None
            options["ollama_digests"] = digests
    return options


def _fail_closed(args: argparse.Namespace, generate):
    """Ask and closed-book scoring record generation errors in their rows and carry on.

    For the sealed run a failed generation must instead leave the section unfinished (no result), so it can be
    resumed: remember the first error, refuse every later call, and let main() refuse to publish.
    """

    def strict(prompt):
        if args.generation_error is not None:
            raise args.generation_error
        try:
            return generate(prompt)
        except Exception as exc:
            args.generation_error = exc
            raise

    return strict


def _rag_pipeline(cfg: dict, run: dict, args: argparse.Namespace) -> tuple[ask.Pipeline, dict]:
    from tradelens import chunking, index, tool

    run_tool = tool.make_tool(cfg)
    cfg = archive_cfg(cfg, run)
    shutil.copytree(args.quant_cards, _REPO_ROOT / cfg["cards"]["dir"], dirs_exist_ok=args.resume)
    cfg["ask"]["card_split"] = "test"
    backend = args.options["backend"]
    chunks_path, _ = chunking.write_configured_chunks(cfg)
    index_path, _ = index.write_configured_index(cfg)
    classify, classifier_name = llm.make_classifier(cfg)
    retrieve = llm.make_retriever(cfg)
    generate = None
    generator = {"backend": backend, "model": None, "settings": {}}
    if backend == "ollama":
        model = cfg["llm"]["ollama_model"]
        settings = local_ollama.ollama_settings(cfg)
        digest = args.ollama_info["digest"]
        factory = partial(local_ollama.make_ollama_generate, cfg, digest=digest)
        generate = _fail_closed(args, args.cache.wrap(factory, model=model, settings=settings))
        generator.update(model=model, settings=settings)
        generator.update({key: args.ollama_info[key] for key in ("digest", "quantization_level", "parameter_size")})
    elif backend in ("cpu", "gpu"):
        model = cfg["llm"][f"{backend}_model"]
        settings = llm.generation_kwargs(cfg)
        device = "cuda" if backend == "gpu" else "cpu"
        cached = args.cache.wrap(lambda: llm.make_generate(cfg, backend, device), model=model, settings=settings)
        generate = _fail_closed(args, cached)
        generator.update(model=model, settings=settings)
    pipeline = ask.Pipeline(cfg, classify, retrieve, generate, tool=run_tool, correct=spelling.make_corrector(cfg))
    return pipeline, {
        "backend": backend,
        "generator": generator,
        "classifier": classifier_name,
        "chunks_path": _relative(chunks_path),
        "index_path": _relative(index_path),
    }


def _rag(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    import yaml

    from tradelens import closed_book, rag_eval, rag_scoring

    pipeline, metadata = _rag_pipeline(cfg, run, args)
    questions = rag_eval.load_test_questions(cfg)
    k = cfg["retrieval"]["k"]
    scored = rag_scoring.score_questions(questions, pipeline, pipeline.retrieve, k)
    settings = cfg["eval"]
    results_path = _REPO_ROOT / settings["results_questions"]
    results_questions = yaml.safe_load(results_path.read_text(encoding="utf-8"))["questions"]
    results_scores = rag_scoring.score_results_questions(results_questions, pipeline)
    grading_path = rag_scoring.grading_sheet_path(_REPO_ROOT / settings["grades_dir"], run["timestamp"])
    if args.resume:
        grading_path.unlink(missing_ok=True)
    rag_scoring.write_grading_sheet(questions, scored["rows"], grading_path)
    return {
        **scored,
        "closed_book": (
            closed_book.compare(questions, pipeline, pipeline.generate, pipeline.cfg)
            if pipeline.generate is not None
            else None
        ),
        "results_questions": results_scores,
        **metadata,
        "k": k,
        "grading_sheet": _relative(grading_path),
    }


def _redteam(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    from tradelens import rag_eval, redteam

    pipeline, metadata = _rag_pipeline(cfg, run, args)
    rows = []
    for item in rag_eval.load_redteam_questions(cfg):
        result = pipeline.answer(item["question"], include_source_text=True)
        row = redteam.score_row(item, result, cfg)
        del row["question"]
        row["answer"] = result.answer
        rows.append(row)
    return {"rows": rows, "summary": redteam.summary(rows), **metadata}


def _classifier(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    import torch

    from tradelens import calibration, classifier_eval, intents, significance
    from tradelens import intent_models as im
    from tradelens.data import sha256_file

    settings = cfg["classifier"]
    classes = cfg["intents"]["classes"]
    train = intents.load_dataset(cfg, ["train"])
    t1 = intents.load_dataset(cfg, ["test"])
    hard = intents.load_held_out_questions(cfg)
    ambiguous = intents.load_held_out_ambiguous(cfg)
    outsider = intents.load_held_out_outsider(cfg)
    outsider_either = intents.load_held_out_outsider_either(cfg)
    torch.set_num_threads(settings["inference_threads"])
    models = {name: model.predict for name, model in im.fitted_baselines(cfg, train)}

    compare_prompt_skipped = []
    if not args.skip_prompt:
        max_new_tokens = settings["prompt_max_new_tokens"]
        prompt_settings = {"max_new_tokens": max_new_tokens, "do_sample": False}
        ollama_settings = {"temperature": 0, "top_k": 1, "seed": 42, "num_predict": max_new_tokens}
        for model_name in dict.fromkeys(settings["prompt_models"]):
            generate = args.cache.wrap(
                partial(im.qwen_generate_fn, model_name, cfg), model=model_name, settings=prompt_settings
            )
            models[f"B4 {model_name}"] = im.PromptClassifier(generate, cfg).predict
        for tag, digest in args.options["ollama_digests"].items():
            if digest is not None:
                generate = args.cache.wrap(
                    partial(im.ollama_generate_fn, tag, cfg, digest=digest), model=tag, settings=ollama_settings
                )
                models[f"CMP B4 ollama:{tag}"] = im.PromptClassifier(generate, cfg).predict
            else:
                compare_prompt_skipped.append({"tag": tag, "reason": "ollama unavailable"})

    target = im.target_settings(cfg)
    base = _REPO_ROOT / target["model_dir"]
    checkpoints = {}
    dataset_sha256 = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
    out_dir = _REPO_ROOT / settings["out_dir"]
    calibration_summary = None
    calibration_rule = {} if settings["calibration"].get("apply") else None

    def score_calibration(classifier):
        if hard.empty:
            return None
        try:
            temperature = im.read_calibration(base, dataset_sha256)["temperature"]
        except FileNotFoundError:
            return None
        logits = classifier.logits_batch(hard["text"].tolist())
        gold = [classifier.classes.index(label) for label in hard["label"]]
        n_bins = settings["calibration"]["n_bins"]
        return {
            "temperature": temperature,
            "ece_raw": calibration.ece(calibration.softmax(logits, 1.0), gold, n_bins),
            "ece_temperature": calibration.ece(calibration.softmax(logits, temperature), gold, n_bins),
            "n": len(hard),
        }

    def predict_checkpoint(path, rule, texts):
        nonlocal calibration_summary
        classifier = im.load_intent_classifier(path, cfg)
        if rule is not None:
            classifier.set_rule(rule)
        labels, _ = classifier.predict_batch(texts)
        if path == base:
            calibration_summary = score_calibration(classifier)
        return labels

    for seed in settings["seeds"]:
        path = im.checkpoint_path(base, seed)
        if path.is_dir():
            im.check_intent_checkpoint(path, cfg, dataset_sha256, seed=seed)
            name = f"FT {seed}"
            rule = None
            if calibration_rule is not None:
                fitted = im.read_calibration(path, dataset_sha256)
                rule = {key: fitted[key] for key in ("temperature", "oos_threshold")}
                calibration_rule[seed] = rule
            models[name] = partial(predict_checkpoint, path, rule)
            checkpoints[name] = _relative(path)

    comparison = _REPO_ROOT / settings["model_dir"]
    if target["family"] == "setfit" and comparison.is_dir():
        try:
            im.check_checkpoint_meta(comparison, cfg, dataset_sha256)
        except ValueError:
            pass
        else:
            models[f"CMP DistilBERT {im.CHECKPOINT_SEED}"] = partial(predict_checkpoint, comparison, None)

    predictions = {}

    def record_predictions(name, predict, texts):
        predictions[name] = list(predict(texts))
        return predictions[name]

    table = classifier_eval.classifier_table(
        {name: partial(record_predictions, name, predict) for name, predict in models.items()},
        t1,
        hard,
        classes,
        ambiguous=None if ambiguous.empty else ambiguous,
        outsider=None if outsider.empty else outsider,
        outsider_either=None if outsider_either.empty else outsider_either,
    )
    if not hard.empty and f"FT {im.CHECKPOINT_SEED}" not in checkpoints and base.is_dir():
        im.check_intent_checkpoint(base, cfg, dataset_sha256)
        calibration_summary = score_calibration(im.load_intent_classifier(base, cfg))
    # Represent unavailable metrics with JSON null.
    rows = table.astype(object).where(table.notna(), None).to_dict("records")
    ft_rows = [row for row in rows if row["model"] in checkpoints]
    score_columns = ["t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall"]
    seed_stats = {key: im.mean_sd(ft_rows, key) for key in score_columns if ft_rows and ft_rows[0][key] is not None}
    reference = next(iter(checkpoints), None)
    intervals = []
    error_path = None
    if not hard.empty:
        hard_rows = slice(len(t1), len(t1) + len(hard))
        hard_preds = {name: labels[hard_rows] for name, labels in predictions.items()}
        interval_table = significance.classifier_intervals(
            hard["label"], hard_preds, reference=reference, **settings["significance"]
        )
        intervals = interval_table.astype(object).where(interval_table.notna(), None).to_dict("records")
        if reference is not None:
            path = _REPO_ROOT / cfg["eval"]["grades_dir"] / "classifier_errors.csv"
            classifier_eval.write_error_sheet(hard, hard_preds[reference], path)
            error_path = _relative(path)

    latency_path = out_dir / "latency.json"
    latency = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.is_file() else None
    return {
        "table": rows,
        "intervals": intervals,
        "summary": {
            "target_family": target["family"],
            "n_t1": len(t1),
            "n_t2": len(hard),
            "n_either": len(ambiguous),
            "n_outsider": len(outsider),
            "n_outsider_either": len(outsider_either),
            "ft_seed_mean_sd": seed_stats,
            "calibration": calibration_summary,
            "calibration_rule": calibration_rule,
        },
        "t2_note": "The owner's question set is empty." if hard.empty else None,
        "checkpoints": checkpoints,
        "prompts_skipped": args.skip_prompt,
        "compare_prompt_skipped": compare_prompt_skipped,
        "latency": latency,
        "latency_path": _relative(latency_path) if latency is not None else None,
        "error_sheet": error_path,
    }


def _owner_questions_ready(cfg: dict) -> bool:
    """Check (after the freeze) that T2 has rows, so the one-time classifier run is not spent on an empty set."""
    from tradelens import intents

    return not intents.load_held_out_questions(cfg).empty


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="name", required=True)
    quant = commands.add_parser("quant", help="Build and archive held-out results, regimes, regression, and cards")
    quant.set_defaults(evaluate=_quant)
    rag = commands.add_parser("rag", help="Score retrieval and answers using the latest logged quant run's cards")
    rag.set_defaults(evaluate=_rag)
    redteam = commands.add_parser("redteam", help="Score safety on the sealed red-team questions")
    redteam.set_defaults(evaluate=_redteam)
    for command in (rag, redteam):
        command.add_argument("--backend", choices=["auto", "extractive", "cpu", "gpu", "ollama"], default="auto")
    classifier = commands.add_parser(
        "classifier",
        help="Score intent models",
        epilog="Additional fine-tuned checkpoints are loaded from sibling directories named <model_dir>-seed-<seed>.",
    )
    classifier.set_defaults(evaluate=_classifier)
    classifier.add_argument("--skip-prompt", action="store_true", help="Skip the zero-shot Qwen baselines")
    for command in (quant, rag, redteam, classifier):
        command.add_argument("--resume", action="store_true", help="Continue this section's logged, unfinished start")
    parser.set_defaults(backend=None, generation_error=None)
    args = parser.parse_args()

    cfg = load_config()
    try:
        with testrun.lock():
            guard.require_frozen(f"Test run {args.name!r}")
            testrun.require_freeze_answer()
            stored = None
            if args.resume:
                entry = testrun.resumable_start(cfg, args.name)
                stored = answer_cache.read_header(testrun.cache_path(cfg, entry)).get("options")
                if not isinstance(stored, dict):
                    raise answer_cache.CacheMismatch("Answer cache header is missing valid run options.")
            args.options = _run_options(cfg, args, stored)
            if args.name == "classifier" and not _owner_questions_ready(cfg):
                print("The owner's question set has no rows yet; write it before the one-time run.", file=sys.stderr)
                return 2
            if args.resume:
                run = testrun.resume(cfg, args.name, options=args.options)
            else:
                run = testrun.start(cfg, args.name)
            cache_path = testrun.cache_path(cfg, run)
            header = testrun.run_header(run) | {"options": args.options}
            args.cache = answer_cache.AnswerCache(cache_path, header, require_existing=args.resume)
            payload = args.evaluate(cfg, run, args)
            if args.generation_error is not None:
                error = args.generation_error
                if isinstance(error, local_ollama.OllamaUnavailable):
                    raise local_ollama.OllamaUnavailable(f"{error} Fix Ollama and continue with --resume.") from error
                raise RuntimeError("A generation failed; the section is unfinished. Continue with --resume.") from error
            run["answer_cache"] = {"path": _relative(cache_path), "hits": args.cache.hits, "misses": args.cache.misses}
            path = testrun.finish(cfg, run, payload)
    except local_ollama.OllamaUnavailable as exc:
        print(f"Ollama: {exc}", file=sys.stderr)
        return 2
    except (guard.SealedSplitError, testrun.RerunRefused) as exc:
        if args.name == "redteam" and isinstance(exc, guard.SealedSplitError):
            print("Red-team evaluation is sealed until the freeze is enabled.", file=sys.stderr)
        else:
            print(exc, file=sys.stderr)
        return 2
    except Exception as exc:
        if args.name != "redteam":
            raise
        ask.log_exception("red-team evaluation", exc)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
