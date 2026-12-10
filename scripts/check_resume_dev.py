"""Dev-only proof of the restart-safe 7B path: RAG and closed-book answers on eval/rag_dev.yaml via local Ollama.

Uses the same pieces as the sealed runner (`local_ollama` generator, `answer_cache.AnswerCache`, `ask.Pipeline`,
`closed_book.compare`) on the dev questions only. Kill it at any point and run the same command again: answers
already in the cache are not generated again. Never reads the test split or any sealed file.

Usage: python scripts/check_resume_dev.py <label> [--compare eval/results/closed_book_dev/ollama-7B-q4.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tradelens import answer_cache, ask, closed_book, llm, local_ollama, rag_eval, spelling, tool  # noqa: E402
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label", help="Filename stem for the cache and the JSON report")
    parser.add_argument("--compare", type=Path, help="Recorded dev report whose rows the answers are compared with")
    args = parser.parse_args()
    if not args.label or Path(args.label).name != args.label or args.label in {".", ".."}:
        parser.error("label must be a filename stem")

    cfg = load_config()
    questions, source = rag_eval.load_dev_questions(cfg)
    tag = cfg["llm"]["ollama_model"]
    info = local_ollama.ollama_model_info(tag)  # fails loudly before anything is generated
    header = {"name": f"dev_{args.label}", "timestamp": "dev", "config_hash": config_hash(cfg)}
    header["git_commit"] = git_commit()
    cache = answer_cache.AnswerCache(_REPO_ROOT / cfg["eval"]["cache_dir"] / f"dev_{args.label}.jsonl", header)
    cached_at_start = cache.size
    generate = cache.wrap(
        lambda: local_ollama.make_ollama_generate(cfg), model=tag, settings=local_ollama.ollama_settings(cfg)
    )
    errors = []

    def strict_generate(prompt):
        try:
            return generate(prompt)
        except Exception as exc:  # closed_book/ask record errors per row; a dev proof must not hide them
            errors.append(exc)
            raise

    classify, _ = llm.make_classifier(cfg)
    pipeline = ask.Pipeline(
        cfg, classify, llm.make_retriever(cfg), strict_generate, tool=tool.make_tool(cfg),
        correct=spelling.make_corrector(cfg),
    )  # fmt: skip
    result = closed_book.compare(questions, pipeline, strict_generate, cfg)
    if errors:
        print(f"{len(errors)} generation error(s); run again to resume: {errors[0]!r}", file=sys.stderr)
        return 1
    report = {
        "provenance": {**header, "questions_path": source},
        "generator": {"backend": "ollama", "settings": local_ollama.ollama_settings(cfg), **info},
        "answer_cache": {"cached_at_start": cached_at_start, "hits": cache.hits, "misses": cache.misses},
        **result,
    }
    if args.compare:
        recorded = {row["id"]: row for row in json.loads(args.compare.read_text(encoding="utf-8"))["rows"]}
        fields = ("rag_text", "rag_refusal", "closed_book_text")
        differing = [row["id"] for row in result["rows"] if any(row[f] != recorded[row["id"]][f] for f in fields)]
        report["compare"] = {
            "path": str(args.compare),
            "identical_rows": len(result["rows"]) - len(differing),
            "differing_ids": differing,
            "n": len(result["rows"]),
        }
    out = _REPO_ROOT / "eval/results/closed_book_dev" / f"{args.label}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
