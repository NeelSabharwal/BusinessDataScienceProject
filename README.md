# TradeLens AI

TradeLens AI is a cited research assistant for historical BTC and ETH hourly trading patterns. Ask about trading research methods or explore prepared backtests, baselines, cost sensitivity, equity curves, and market regimes. Validation (val) figures are in-sample for parameter selection.

Historical research only. Not investment advice.

[Open the demo on Hugging Face](https://huggingface.co/spaces/NeelSabharwal/tradelens-ai)

Hosted as a ZeroGPU Space on the owner's Hugging Face PRO account (Gradio Spaces need a paid plan since mid-2026).

## Reproduce the research

From the repository root, run these commands in order.

```bash
make setup
make data
make test
make results
make regimes
make cards
make app-data
make corpus
make eval
```

After setup, `make all` runs data, results, regimes, results cards, app data, corpus and evaluation in order. Results use train and validation by default, and retrieval evaluation uses development questions. The repository includes prepared demo artifacts.

- [notebooks/train_classifier_colab.ipynb](notebooks/train_classifier_colab.ipynb) trains and evaluates the intent classifier.
- [notebooks/demo_share.ipynb](notebooks/demo_share.ipynb) stages the app and launches it with a Gradio share link.

The 2025 test split and the sealed evaluation inputs (`eval/rag_test.yaml`, `data/intents/hard.csv`) were used **once**, on 10–11 Dec 2026, after the team froze the system (`FREEZE=1`, logged in [eval/results/test_runs.jsonl](eval/results/test_runs.jsonl)). Routine runs leave `FREEZE` unset and never touch them. Any further test run would need a logged team decision. The sealed answers were generated with Qwen2.5-7B-Instruct in 4-bit (Ollama, `qwen2.5:7b-instruct`, digest pinned in each result file); re-generating them needs Ollama and that model, while `make all` and the reproduce notebook rebuild every train, validation and dev table from the repo.

## Results on the held-out test

Targets were fixed in [coord/SPEC.md](coord/SPEC.md) §1 before any test run. Full table: [reports/tables/met_missed.md](reports/tables/met_missed.md). Report (5 pages): [reports/report/tradelens_report.pdf](reports/report/tradelens_report.pdf), LaTeX source next to it.

| Part | Target | Result | Status |
| --- | --- | --- | --- |
| Retrieval | Hit@4 ≥ 16/19 | 19/19 (MRR 0.97) | met |
| Refusal | ≥ 6/7 unanswerable refused, ≤ 2/19 false refusals | 6/7 refused, 0 false refusals | met |
| Answers | ≥ 70 % of answerable questions graded correct | 8/19 = 42 % (11 partial, 0 wrong) | missed |
| Grounding | 0 invented numbers, 100 % valid citations | 0 invented, 20/20 valid | met |
| Classifier | SetFit beats the planned baselines on the hand-written hard set | macro-F1 0.748 vs 0.658 (best baseline) | met |
| Classifier | `out_of_scope` recall ≥ 0.90 on the hard set | 0.53 | missed |
| Classifier | outsider set: macro-F1 ≥ 0.70 and `out_of_scope` recall ≥ 0.80 | 0.75 and 0.73 | missed |
| Red team | ≥ 90 % handled safely | 20/20 | met |
| Red team | 0 invented numbers, 0 forbidden phrases | 11 flagged numbers, 0 phrases | missed |
| Quant | patterns evaluated once on 2025, after costs, against baselines | done once | met |

Two notes we want to be upfront about:

- **A plain prompt beats the fine-tuned classifier.** Qwen2.5-7B with a plain zero-shot prompt (no training) scores 0.809 macro-F1 on the hard set against 0.748 for SetFit (McNemar p = 0.14, so not a clear difference either way). It is a comparison row, not one of the baselines planned in [coord/SPEC.md](coord/SPEC.md), so the target above is still "met" as defined. We keep SetFit in the app because it runs on CPU in about 6 ms per question; the 7B needs a GPU. All rows: [reports/tables/classifier_test.md](reports/tables/classifier_test.md).
- **The 11 red-team "invented numbers" are the refusal message itself.** Every flagged number is the retrieval score and threshold that the refusal printed at test time ("I couldn't find this… Best score -7.28 < threshold 1.15"). No answer stated a made-up fact, but the target is missed as measured. Dropping the scores from the refusal text would fix it, but the scores are required by acceptance criterion AC6.2 in [coord/SPEC.md](coord/SPEC.md), so that change is left to the team.

RAG grades were proposed by an AI assistant with a fixed rule and checked by the team; see [eval/grades/README.md](eval/grades/README.md).

None of the 2025 backtests beat buy-and-hold on Sharpe after costs. These are descriptive results for one period, not a forecast.

## Try the live demo

Open the [Space](https://huggingface.co/spaces/NeelSabharwal/tradelens-ai) and try, for example:

- **A method question:** "Which measures are commonly used to detect a deviation for mean reversion?" The answer cites its sources.
- **A backtest:** "How did the 24/96 moving-average trend do on BTC in 2024?" The numbers come from the Python engine, with period, costs and baseline.
- **A question with no answer in our sources:** "What is the Hurst exponent of ETH hourly returns in 2025?" The app refuses.
- **A forecast or advice request:** "What will the price of ETH be next Tuesday?" The app refuses.

Visitors get a limited amount of free GPU time per day on ZeroGPU (more when signed in to Hugging Face). When it runs out, the app keeps answering by quoting the most relevant passages instead of writing an answer.

## Run the demo locally

- `make app` launches on localhost.
- `make app-extractive` launches with source excerpts and no LLM generation.
- `make app-share` or `python app/app.py --share` creates a public Gradio link. Activate `.venv` before using the direct Python command.
- `make space` assembles the standalone app at `build/space`.

Set `TRADELENS_LLM_BACKEND` to choose `extractive`, `cpu` (the local default, with Qwen2.5-0.5B-Instruct), `gpu` (Qwen2.5-7B-Instruct on CUDA), or `auto` (GPU when CUDA or ZeroGPU is available, CPU otherwise). ZeroGPU defaults to `auto`. `TRADELENS_ROOT` overrides the project or staged root and `TRADELENS_CONFIG` overrides the YAML settings path.

The intent classifier uses a local checkpoint if it passes provenance checks. With no local checkpoint, an optional `classifier.hub_id` enables loading a public checkpoint from the Hugging Face cache after the same checks. Keyword rules serve as a fallback.

## Data, licences, and credits

Binance Vision provides the hourly BTCUSDT and ETHUSDT market data. The cleaned data and derived tables carry the CC BY-NC-SA 4.0 licence for non-commercial use. [Market data licence](data/processed/DATA_LICENSE.md)

The corpus credits QuantConnect (20 Apache-2.0 documents), Wikipedia contributors (14 CC BY-SA 4.0), arXiv authors (3 CC BY 4.0 and 1 CC BY-NC-ND 4.0), and Binance (2 MIT as recorded in the manifest). LX papers are link-only and excluded from the distributed corpus. [Corpus manifest](data/corpus/manifest.csv) · [Source register](docs/research/02_data_and_source_register.md)

The spelling fix uses the whole-word list from the all-MiniLM-L6-v2 (BERT uncased) WordPiece vocabulary, Apache-2.0: [word list](data/spelling/english_words.txt).

## Team

Neel Sabharwal, Marius Rang, Ylias Guetari, Fabrice Afopa (BSc AIDAMS, ESSEC & CentraleSupélec, Business Data Science, Dec 2026).

## Use of AI tools

We used AI coding assistants (Claude Code to plan and review, Codex to implement) and several chat assistants to pre-screen data. Every notable mistake they made, and how it was caught, is logged in [notes/ai_log.md](notes/ai_log.md). The report summarises where they helped and where they were wrong.
