"""Draw the report figures from the committed held-out results (no evaluation is run)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tradelens import targets, testrun  # noqa: E402
from tradelens.config import _REPO_ROOT, load_config  # noqa: E402

INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
SETFIT = "#2563a8"
PROMPT = "#c2571a"
OTHER = "#b8bec7"
plt.rcParams["font.family"] = ["Fira Sans", "DejaVu Sans"]

LABELS = {
    "B0": "B0 majority class",
    "B1": "B1 keyword rules",
    "B2": "B2 TF-IDF + logistic reg.",
    "B3": "B3 frozen DistilBERT + LR",
    "B4 Qwen/Qwen2.5-0.5B-Instruct": "B4 prompt, Qwen 0.5B",
    "B4 Qwen/Qwen2.5-1.5B-Instruct": "B4 prompt, Qwen 1.5B",
    "CMP B4 ollama:qwen2.5:7b-instruct": "Prompt, Qwen 7B (no training)",
    "CMP DistilBERT 42": "DistilBERT fine-tuned",
    "FT 42": "SetFit fine-tuned (ours)",
}


def classifier_figure(out: Path) -> Path:
    cfg = load_config()
    settings = cfg["eval"]
    result = targets.latest_result(
        _REPO_ROOT / settings["results_dir"],
        "classifier",
        ledger=testrun.read_log(_REPO_ROOT / settings["test_run_log"]),
    )
    if result is None:
        raise SystemExit("No held-out classifier result in this checkout.")
    rows = [row for row in result["payload"]["intervals"] if row["model"] in LABELS]
    rows.sort(key=lambda row: row["macro_f1"])

    fig, ax = plt.subplots(figsize=(6.6, 2.55), dpi=200)
    for i, row in enumerate(rows):
        model = row["model"]
        color = SETFIT if model.startswith("FT") else PROMPT if model.startswith("CMP B4") else OTHER
        ax.barh(i, row["macro_f1"], height=0.62, color=color, edgecolor="white", linewidth=1)
        ax.errorbar(
            row["macro_f1"],
            i,
            xerr=[[row["macro_f1"] - row["macro_f1_lo"]], [row["macro_f1_hi"] - row["macro_f1"]]],
            fmt="none",
            ecolor=INK,
            elinewidth=0.9,
            capsize=2,
        )
        ax.text(row["macro_f1_hi"] + 0.012, i, f"{row['macro_f1']:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), [LABELS[row["model"]] for row in rows], fontsize=7.5, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 on the 156 hand-written hard questions (bar = 95 % bootstrap interval)", fontsize=7.5)
    ax.xaxis.label.set_color(MUTED)
    ax.tick_params(axis="x", labelsize=7, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/report_src")
    args = parser.parse_args()
    print(classifier_figure(args.out_dir / "fig_classifier.svg"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
