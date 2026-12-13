"""The backtest tool's 2025 message is right after the freeze (review, 13 Dec 2026)."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src/tradelens"


def test_sealed_period_message_points_to_the_test_results():
    source = (SRC / "tool.py").read_text(encoding="utf-8")
    assert "held-out test year" in source and "aren't available yet" not in source
