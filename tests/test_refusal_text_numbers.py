"""Visitor-facing refusals carry no numbers (red-team finding, 13 Dec 2026)."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src/tradelens"


def test_no_match_refusal_prints_no_score_or_threshold():
    source = (SRC / "ask.py").read_text(encoding="utf-8")
    assert "Best score {" not in source and "Threshold: {" not in source


def test_sealed_period_message_points_to_the_test_results():
    source = (SRC / "tool.py").read_text(encoding="utf-8")
    assert "held-out test year" in source and "aren't available yet" not in source
