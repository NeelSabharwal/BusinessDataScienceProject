"""The held-out classifier table shows every model, prompt comparisons included (report honesty, 13 Dec 2026)."""

import importlib.util
from pathlib import Path

import pandas as pd

from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_report_tables", REPO / "scripts/build_report_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_classifier_test_table_lists_the_prompt_comparison(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    written = {p.name for p in _builder().build(load_config(), tmp_path)}
    if "classifier_test.csv" not in written:  # no held-out classifier run in this checkout
        return
    table = pd.read_csv(tmp_path / "classifier_test.csv")
    roles = dict(zip(table["model"], table["role"], strict=True))
    assert any(role.startswith("plain-prompt") for role in roles.values())
    assert any(role.startswith("fine-tuned SetFit") for role in roles.values())
    assert "classifier_test.md" in (tmp_path / "met_missed.md").read_text(encoding="utf-8")


def test_p_values_never_print_as_zero():
    builder = _builder()
    assert builder._p_value(2e-21) == "<0.001"
    assert builder._p_value(0.1438) == "0.144"
    assert builder._p_value(None) == ""
