"""T3.5 / AC3.7 — the protected RAG test set: verbatim one-time copy, never edited, read only with FREEZE=1."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tradelens import guard, rag_eval
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_test_set_unchanged_since_copy():
    """Integrity check by hash only (no evaluation, no parsing of questions)."""
    expected = (REPO / CFG["eval"]["rag_test_sha256"]).read_text().split()[0]
    actual = hashlib.sha256((REPO / CFG["eval"]["rag_test"]).read_bytes()).hexdigest()
    assert actual == expected


def test_loader_refuses_without_freeze():
    with pytest.raises(guard.SealedSplitError):
        rag_eval.load_test_questions(CFG)


def test_loader_checks_hash_when_frozen(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEZE", "1")
    import copy

    cfg = copy.deepcopy(CFG)
    fake = tmp_path / "rag_test.yaml"
    fake.write_text("questions: []\n")
    cfg["eval"]["rag_test"] = str(fake)
    with pytest.raises(ValueError, match="sha256"):
        rag_eval.load_test_questions(cfg)


def test_no_source_file_reads_test_set_outside_guarded_loader():
    """Only rag_eval.load_test_questions may open the test set path."""
    offenders = []
    for p in (REPO / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "rag_test" in text and p.name != "rag_eval.py":
            offenders.append(p.name)
    for p in (REPO / "scripts").rglob("*.py"):
        if "rag_test" in p.read_text(encoding="utf-8"):
            offenders.append(p.name)
    assert offenders == []


# Freeze run 10 Dec 2026: the verbatim doc 04 rows use "ID / Question / Gold docs / Expected key points" and no
# "answerable" field, so the scorer crashed with KeyError: 'question' on the first row (no answer generated).
VERBATIM = [
    {"ID": "A01", "Question": "q1", "Gold docs": "QC01, QC11", "Expected key points": "k1"},
    {"ID": "A18", "Question": "q2", "Gold docs": "BN01", "Expected key points": "k2"},
    {"ID": "U04", "Question": "q3", "Gold docs": "— (AX01 is a distractor)", "Expected key points": "refuse"},
]


def test_verbatim_rows_are_mapped_to_the_scorer_fields():
    rows = [rag_eval.normalize_test_question(item) for item in VERBATIM]
    assert rows[0] == {
        "id": "A01",
        "question": "q1",
        "answerable": True,
        "gold_docs": ["QC01", "QC11"],
        "key_points": ["k1"],
    }
    assert rows[1]["gold_docs"] == ["BN01"] and rows[1]["answerable"] is True
    assert rows[2]["answerable"] is False and rows[2]["gold_docs"] == []


def test_normalised_rows_drive_the_scorer():
    from tradelens import ask, rag_scoring

    rows = [rag_eval.normalize_test_question(item) for item in VERBATIM]

    class _Pipeline:
        def answer(self, question, **kwargs):
            return ask.AskResult(
                mode="refused",
                intent="backtest_methodology",
                confidence=0.9,
                answer=ask.NOT_FOUND,
                sources=[],
                cards={},
                reason="x",
                best_score=0.1,
                tau=0.5,
            )

    def retrieve(question, k):
        return [{"doc_id": "QC01", "score": 0.9}]

    out = rag_scoring.score_questions(rows, _Pipeline(), retrieve, k=4)
    assert [row["id"] for row in out["rows"]] == ["A01", "A18", "U04"]
    s = out["summary"]
    assert (s["n_answerable"], s["n_unanswerable"], s["hits_at_4"], s["correct_refusals"]) == (2, 1, 1, 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"ID": "X01", "Question": "q", "Gold docs": "QC01", "Expected key points": "k"},
        {"ID": "A02", "Question": "q", "Gold docs": "—", "Expected key points": "k"},
        {"ID": "A03", "Question": "q", "Gold docs": "QC01; QC02", "Expected key points": "k"},
    ],
)
def test_unexpected_verbatim_rows_are_refused(bad):
    with pytest.raises(ValueError):
        rag_eval.normalize_test_question(bad)
