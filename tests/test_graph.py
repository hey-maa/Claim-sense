"""End-to-end graph tests on all 20 synthetic cases (rule-based extractor, in-memory checkpointer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from claimsense import service
from claimsense.extractors import RuleBasedExtractor
from claimsense.graph import build_graph

CLAIMS = Path(__file__).resolve().parents[1] / "data" / "claims"
CASES = sorted(p.name for p in CLAIMS.iterdir() if p.is_dir())


@pytest.fixture(scope="module")
def graph():
    return build_graph(InMemorySaver(), RuleBasedExtractor())


@pytest.mark.parametrize("case_id", CASES)
def test_case_matches_answer_key(graph, case_id):
    folder = CLAIMS / case_id
    meta = json.loads((folder / "case.json").read_text())
    exp = meta["expected"]

    s = service.start(graph, case_id, [service.upload_from_path(f) for f in sorted(folder.glob("*.pdf"))])

    if exp["missing_documents"]:
        assert s["status"] == "awaiting_documents"
        assert s["missing_documents"] == exp["missing_documents"]
        assert s["waiting_for"][0]["type"] == "missing_documents"
        late = [service.upload_from_path(f) for f in sorted((folder / "late").glob("*.pdf"))]
        s = service.add_documents(graph, case_id, late)

    assert s["status"] == "awaiting_review", s
    a = s["assessment"]
    assert a["decision"] == exp["decision"]
    assert a["flags"] == exp["flags"]
    assert a["total_claimed"] == exp["total_claimed"]
    assert a["payable_amount"] == exp["payable_amount"]
    assert s["claim"]["warnings"] == []

    s = service.review(graph, case_id, "approve")
    assert s["status"] == "approved"


def test_upload_rejected_when_not_waiting(graph):
    folder = CLAIMS / "C01"
    service.start(graph, "guard", [service.upload_from_path(f) for f in sorted(folder.glob("*.pdf"))])
    with pytest.raises(service.ClaimError):
        service.add_documents(graph, "guard", [])


def test_inconsistent_patient_name_is_flagged(graph):
    folder = CLAIMS / "C02"
    uploads = [service.upload_from_path(f) for f in sorted(folder.glob("*.pdf"))]
    for u in uploads:
        if u["filename"] == "id_proof.pdf":
            u["text"] = u["text"].replace("Priya Sharma", "Priya Verma")
    s = service.start(graph, "name-mismatch", uploads)
    assert any("name differs" in w for w in s["claim"]["warnings"])
