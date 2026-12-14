"""API tests: in-memory checkpointer + rule-based extractor (no network, no LLM quota)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from claimsense.api import create_app
from claimsense.extractors import RuleBasedExtractor

CLAIMS = Path(__file__).resolve().parents[1] / "data" / "claims"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("CLAIMSENSE_API_KEY", raising=False)
    with TestClient(create_app(InMemorySaver(), RuleBasedExtractor())) as c:
        yield c


def pdfs(folder: Path):
    return [("files", (f.name, f.read_bytes(), "application/pdf")) for f in sorted(folder.glob("*.pdf"))]


def test_full_flow_with_missing_document(client):
    r = client.post("/claims", files=pdfs(CLAIMS / "C20"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "awaiting_documents"
    assert body["missing_documents"] == ["id_proof"]
    cid = body["claim_id"]

    assert client.get(f"/claims/{cid}").json()["status"] == "awaiting_documents"

    r = client.post(f"/claims/{cid}/documents", files=pdfs(CLAIMS / "C20" / "late"))
    assert r.json()["status"] == "awaiting_review"
    assert r.json()["assessment"]["payable_amount"] == 75769

    r = client.post(f"/claims/{cid}/review", json={"decision": "approve"})
    assert r.json()["status"] == "approved"


def test_sample_endpoints(client):
    assert len(client.get("/samples").json()) == 20
    body = client.post("/samples/C06/start").json()
    assert body["missing_documents"] == ["hospital_bill", "id_proof"]
    body = client.post(f"/samples/C06/upload-late/{body['claim_id']}").json()
    assert body["assessment"]["payable_amount"] == 29250


def test_errors(client):
    assert client.get("/claims/nope").status_code == 404
    r = client.post("/claims", files=[("files", ("x.pdf", b"not a pdf", "application/pdf"))])
    assert r.status_code == 415
    cid = client.post("/samples/C01/start").json()["claim_id"]
    assert client.post(f"/claims/{cid}/documents", files=pdfs(CLAIMS / "C01")).status_code == 409
    assert client.post("/samples/..%2F/start").status_code == 404


def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("CLAIMSENSE_API_KEY", "s3cret")
    with TestClient(create_app(InMemorySaver(), RuleBasedExtractor())) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/samples/C01/start").status_code == 401
        assert c.post("/samples/C01/start", headers={"X-API-Key": "s3cret"}).status_code == 200
