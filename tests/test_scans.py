"""Scans and photos: routing, warnings and errors. The LLM is faked, so no network or quota."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image

from claimsense import service
from claimsense.api import create_app
from claimsense.extractors import RuleBasedExtractor
from claimsense.graph import build_graph
from claimsense.llm_extractor import dates_in, ungrounded_fields

CLAIMS = Path(__file__).resolve().parents[1] / "data" / "claims"


class FakeReader(RuleBasedExtractor):
    """Returns canned transcripts in place of Gemini."""

    def __init__(self, text: str = "", error: Exception | None = None):
        self.text, self.error, self.calls = text, error, []

    def transcribe(self, data: bytes, mime_type: str) -> str:
        self.calls.append(mime_type)
        if self.error:
            raise self.error
        return self.text


def image(fmt: str) -> bytes:
    out = io.BytesIO()
    Image.new("L", (60, 80), 255).save(out, fmt)
    return out.getvalue()


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.delenv("CLAIMSENSE_API_KEY", raising=False)
    return lambda reader: TestClient(create_app(InMemorySaver(), reader))


def test_text_pdfs_never_use_the_llm():
    reader = FakeReader()
    for f in CLAIMS.rglob("*.pdf"):
        assert "scanned" not in service.upload_from_path(f, reader)
    assert reader.calls == []


@pytest.mark.parametrize("fmt, mime", [("PDF", "application/pdf"), ("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_image_files_are_transcribed(fmt, mime):
    reader = FakeReader("CLAIM FORM")
    up = service.read_upload("x.bin", image(fmt), reader)  # judged by content, not by name
    assert up == {"filename": "x.bin", "text": "CLAIM FORM", "scanned": True}
    assert reader.calls == [mime]


def test_scanned_claim_is_flagged_for_the_reviewer():
    ups = [service.upload_from_path(f) for f in sorted((CLAIMS / "C01").glob("*.pdf"))]
    for u in ups:
        if u["filename"] == "hospital_bill.pdf":
            u["scanned"], u["text"] = True, u["text"] + "\n[illegible]"
    s = service.start(build_graph(InMemorySaver(), RuleBasedExtractor()), "scan", ups)
    assert s["scanned_documents"] == ["hospital_bill"]
    assert any("scan or photo: hospital bill" in w for w in s["claim"]["warnings"])
    assert any("could not be read: hospital bill" in w for w in s["claim"]["warnings"])


def test_two_photos_of_one_document_are_joined():
    graph = build_graph(InMemorySaver(), RuleBasedExtractor())
    pages = [{"filename": f"{i}.jpg", "text": f"ITEMISED BILL page {i}", "scanned": True} for i in (1, 2)]
    service.start(graph, "two", pages)
    text = graph.get_state({"configurable": {"thread_id": "two"}}).values["documents"]["hospital_bill"]
    assert "page 1" in text and "page 2" in text


def test_api_errors(make_client):
    def post(reader, name, data):
        with make_client(reader) as c:
            return c.post("/claims", files=[("files", (name, data, "application/octet-stream"))])

    assert post(RuleBasedExtractor(), "a.jpg", image("JPEG")).status_code == 422  # no Gemini
    assert post(FakeReader("  "), "a.jpg", image("JPEG")).status_code == 422  # blank page
    assert post(FakeReader("x"), "a.pdf", b"%PDF-broken").status_code == 422
    r = post(FakeReader(error=TimeoutError("secret detail")), "a.jpg", image("JPEG"))
    assert r.status_code == 503 and "secret" not in r.text


def test_no_quota_spent_on_a_claim_that_is_not_waiting(make_client):
    reader = FakeReader("ID")
    with make_client(reader) as c:
        cid = c.post("/samples/C01/start").json()["claim_id"]
        r = c.post(f"/claims/{cid}/documents", files=[("files", ("a.jpg", image("JPEG"), "image/jpeg"))])
    assert r.status_code == 409 and reader.calls == []


@pytest.mark.parametrize("written", ["12-03-2025", "12/03/2025", "12.3.25", "2025-03-12", "12 Mar 2025",
                                     "12-MAR-25", "12th March, 2025", "March 12, 2025"])
def test_date_formats(written):
    assert dates_in(f"Admitted {written} at 10:30") == {"2025-03-12"}


def test_grounding_rejects_swapped_day_and_month_and_handles_paise():
    text = "Admitted 12/03/2025. Pharmacy Rs. 1,250.50 Nursing 4,000.00"
    assert ungrounded_fields({"admission_date": "2025-12-03"}, text) == ["admission_date"]
    assert ungrounded_fields({"pharmacy": 1251, "nursing": 4000}, text) == []
    assert ungrounded_fields({"pharmacy": 1260}, text) == ["pharmacy"]
