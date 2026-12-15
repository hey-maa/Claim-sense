"""Claim operations shared by the CLI and the API.

Every claim is one LangGraph thread (thread_id = claim_id). The checkpointer
stores its state after each step, so each call below can run in a fresh
process, days apart, and pick up exactly where the last one stopped.
"""

from __future__ import annotations

import io
import logging
import os
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command
from pypdf import PdfReader

from claimsense.extractors import Extractor, ScansNotSupported, clean
from claimsense.policy_extractor import ConfirmedPolicy
from claimsense.state import PAGE_BREAK, Upload

load_dotenv()
log = logging.getLogger(__name__)

MIN_PAGE_CHARS = 40  # a page with less text than this is an image (perhaps with a scanner-app footer)
MAX_SCAN_PAGES = 15


class ClaimError(Exception):
    pass


class UnsupportedFile(Exception):
    """Not a PDF, JPG or PNG."""


class UnreadableDocument(Exception):
    """The file itself is the problem: damaged, password-protected, too long or blank."""


class ReaderUnavailable(Exception):
    """The file may be fine, but Gemini could not be reached. Worth retrying."""


@contextmanager
def postgres_checkpointer() -> Iterator[Any]:
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(os.environ["DATABASE_URL"]) as saver:
        saver.setup()  # creates checkpoint tables on first run; no-op afterwards
        yield saver


@contextmanager
def postgres_pool_checkpointer(max_size: int = 5) -> Iterator[Any]:
    """For the API: a pool, because concurrent requests must not share one connection."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    # Same settings PostgresSaver.from_conn_string uses; prepare_threshold=0 is
    # required behind Neon's PgBouncer (pooled) endpoint.
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    with ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=max_size, kwargs=kwargs,
                        check=ConnectionPool.check_connection) as pool:
        saver = PostgresSaver(pool)
        saver.setup()
        yield saver


def pdf_text(data: bytes | Path) -> str:
    raw = data.read_bytes() if isinstance(data, Path) else data
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)


def file_type(data: bytes) -> str | None:
    """Judge by content, not by the file name."""
    if data.startswith(b"%PDF"):
        return "application/pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def read_upload(filename: str, data: bytes, extractor: Extractor | None = None) -> Upload:
    """File -> text. Text PDFs are read directly (free); scans and photos are transcribed by the LLM.

    This happens before the graph runs so that only text, never image bytes, is
    checkpointed to Postgres after every step.
    """
    mime = file_type(data)
    if mime is None:
        raise UnsupportedFile(f"{filename} is not a PDF, JPG or PNG")
    if mime == "application/pdf":
        try:
            pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
        except Exception as e:  # noqa: BLE001 - pypdf raises many types on damaged files
            raise UnreadableDocument(f"{filename} is damaged or password-protected") from e
        if pages and all(len(re.sub(r"\W", "", clean(p))) >= MIN_PAGE_CHARS for p in pages):
            return Upload(filename=filename, text=PAGE_BREAK.join(pages))
        if len(pages) > MAX_SCAN_PAGES:
            raise UnreadableDocument(f"{filename} has {len(pages)} pages; scans are limited to {MAX_SCAN_PAGES}")
    if extractor is None:
        raise UnreadableDocument(f"{filename} is a scan or photo and no reader is configured")
    try:
        text = extractor.transcribe(data, mime)
    except ScansNotSupported as e:
        raise UnreadableDocument(f"{filename} is a scan or photo: {e}") from e
    except Exception as e:  # noqa: BLE001 - quota, timeout, outage
        log.warning("transcription failed: %s", type(e).__name__)
        raise ReaderUnavailable(f"could not read the scan {filename} right now; please try again in a minute") from e
    if not text.strip():
        raise UnreadableDocument(f"no text could be read from {filename}")
    return Upload(filename=filename, text=text, scanned=True)


def read_uploads(files: list[tuple[str, bytes]], extractor: Extractor | None = None) -> list[Upload]:
    """Several files at once, in order. The shared rate limiter still paces the LLM calls."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda f: read_upload(*f, extractor), files))


def upload_from_path(path: Path, extractor: Extractor | None = None) -> Upload:
    return read_upload(path.name, path.read_bytes(), extractor)


def _config(claim_id: str) -> dict:
    return {"configurable": {"thread_id": claim_id}}


def status(graph, claim_id: str) -> dict[str, Any]:
    snap = graph.get_state(_config(claim_id))
    if not snap.values:
        raise ClaimError(f"claim {claim_id!r} not found")
    v = snap.values
    return {
        "claim_id": claim_id,
        "status": v.get("status"),
        "documents": sorted(v.get("documents", {})),
        "missing_documents": v.get("missing_documents", []),
        "unrecognised": v.get("unrecognised", []),
        "scanned_documents": sorted(set(v.get("scanned_documents", []))),
        "claim": v.get("claim"),
        "findings": v.get("findings", []),
        "assessment": v.get("assessment"),
        "report": v.get("report"),
        "review": v.get("review"),
        "waiting_for": [i.value for i in snap.interrupts],
    }


def start(graph, claim_id: str, uploads: list[Upload]) -> dict[str, Any]:
    if graph.get_state(_config(claim_id)).values:
        raise ClaimError(f"claim {claim_id!r} already exists")
    graph.invoke({"claim_id": claim_id, "pending_uploads": uploads}, _config(claim_id))
    return status(graph, claim_id)


def require_awaiting_documents(graph, claim_id: str) -> None:
    current = status(graph, claim_id)
    if current["status"] != "awaiting_documents":
        raise ClaimError(f"claim {claim_id!r} is not waiting for documents (status: {current['status']})")


def add_documents(graph, claim_id: str, uploads: list[Upload]) -> dict[str, Any]:
    require_awaiting_documents(graph, claim_id)
    graph.invoke(Command(resume={"uploads": uploads}), _config(claim_id))
    return status(graph, claim_id)


def confirm_policy(graph, claim_id: str, policy: ConfirmedPolicy) -> dict[str, Any]:
    current = status(graph, claim_id)
    if current["status"] != "awaiting_policy_confirmation":
        raise ClaimError(f"claim {claim_id!r} has no policy to confirm (status: {current['status']})")
    graph.invoke(Command(resume=policy.model_dump(mode="json")), _config(claim_id))
    return status(graph, claim_id)


def review(graph, claim_id: str, decision: str, note: str = "") -> dict[str, Any]:
    if decision not in {"approve", "reject"}:
        raise ClaimError("decision must be 'approve' or 'reject'")
    current = status(graph, claim_id)
    if current["status"] != "awaiting_review":
        raise ClaimError(f"claim {claim_id!r} is not awaiting review (status: {current['status']})")
    graph.invoke(Command(resume={"decision": decision, "note": note}), _config(claim_id))
    return status(graph, claim_id)


def delete(checkpointer, claim_id: str) -> None:
    checkpointer.delete_thread(claim_id)
