"""Claim operations shared by the CLI and the API.

Every claim is one LangGraph thread (thread_id = claim_id). The checkpointer
stores its state after each step, so each call below can run in a fresh
process, days apart, and pick up exactly where the last one stopped.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command
from pypdf import PdfReader

from claimsense.state import Upload

load_dotenv()


class ClaimError(Exception):
    pass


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


def upload_from_path(path: Path) -> Upload:
    return Upload(filename=path.name, text=pdf_text(path))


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


def add_documents(graph, claim_id: str, uploads: list[Upload]) -> dict[str, Any]:
    current = status(graph, claim_id)
    if current["status"] != "awaiting_documents":
        raise ClaimError(f"claim {claim_id!r} is not waiting for documents (status: {current['status']})")
    graph.invoke(Command(resume={"uploads": uploads}), _config(claim_id))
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
