"""HTTP API for ClaimSense.

Run locally:  uv run uvicorn claimsense.api:app --reload
Docs:         http://127.0.0.1:8000/docs

Endpoints are plain `def` (not async): graph.invoke blocks, and FastAPI runs
sync endpoints in a thread pool so one slow LLM claim doesn't block the server.
"""

from __future__ import annotations

import os
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from claimsense import service
from claimsense.extractors import Extractor, get_extractor
from claimsense.graph import build_graph
from claimsense.policy_extractor import ConfirmedPolicy

CLAIMS_DIR = Path(__file__).resolve().parents[2] / "data" / "claims"
MAX_FILES = 10
MAX_FILE_BYTES = 5 * 1024 * 1024

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    """If CLAIMSENSE_API_KEY is set, every call must send it (protects the LLM quota)."""
    expected = os.getenv("CLAIMSENSE_API_KEY")
    if expected and not (key and secrets.compare_digest(key, expected)):
        raise HTTPException(401, "missing or invalid X-API-Key")


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = ""


def create_app(checkpointer=None, extractor: Extractor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.extractor = ex = extractor or get_extractor()
        if checkpointer is not None:  # tests inject an in-memory saver
            app.state.graph = build_graph(checkpointer, ex)
            yield
            return
        with service.postgres_pool_checkpointer() as saver:
            app.state.graph = build_graph(saver, ex)
            yield

    app = FastAPI(
        title="ClaimSense API",
        description="LangGraph agent that pre-checks Indian health-insurance claims before filing. "
                    "All sample data is synthetic.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def graph(request: Request):
        return request.app.state.graph

    def call(fn, *args):
        try:
            return fn(*args)
        except service.ClaimError as e:
            raise HTTPException(404 if "not found" in str(e) else 409, str(e)) from None

    async def read_uploads(request: Request, files: list[UploadFile]) -> list[service.Upload]:
        if not files:
            raise HTTPException(400, "upload at least one file")
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"at most {MAX_FILES} files per request")
        contents = []
        for f in files:
            data = await f.read()
            if len(data) > MAX_FILE_BYTES:
                raise HTTPException(413, f"{f.filename} is larger than 5 MB")
            contents.append((f.filename or "upload", data))
        try:  # in a thread: transcribing scans takes seconds and must not block the server
            return await run_in_threadpool(service.read_uploads, contents, request.app.state.extractor)
        except service.UnsupportedFile as e:
            raise HTTPException(415, str(e)) from None
        except service.UnreadableDocument as e:
            raise HTTPException(422, str(e)) from None
        except service.ReaderUnavailable as e:
            raise HTTPException(503, str(e)) from None

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health():
        return {"ok": True}

    protected = [Depends(require_api_key)]

    @app.post("/claims", dependencies=protected)
    async def create_claim(request: Request, files: list[UploadFile] = File(...)):
        uploads = await read_uploads(request, files)
        claim_id = uuid.uuid4().hex[:10]
        return await run_in_threadpool(call, service.start, graph(request), claim_id, uploads)

    @app.get("/claims/{claim_id}", dependencies=protected)
    def get_claim(request: Request, claim_id: str):
        return call(service.status, graph(request), claim_id)

    @app.post("/claims/{claim_id}/documents", dependencies=protected)
    async def add_documents(request: Request, claim_id: str, files: list[UploadFile] = File(...)):
        # Check first, so scans for a claim that can't accept them don't use up LLM quota.
        await run_in_threadpool(call, service.require_awaiting_documents, graph(request), claim_id)
        uploads = await read_uploads(request, files)
        return await run_in_threadpool(call, service.add_documents, graph(request), claim_id, uploads)

    @app.post("/claims/{claim_id}/policy", dependencies=protected)
    def confirm_policy(request: Request, claim_id: str, body: ConfirmedPolicy):
        """Confirm (or correct) the rules read from an uploaded policy, then continue the claim."""
        return call(service.confirm_policy, graph(request), claim_id, body)

    @app.post("/claims/{claim_id}/review", dependencies=protected)
    def review_claim(request: Request, claim_id: str, body: ReviewIn):
        return call(service.review, graph(request), claim_id, body.decision, body.note)

    # --- demo helpers: run the bundled synthetic cases ------------------------

    def sample_folder(case_id: str) -> Path:
        folder = CLAIMS_DIR / case_id
        if not case_id.isalnum() or not folder.is_dir():
            raise HTTPException(404, f"no sample case {case_id!r}")
        return folder

    @app.get("/samples")
    def list_samples():
        import json

        out = []
        for folder in sorted(p for p in CLAIMS_DIR.iterdir() if p.is_dir()):
            meta = json.loads((folder / "case.json").read_text())
            out.append({"case_id": meta["case_id"], "scenario": meta["scenario"], "plan": meta["plan"],
                        "initial_documents": meta["initial_documents"], "late_documents": meta["late_documents"]})
        return out

    @app.post("/samples/{case_id}/start", dependencies=protected)
    def start_sample(request: Request, case_id: str):
        folder = sample_folder(case_id)
        uploads = [service.upload_from_path(f) for f in sorted(folder.glob("*.pdf"))]
        claim_id = f"{case_id.lower()}-{uuid.uuid4().hex[:6]}"
        return call(service.start, graph(request), claim_id, uploads)

    @app.post("/samples/{case_id}/upload-late/{claim_id}", dependencies=protected)
    def upload_sample_late(request: Request, case_id: str, claim_id: str):
        """Simulate the user coming back later with the missing documents of a sample case."""
        folder = sample_folder(case_id)
        uploads = [service.upload_from_path(f) for f in sorted((folder / "late").glob("*.pdf"))]
        if not uploads:
            raise HTTPException(400, f"sample {case_id} has no late documents")
        return call(service.add_documents, graph(request), claim_id, uploads)

    return app


app = create_app()
