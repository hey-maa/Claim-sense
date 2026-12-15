"""Graph state: everything LangGraph checkpoints to Postgres after every step.

Reducers (the Annotated[..., fn] parts) decide how a node's return value is
merged into state. They matter when several nodes run in parallel in the same
step (the Send fan-outs): without a reducer, two branches writing the same key
would conflict; with `merge_dicts` / `operator.add` their outputs are combined.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


PAGE_BREAK = "\f"  # separates pages inside a document's text, so policy rules can cite a page


class Upload(TypedDict):
    filename: str
    text: str
    scanned: NotRequired[bool]  # text was transcribed from an image, so it may contain misreadings


class Finding(TypedDict):
    check: str  # e.g. "initial_waiting_period"
    status: Literal["pass", "reject", "deduction"]
    reason: str
    clause: str  # policy section the finding rests on


Status = Literal["processing", "awaiting_documents", "awaiting_policy_confirmation", "awaiting_review",
                 "approved", "rejected"]


class ClaimState(TypedDict, total=False):
    claim_id: str
    # new files since the last classify step (input on start, resume value on upload)
    pending_uploads: list[Upload]
    # doc_type -> raw text; merged so later uploads add to earlier ones
    documents: Annotated[dict[str, str], merge_dicts]
    # doc types classified in the latest classify step (to extract only what is new)
    new_documents: list[str]
    # doc_type -> extracted fields; written by parallel extract branches
    extracted: Annotated[dict[str, dict[str, Any]], merge_dicts]
    unrecognised: Annotated[list[str], operator.add]
    # doc types whose text came from a scan or photo
    scanned_documents: Annotated[list[str], operator.add]
    # consolidated facts about the claim (plan, dates, diagnosis, bill)
    claim: dict[str, Any]
    missing_documents: list[str]
    # appended by parallel policy-check branches
    findings: Annotated[list[Finding], operator.add]
    assessment: dict[str, Any]
    report: str
    review: dict[str, Any]
    status: Status
