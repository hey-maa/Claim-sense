"""The ClaimSense LangGraph.

    START -> classify -> extract (xN, parallel via Send) -> assemble
    assemble --docs missing--> wait_for_documents (interrupt) --> classify   [loop]
    assemble --complete-----> interpret -> run_check (x5, parallel via Send) -> calculate
    calculate -> draft_report -> human_review (interrupt) -> finalize -> END

Why LangGraph rather than a LangChain chain:
  * interrupt() + a Postgres checkpointer let a claim wait days for a missing
    document and continue exactly where it stopped, even after a restart.
  * The wait -> classify edge is a cycle; chains are acyclic.
  * Send fans out per-document extraction and per-rule policy checks in parallel,
    and reducers in ClaimState merge their results.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from claimsense.extractors import ILLEGIBLE, Extractor, get_extractor
from claimsense.report import render_report
from claimsense.policy_extractor import (
    ConfirmedPolicy,
    PolicyRules,
    check_rules,
    clause_for,
    draft_policy,
    to_policy,
)
from claimsense.rules import (
    CHECK_FUNCS,
    CHECKS,
    compute_assessment,
    missing_documents,
    plan_from_code,
    policy_for,
)
from claimsense.state import PAGE_BREAK, ClaimState


def build_graph(checkpointer=None, extractor: Extractor | None = None):
    ex = extractor or get_extractor()

    # -- 1. classify the new uploads ------------------------------------------
    def classify(state: ClaimState) -> dict:
        documents, unrecognised, scanned = {}, [], []
        for up in state.get("pending_uploads") or []:
            doc_type = ex.classify(up["filename"], up["text"])
            if doc_type:
                # Two photos of one bill arrive as two files: join them, don't overwrite page 1.
                documents[doc_type] = PAGE_BREAK.join(filter(None, [documents.get(doc_type), up["text"]]))
                if up.get("scanned") and doc_type not in scanned:
                    scanned.append(doc_type)
            else:
                unrecognised.append(up["filename"])
        return {
            "documents": documents,
            "new_documents": sorted(documents),
            "unrecognised": unrecognised,
            "scanned_documents": scanned,
            "pending_uploads": [],
            "status": "processing",
        }

    def fan_out_extraction(state: ClaimState):
        new = state.get("new_documents") or []
        if not new:
            return "assemble"
        # One parallel branch per new document. Each branch gets only its payload.
        return [Send("extract", {"doc_type": d, "text": state["documents"][d]}) for d in new]

    # -- 2. extract fields (runs once per document, in parallel) ---------------
    def extract(payload: dict) -> dict:
        if payload["doc_type"] == "policy_document":
            pages = payload["text"].split(PAGE_BREAK)
            rules = ex.extract_policy(pages)
            fields = {"rules": rules.model_dump(mode="json"), "evidence": check_rules(rules, pages)}
        else:
            fields = ex.extract(payload["doc_type"], payload["text"])
        return {"extracted": {payload["doc_type"]: fields}}  # merged by the merge_dicts reducer

    # -- 3. merge into one claim and check completeness ------------------------
    def assemble(state: ClaimState) -> dict:
        ext = state.get("extracted") or {}
        cf = ext.get("claim_form") or {}
        ds = ext.get("discharge_summary") or {}
        bill = ext.get("hospital_bill")
        claim: dict[str, Any] = {
            "policy_number": cf.get("policy_number"),
            "plan": plan_from_code(cf.get("plan_code")),
            "policy_start_date": cf.get("policy_start_date"),
            "admission_date": ds.get("admission_date") or cf.get("admission_date"),
            "discharge_date": ds.get("discharge_date") or cf.get("discharge_date"),
            "is_accident": bool(cf.get("is_accident")),
            "insured_name": cf.get("insured_name"),
            "diagnosis": ds.get("diagnosis") or cf.get("diagnosis"),
            "procedure": ds.get("procedure"),
            "bill": bill,
            "warnings": consistency_warnings(ext) + scan_warnings(state),
        }
        missing = missing_documents(set(state.get("documents") or {}), bill)
        has_policy = "policy_document" in ext
        if cf and not claim["plan"] and not has_policy:
            missing.append("policy_document")  # unknown plan: we need its rules
        return {
            "claim": claim,
            "missing_documents": missing,
            # Status is written here, not in wait_for_documents: a node that
            # interrupts does not get to return a state update.
            "status": ("awaiting_documents" if missing
                       else "awaiting_policy_confirmation" if has_policy else "processing"),
        }

    def route_after_assemble(state: ClaimState) -> str:
        if state["missing_documents"]:
            return "wait_for_documents"
        return "confirm_policy" if "policy_document" in state["extracted"] else "interpret"

    # -- 4a. pause until the user uploads the missing documents ----------------
    def wait_for_documents(state: ClaimState) -> dict:
        # Execution stops here; the checkpointer has already saved the state.
        # Days later, graph.invoke(Command(resume={"uploads": [...]})) returns
        # that dict from interrupt() and the node continues from this line.
        resume = interrupt({
            "type": "missing_documents",
            "missing": state["missing_documents"],
            "message": "Please upload: " + ", ".join(state["missing_documents"]),
        })
        return {"pending_uploads": resume.get("uploads", [])}

    # -- 4b. a person confirms the rules read from an uploaded policy -----------
    def confirm_policy(state: ClaimState) -> dict:
        doc, claim = state["extracted"]["policy_document"], state["claim"]
        rules = PolicyRules.model_validate(doc["rules"])
        draft = draft_policy(rules, doc["evidence"], claim.get("policy_start_date"))
        answer = interrupt({
            "type": "confirm_policy",
            "draft": draft,
            "evidence": doc["evidence"],
            "message": "Check each rule against its quote, correct it if needed, then confirm.",
        })
        policy = to_policy(ConfirmedPolicy.model_validate(answer), draft, doc["evidence"])
        return {
            "claim": {**claim, "policy": policy, "plan": policy["plan_name"],
                      "policy_start_date": policy["policy_start_date"]},
            "status": "processing",
        }

    # -- 4c. medical interpretation (which condition / exclusion is this?) ----
    def interpret(state: ClaimState) -> dict:
        claim = state["claim"]
        medical = ex.interpret_medical(claim, policy_for(claim))
        return {"claim": {**claim, **medical}}

    def fan_out_checks(state: ClaimState):
        return [Send("run_check", {"check": c, "claim": state["claim"]}) for c in CHECKS]

    # -- 5. one policy rule per branch, in parallel ----------------------------
    def run_check(payload: dict) -> dict:
        claim = payload["claim"]
        policy = policy_for(claim)
        finding = CHECK_FUNCS[payload["check"]](claim, policy)
        if "sources" in policy:  # cite the uploaded policy's own words, not our demo clause numbers
            finding["clause"] = clause_for(payload["check"], claim, policy)
        return {"findings": [finding]}  # appended by the operator.add reducer

    # -- 6. deterministic payout ------------------------------------------------
    def calculate(state: ClaimState) -> dict:
        claim = state["claim"]
        return {"assessment": compute_assessment(claim, policy_for(claim), state["findings"])}

    def draft_report(state: ClaimState) -> dict:
        return {
            "report": render_report(state["claim"], state["findings"], state["assessment"]),
            "status": "awaiting_review",
        }

    # -- 7. human in the loop ---------------------------------------------------
    def human_review(state: ClaimState) -> dict:
        decision = interrupt({
            "type": "review",
            "payable_amount": state["assessment"]["payable_amount"],
            "decision": state["assessment"]["decision"],
            "message": "Approve, or reject with a note.",
        })
        return {"review": decision}

    def finalize(state: ClaimState) -> dict:
        approved = (state.get("review") or {}).get("decision") == "approve"
        return {"status": "approved" if approved else "rejected"}

    g = StateGraph(ClaimState)
    g.add_node("classify", classify)
    g.add_node("extract", extract)
    g.add_node("assemble", assemble)
    g.add_node("wait_for_documents", wait_for_documents)
    g.add_node("confirm_policy", confirm_policy)
    g.add_node("interpret", interpret)
    g.add_node("run_check", run_check)
    g.add_node("calculate", calculate)
    g.add_node("draft_report", draft_report)
    g.add_node("human_review", human_review)
    g.add_node("finalize", finalize)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", fan_out_extraction, ["extract", "assemble"])
    g.add_edge("extract", "assemble")
    g.add_conditional_edges("assemble", route_after_assemble, ["wait_for_documents", "confirm_policy", "interpret"])
    g.add_edge("wait_for_documents", "classify")  # the loop
    g.add_edge("confirm_policy", "interpret")
    g.add_conditional_edges("interpret", fan_out_checks, ["run_check"])
    g.add_edge("run_check", "calculate")
    g.add_edge("calculate", "draft_report")
    g.add_edge("draft_report", "human_review")
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def scan_warnings(state: ClaimState) -> list[str]:
    """Scanned text was written by the LLM too, so the grounding check alone can't vouch for it."""
    scanned = sorted(set(state.get("scanned_documents") or []))
    if not scanned:
        return []
    names = ", ".join(d.replace("_", " ") for d in scanned)
    out = [f"Read from a scan or photo: {names}. Please check dates and amounts against the originals."]
    unclear = [d.replace("_", " ") for d in scanned if ILLEGIBLE in state["documents"].get(d, "")]
    if unclear:
        out.append(f"Parts of these documents could not be read: {', '.join(unclear)}.")
    return out


def consistency_warnings(ext: dict[str, dict]) -> list[str]:
    """Cheap cross-document checks that catch real-world claim problems."""
    warnings = []
    for doc, fields in ext.items():
        if fields.get("_ungrounded"):
            warnings.append(f"Please verify {doc.replace('_', ' ')}: could not confirm "
                            f"{', '.join(fields['_ungrounded'])} against the document text.")
    names = {
        doc: (fields.get("patient_name") or fields.get("insured_name") or fields.get("name") or "").strip().lower()
        for doc, fields in ext.items()
    }
    distinct = {n for n in names.values() if n}
    if len(distinct) > 1:
        warnings.append("Patient name differs across documents: " +
                        ", ".join(f"{d}={n!r}" for d, n in names.items() if n))
    bill = ext.get("hospital_bill")
    if bill:
        computed = bill.get("room_rent_per_day", 0) * bill.get("days", 0) + sum(bill.get("charges", {}).values())
        if bill.get("total") and computed != bill["total"]:
            warnings.append(f"Hospital bill lines add up to Rs.{computed} but the total says Rs.{bill['total']}.")
        pharmacy = ext.get("pharmacy_bill")
        if pharmacy and pharmacy.get("total") and pharmacy["total"] != bill.get("charges", {}).get("pharmacy"):
            warnings.append("Pharmacy bill total does not match the pharmacy line on the hospital bill.")
    return warnings
