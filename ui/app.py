"""ClaimSense UI (Streamlit). Talks to the FastAPI backend over HTTP.

Local:  uv run streamlit run ui/app.py      (with the API on http://127.0.0.1:8000)
Config: CLAIMSENSE_API_URL / CLAIMSENSE_API_KEY from st.secrets or environment.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

st.set_page_config(page_title="ClaimSense - health claim pre-check", page_icon="🩺", layout="wide")


def setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - no secrets file locally
        pass
    return os.getenv(name, default)


API_URL = setting("CLAIMSENSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
HEADERS = {"X-API-Key": k} if (k := setting("CLAIMSENSE_API_KEY")) else {}
TIMEOUT = httpx.Timeout(240.0)  # LLM steps + Render free-tier cold start (~1 min)

SCENARIOS = {
    "clean": "Clean claim",
    "clean_copay": "Clean claim with co-pay",
    "missing_docs": "Missing documents (pauses, resume later)",
    "room_rent": "Room above the rent cap (proportional deduction)",
    "waiting_period": "Waiting period not over",
    "accident_in_waiting": "Accident inside the 30-day window (still covered)",
    "exclusion": "Excluded treatment",
    "copay_consumables": "Co-pay and consumables",
    "mixed": "Several issues at once",
}
STATUS_BADGE = {
    "awaiting_documents": ("⏸️ Waiting for documents", "orange"),
    "awaiting_policy_confirmation": ("📋 Confirm the policy rules", "violet"),
    "awaiting_review": ("👀 Ready for review", "blue"),
    "approved": ("✅ Approved", "green"),
    "rejected": ("❌ Rejected", "red"),
    "processing": ("⚙️ Processing", "gray"),
}


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=TIMEOUT, **kw)
    except httpx.HTTPError as e:
        st.error(f"Could not reach the API at {API_URL} ({type(e).__name__}). If it is hosted on a free "
                 f"tier it may be waking up: try again in a minute.")
        st.stop()
    if r.status_code >= 400:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"API error {r.status_code}: {detail}")
        st.stop()
    return r.json()


def inr(n: int | float) -> str:
    s = str(int(round(n)))
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return f"₹{s}"


def open_claim(claim: dict, sample: str | None = None) -> None:
    st.session_state.claim = claim
    st.session_state.sample = sample
    st.query_params["claim"] = claim["claim_id"]
    if sample:
        st.query_params["sample"] = sample


def as_files(uploaded) -> list:
    return [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploaded]


FILE_TYPES = ["pdf", "jpg", "jpeg", "png"]


# ---------------------------------------------------------------------------
# Sidebar: start or resume
# ---------------------------------------------------------------------------

st.sidebar.title("🩺 ClaimSense")
st.sidebar.caption("Pre-check an Indian health-insurance claim before you file it. "
                   "Demo data is synthetic.")

# Resume from the URL: this is how a user comes back days later.
if "claim" not in st.session_state and (cid := st.query_params.get("claim")):
    with st.spinner("Loading your saved claim..."):
        open_claim(api("GET", f"/claims/{cid}"), st.query_params.get("sample"))

with st.sidebar:
    if st.session_state.get("claim") and st.button("← New claim", use_container_width=True):
        for k in ("claim", "sample"):
            st.session_state.pop(k, None)
        st.query_params.clear()
        st.rerun()

    st.subheader("Try a sample case")
    samples = st.session_state.get("samples_cache") or api("GET", "/samples")
    st.session_state.samples_cache = samples
    labels = {s["case_id"]: f"{s['case_id']} · {SCENARIOS.get(s['scenario'], s['scenario'])} · {s['plan']}"
              for s in samples}
    pick = st.selectbox("Sample", list(labels), format_func=labels.get, label_visibility="collapsed")
    if st.button("Run sample", type="primary", use_container_width=True):
        with st.spinner("Reading documents and checking the policy (about 30 s)..."):
            open_claim(api("POST", f"/samples/{pick}/start"), sample=pick)
        st.rerun()

    st.subheader("Or upload your documents")
    st.caption("PDFs, scans or photos (JPG, PNG), up to 5 MB each. "
               "Include the policy document to check against its own rules.")
    files = st.file_uploader("Claim documents", type=FILE_TYPES, accept_multiple_files=True,
                             label_visibility="collapsed")
    if st.button("Start claim", disabled=not files, use_container_width=True):
        with st.spinner("Reading documents and checking the policy..."):
            open_claim(api("POST", "/claims", files=as_files(files)))
        st.rerun()

    st.subheader("Resume a claim")
    resume_id = st.text_input("Claim ID", placeholder="e.g. c20-9808d7", label_visibility="collapsed")
    if st.button("Open", disabled=not resume_id, use_container_width=True):
        open_claim(api("GET", f"/claims/{resume_id.strip()}"))
        st.rerun()

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

claim = st.session_state.get("claim")

if not claim:
    st.title("Will your health claim be paid?")
    st.markdown(
        "Many Indian health-insurance claims are cut or rejected for reasons the patient could have seen "
        "coming: a **missing document**, a room **above the rent cap** (which shrinks *every* related "
        "charge), a **waiting period** that hasn't ended, or an **excluded** treatment.\n\n"
        "ClaimSense reads the claim documents, checks them against your uploaded policy or a built-in demo plan, "
        "and tells you what's missing, which clauses apply, "
        "and roughly what the insurer will pay **before** you file.\n\n"
        "👈 Pick a sample case to see it work."
    )
    st.caption(
        "Demo only: an estimate, not insurance advice. "
        "Please don't upload real medical documents."
    )
    with st.expander("How it works (LangGraph)", expanded=True):
        st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=11];
  classify -> extract [label="parallel x N (Send)"]; extract -> assemble;
  assemble -> wait [label="docs missing"]; wait -> classify [label="resume days later"];
  assemble -> interpret [label="complete"]; assemble -> confirm [label="policy uploaded"]; confirm -> interpret; interpret -> checks [label="parallel x 5 (Send)"];
  checks -> calculate -> report -> review -> done;
  wait [label="⏸ wait for documents\\n(interrupt + Postgres)", fillcolor="#fff1d6"];
  confirm [label="⏸ confirm policy rules\\n(interrupt)", fillcolor="#fff1d6"];
  review [label="⏸ human review\\n(interrupt)", fillcolor="#fff1d6"];
  checks [label="policy checks"]; calculate [label="calculate payout\\n(plain Python, no LLM)"];
}""")
        st.caption("Each claim is a LangGraph thread checkpointed to Postgres. When a document is missing the "
                   "graph pauses; the claim ID in the URL lets you return days later and continue. Gemini "
                   "reads documents into typed fields; money is computed by deterministic rules.")
    st.stop()

label, color = STATUS_BADGE.get(claim["status"], (claim["status"], "gray"))
st.title(f"Claim {claim['claim_id']}")
st.markdown(f":{color}-background[{label}]  ·  documents on file: {', '.join(claim['documents']) or '-'}")
st.caption("🔖 Bookmark this page: the claim ID is in the URL, so you can come back any time and continue.")
if claim.get("unrecognised"):
    st.warning("Could not recognise: " + ", ".join(claim["unrecognised"]))

c = claim.get("claim") or {}
if c.get("warnings"):
    for w in c["warnings"]:
        st.warning(w)

# --- waiting for documents -------------------------------------------------
if claim["status"] == "awaiting_documents":
    st.subheader("Documents still needed")
    for d in claim["missing_documents"]:
        st.markdown(f"- **{d.replace('_', ' ')}**")
    st.info("The agent is paused and its state is saved. Upload the missing documents now, "
            "or come back later with this page's link.")
    more = st.file_uploader("Upload missing documents", type=FILE_TYPES, accept_multiple_files=True)
    cols = st.columns(2)
    if cols[0].button("Upload and continue", type="primary", disabled=not more):
        with st.spinner("Resuming the claim..."):
            open_claim(api("POST", f"/claims/{claim['claim_id']}/documents", files=as_files(more)),
                       st.session_state.get("sample"))
        st.rerun()
    if sample := st.session_state.get("sample"):
        if cols[1].button(f"Demo: upload the missing sample documents for {sample}"):
            with st.spinner("Resuming the claim..."):
                open_claim(api("POST", f"/samples/{sample}/upload-late/{claim['claim_id']}"), sample)
            st.rerun()
    st.stop()

# --- confirm the rules read from an uploaded policy --------------------------
if claim["status"] == "awaiting_policy_confirmation":
    ask = claim["waiting_for"][0]
    d, evidence = ask["draft"], ask["evidence"]
    st.subheader("Check the rules we read from your policy")
    st.info("The payout depends on these. Compare each one with its quote, then correct and confirm below.")
    for r in sorted(evidence, key=lambda r: r["problem"] is None):
        value = "" if r["rule"].startswith("exclusion") else f": {r['value']}"
        where = f"page {r['page']}" if r["page"] else "no page"
        st.markdown(f"{'⚠️' if r['problem'] else '✅'} **{r['rule'].replace('_', ' ')}**{value}"
                    + (f" ({r['problem']})" if r["problem"] else ""))
        if r["quote"]:
            st.caption(f"{where}: “{r['quote']}”")

    KINDS = {"rupees_per_day": "Rupees per day", "percent_of_sum_insured": "% of sum insured per day",
             "no_limit": "No limit"}
    with st.form("policy"):
        left, right = st.columns(2)
        plan_name = left.text_input("Plan name", d["plan_name"])
        start = right.text_input("First policy start date (YYYY-MM-DD)", d["policy_start_date"] or "")
        total = left.number_input("Sum insured (₹)", min_value=1, value=d["sum_insured"], step=50000)
        copay = right.number_input("Co-pay (%)", 0, 100, value=d["copay_percent"])
        room = d["room_rent_limit"]
        kind = left.selectbox("Room rent limit", list(KINDS), format_func=KINDS.get, placeholder="Choose",
                              index=list(KINDS).index(room["kind"]) if room["kind"] in KINDS else None)
        room_value = right.number_input("Room limit value (leave empty for no limit)", min_value=0.0,
                                        value=float(room["value"]) if room["value"] else None)
        days = left.number_input("Initial waiting period (days)", min_value=0, value=d["initial_waiting_days"])
        consumables = right.selectbox("Are consumables paid?", [True, False], placeholder="Choose",
                                      format_func={True: "Yes", False: "No"}.get,
                                      index={True: 0, False: 1}.get(d["consumables_payable"]))
        conditions = left.text_area("Illnesses with a waiting period (one per line, as name: months)", height=180,
                                    value="\n".join(f"{k}: {v or ''}" for k, v in d["waiting_conditions"].items()))
        exclusions = right.text_area("Never covered (one per line)", "\n".join(d["exclusions"]), height=180)
        confirmed = st.form_submit_button("Confirm rules and continue", type="primary")
    if confirmed:
        lines = [ln.rpartition(":") for ln in conditions.splitlines() if ln.strip()]
        bad = [n or m for n, _, m in lines if not n.strip() or not m.strip().isdigit() or int(m) < 1]
        empty = [label for label, v in [("sum insured", total), ("co-pay", copay), ("start date", start),
                                        ("room rent limit", kind), ("initial waiting period", days),
                                        ("consumables", consumables)] if v is None or v == ""]
        if kind and kind != "no_limit" and not room_value:
            empty.append("room limit value")
        if empty or bad:
            st.error(" ".join(([f"Please fill in: {', '.join(empty)}."] if empty else [])
                              + ([f"Add the months for: {', '.join(bad)}."] if bad else [])))
            st.stop()
        body = {"plan_name": plan_name, "policy_start_date": start, "sum_insured": total, "copay_percent": copay,
                "room_rent_limit": {"kind": kind, "value": None if kind == "no_limit" else room_value},
                "initial_waiting_days": days, "consumables_payable": consumables,
                "waiting_conditions": {n.strip(): int(m) for n, _, m in lines},
                "exclusions": [e.strip() for e in exclusions.splitlines() if e.strip()]}
        with st.spinner("Checking the claim against these rules..."):
            open_claim(api("POST", f"/claims/{claim['claim_id']}/policy", json=body), st.session_state.get("sample"))
        st.rerun()
    st.stop()

# --- assessment --------------------------------------------------------------
a = claim.get("assessment") or {}
if a:
    st.subheader(f"{c.get('insured_name', '')} · {c.get('diagnosis', '')}")
    st.caption(f"Procedure: {c.get('procedure')} · plan **{c.get('plan')}** · policy {c.get('policy_number')} · "
               f"admitted {c.get('admission_date')}" + (" · accident" if c.get("is_accident") else ""))

    m = st.columns(4)
    m[0].metric("Claimed", inr(a["total_claimed"]))
    m[1].metric("Expected payout", inr(a["payable_amount"]))
    m[2].metric("You bear", inr(a["total_claimed"] - a["payable_amount"]))
    m[3].metric("Outlook", "Likely rejected" if a["decision"] == "likely_rejected" else "Payable")

    if c.get("reasoning"):
        st.markdown(f"**Medical review:** {c['reasoning']}")

    st.subheader("Policy checks")
    icon = {"pass": "✅", "deduction": "➖", "reject": "⛔"}
    order = {"reject": 0, "deduction": 1, "pass": 2}
    for f in sorted(claim["findings"], key=lambda f: order[f["status"]]):
        st.markdown(f"{icon[f['status']]} **{f['check'].replace('_', ' ')}**: {f['reason']}  \n"
                    f"<small>Policy clause {f['clause']}</small>", unsafe_allow_html=True)

    if a["decision"] == "payable":
        st.subheader("How the payout is calculated")
        b = a["breakdown"]
        rows = [("Room rent (capped)", b["room_rent"]), ("Associated charges", b["associated_charges"]),
                ("Pharmacy", b["pharmacy"]), ("Implants", b["implants"]), ("Consumables", b["consumables"]),
                ("Admissible", a["admissible_amount"]), ("Co-pay", -a["copay_amount"]),
                ("Expected payout", a["payable_amount"])]
        st.table({"Item": [r[0] for r in rows], "Amount": [inr(r[1]) for r in rows]})

    with st.expander("Full text report"):
        st.code(claim.get("report") or "", language=None)

# --- human review -----------------------------------------------------------
if claim["status"] == "awaiting_review":
    st.subheader("Review")
    note = st.text_input("Note (optional)")
    cols = st.columns(2)
    for col, decision, kind in [(cols[0], "approve", "primary"), (cols[1], "reject", "secondary")]:
        if col.button(decision.title(), type=kind, use_container_width=True):
            open_claim(api("POST", f"/claims/{claim['claim_id']}/review",
                           json={"decision": decision, "note": note}), st.session_state.get("sample"))
            st.rerun()
elif claim.get("review"):
    st.success(f"Reviewer decision: **{claim['review']['decision']}**"
               + (f": {claim['review']['note']}" if claim["review"].get("note") else ""))
