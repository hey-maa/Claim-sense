# ClaimSense

**A LangGraph agent that pre-checks Indian health-insurance claims before they are filed:** it finds missing documents, applies the policy's clauses, and estimates the payout, pausing for days if a document is missing and resuming exactly where it stopped.

**Live demo:** [healthpolicy-claimsense.streamlit.app](https://healthpolicy-claimsense.streamlit.app) · **API docs:** [claimsense-api.onrender.com/docs](https://claimsense-api.onrender.com/docs)
<sub>Hosted on free tiers: the first request after a quiet spell can take ~1 minute while the API wakes up. All data is synthetic.</sub>

---

## The problem

Many reimbursement claims in India are cut or rejected for reasons the patient could have caught beforehand:

- a **missing document** (pharmacy bill, investigation report, ID proof),
- a room **above the rent cap**, which triggers a *proportional deduction* on every associated charge, not only the room,
- a **waiting period** that hasn't ended (e.g. cataract or hernia within 24 months),
- an **excluded** treatment (cosmetic, dental),
- **co-pay** and **non-payable consumables**.

ClaimSense reads the hospital paperwork (PDFs, scans or photos) and the policy (an uploaded one, or a built-in demo plan) and answers: *what's missing, which clauses apply, and how much will the insurer pay?*

## How it works

```mermaid
flowchart LR
    START((start)) --> classify
    classify -- "Send x N (parallel)" --> extract
    extract --> assemble
    assemble -- "docs missing" --> wait["⏸ wait_for_documents<br/>interrupt() + Postgres"]
    wait -- "resume days later" --> classify
    assemble -- "policy uploaded" --> confirm["⏸ confirm_policy<br/>interrupt()"] --> interpret
    assemble -- "complete" --> interpret["interpret<br/>(LLM: condition / exclusion)"]
    interpret -- "Send x 5 (parallel)" --> checks["policy checks"]
    checks --> calculate["calculate payout<br/>(plain Python)"]
    calculate --> report --> review["⏸ human_review<br/>interrupt()"] --> finalize --> END((end))
```

1. **Classify** each upload (free title match first, Gemini only as fallback).
2. **Extract** fields from every document **in parallel** (`Send`), with Gemini **structured output** into Pydantic schemas.
3. **Assemble** one claim, run cross-document checks (patient name, bill totals), and work out which documents are required.
4. If something is missing, **`interrupt()`**: the state is checkpointed to **Postgres (Neon)** and the process can exit. Days later, `Command(resume=...)` with the new upload continues the same thread, and the graph **loops** back to classification.
5. If a **policy document** was uploaded, Gemini reads its rules, each with the sentence and page that proves it, and the graph **pauses for a person to confirm or correct them**. If the plan is unknown and no policy was uploaded, the graph asks for it like any other missing document.
6. **Interpret** the diagnosis and procedure against the policy wording (e.g. *phacoemulsification* → cataract → 24-month waiting period).
7. Run **five policy checks in parallel** (`Send`); a reducer merges their findings.
8. **Calculate** the payout with deterministic rules. **The LLM never does arithmetic.**
9. **Pause for human review** (`interrupt()`), then finalise.

### Why LangGraph instead of a LangChain chain

| Need | Chain | LangGraph (used here) |
|---|---|---|
| Wait days for a missing document, survive restarts | not supported | `interrupt()` + `PostgresSaver` checkpointing |
| Go back and re-process when new documents arrive | chains are acyclic | `wait_for_documents → classify` cycle |
| Extract 6 documents / run 5 checks concurrently and merge | limited | `Send` fan-out + state reducers |
| Human approval before finalising | custom glue | `interrupt()` / `Command(resume=)` |
| Explicit, testable routing | prompt-driven | conditional edges in code |

## Guardrails against LLM errors

- **Grounding check.** Every date and rupee amount Gemini extracts must literally appear in the document text. If one doesn't, the document is re-extracted once; if it still doesn't match, the reviewer sees *"please verify ..."* instead of the agent silently trusting it. (This came from a real eval failure where a policy start date was misread.)
- **Policy rules need proof.** Code checks that each quoted sentence really is in the policy and really contains the number. A rule that fails is left blank for the person to fill in, never assumed.
- **Scans are flagged.** Scanned text is written by the LLM too, so the grounding check can't fully vouch for it; the reviewer is told which documents to compare with the originals.
- **Closed label sets.** Medical interpretation must choose from the policy's own lists of conditions and exclusions; any other answer is discarded.
- **Deterministic money.** Payouts are computed in Python with `Decimal`, checked against an independently written answer key.
- **Cross-document consistency.** Name mismatches and bill totals that don't add up become reviewer warnings.
- **Resilience.** Rate limiter shared across parallel branches, timeouts, and a fallback model.

## Evaluation

20 synthetic claims across 9 scenarios (clean, missing documents, room-rent cap, waiting periods, an accident inside the 30-day window, exclusions, co-pay/consumables, mixed). Each case has an answer key computed by a **separate** reference implementation.

<!-- EVAL_RESULTS -->
| Metric (20 cases) | Regex baseline | Gemini, run 1 | Gemini, run 2 (+ grounding check) |
|---|---|---|---|
| Missing documents identified | 100% | 95% | **100%** |
| Decision (payable / likely rejected) | 100% | 95% | **100%** |
| Flags (each clause that applied) | 100% | 90% | **100%** |
| Payout exact to the rupee | 100% | 95% | **100%** |
| **All four correct** | 100% | 90% | **100%** |
| Avg seconds per claim | <0.1 | 23 | 30 |

Model: `gemini-3.5-flash-lite` (fallback `gemini-3.1-flash-lite`). Per-case results: [`eval_results/`](eval_results/).

**What the numbers mean.** The regex baseline is perfect only because it was written for these exact PDF layouts; it would break on a real hospital's bill. Gemini handles arbitrary layouts. In run 1 it misread a policy start date in one case (C16), which wrongly triggered the 30-day waiting period, and one case hit the free-tier rate limit (C19). The fixes were the grounding check above and a request rate matched to the quota. Run 2 scored 100% with no unresolved grounding failures. LLM extraction is not deterministic, so this is evidence the guardrails work on this set, not a guarantee; 20 synthetic cases is a small benchmark.
<!-- /EVAL_RESULTS -->

Re-run: `uv run python scripts/evaluate.py --extractor llm` (or `--extractor rules` for the regex baseline).

### Scans and uploaded policies

| Test (real Gemini, `gemini-3.5-flash-lite`) | Result |
|---|---|
| 9 claims (one per scenario) turned into grey, tilted, noisy scans and photos | 9/9 exact payout, ~53 s each |
| 4 normal PDF claims re-run after the prompt changes | 4/4 exact payout |
| Policy rules read from 3 fictional policies | 23/24 fields |

The missed field matters: on a policy showing both dates, Gemini took the start of the *current policy period* as the date cover *first* began, which would wrongly re-apply waiting periods. Rewording the prompt did not fix it. The code now flags any start date whose quote contains two dates and leaves the field blank for the person. The scans are synthetic and cleaner than many real ones, so treat these as small-sample results.

Re-run: `uv run python scripts/evaluate.py --scanned --cases C09` and `uv run python scripts/evaluate_policy.py`.

## Tech stack

LangGraph · Gemini (via `langchain-google-genai`, structured output) · Postgres on Neon (LangGraph checkpointer) · FastAPI · Streamlit · Docker · Render · Streamlit Community Cloud · pytest

## Run it locally

```bash
# prerequisites: uv (https://docs.astral.sh/uv/), a Neon (or any Postgres) URL, a Gemini API key
cp .env.example .env            # fill in GOOGLE_API_KEY and DATABASE_URL
uv sync

uv run pytest                   # 65 tests, offline (rule-based extractor, in-memory checkpointer)

# the multi-day pause/resume demo: three separate processes, state lives in Postgres
uv run python scripts/run_case.py start   C20      # pauses: id_proof missing
uv run python scripts/run_case.py upload  C20      # resumes, computes the payout
uv run python scripts/run_case.py approve C20

# API + UI
uv run uvicorn claimsense.api:app --reload         # http://127.0.0.1:8000/docs
uv run streamlit run ui/app.py
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/claims` | upload PDFs, scans or photos, start a claim |
| `GET` | `/claims/{id}` | status, findings, assessment |
| `POST` | `/claims/{id}/documents` | upload missing documents → resumes the graph |
| `POST` | `/claims/{id}/policy` | confirm or correct the rules read from an uploaded policy |
| `POST` | `/claims/{id}/review` | `{"decision": "approve" \| "reject", "note": ""}` |
| `GET` | `/samples` · `POST /samples/{case}/start` | run a bundled synthetic case |

If `CLAIMSENSE_API_KEY` is set, calls must send it as `X-API-Key`.

## Project layout

```
src/claimsense/
  state.py          graph state + reducers
  graph.py          the LangGraph: nodes, edges, interrupts, Send fan-outs
  rules.py          required documents, policy checks, payout maths (no LLM)
  extractors.py     extractor interface + regex baseline
  llm_extractor.py  Gemini structured-output extractor + grounding check
  policy_extractor.py  policy rules with quotes, checks, confirmation form
  service.py        start / upload / review / status; Postgres checkpointer
  api.py            FastAPI
ui/app.py           Streamlit front end
scripts/            data generator, CLI demo, eval runner
data/               synthetic policies + 20 claim cases with answer keys
tests/              graph, API and grounding tests
```

## Limitations and next steps

- Tested only on synthetic documents, not on real hospital bills or real policy wordings.
- Uploaded policies: ICU limits, per-treatment caps and sum insured already used are not modelled.
- Anyone with a claim's link can open it: there are no user accounts. Not suitable for real medical documents.
- Pre-existing-disease detection from medical history is not modelled yet.
- Synchronous requests (~20-30 s per claim with the LLM); a production version would queue work and stream progress.

## Data and disclaimer

Every insurer, hospital, person, policy and amount in this repository is **fictional** and generated by `scripts/generate_data.py`; each PDF is watermarked *SYNTHETIC - FOR DEMO ONLY*. ClaimSense is a portfolio project, not insurance or medical advice.
