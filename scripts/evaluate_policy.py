"""Can Gemini read a policy's rules? Scores every field against an answer key.

  uv run python scripts/evaluate_policy.py

Reads the two sample policy PDFs plus a harder fictional one written in a different style: three pages,
"lakh" and "years", a different waiting period per illness, and no co-pay clause at all (must come back empty).
"""

from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from claimsense.llm_extractor import GeminiExtractor
from claimsense.policy_extractor import check_rules, draft_policy
from claimsense.rules import POLICY_DIR

HARD_PAGES = [
    """AROGYA SHIELD GOLD - Policy Schedule (FICTIONAL INSURER)
    Insured: A. Example. Date of inception of first policy: 15 June 2023. Policy period: 15/06/2026 to 14/06/2027.
    Sum Insured: Rs 7.5 Lakh. Cumulative bonus: Rs 1.5 Lakh. Premium paid: Rs 18,240.""",
    """SECTION C - BENEFITS
    C.1 Room, boarding and nursing as charged by the Hospital, subject to a ceiling of 2% of Sum Insured per day.
    C.2 Intensive care unit charges are subject to a ceiling of 4% of Sum Insured per day.
    C.3 Items of a personal or disposable nature such as gloves, gowns and syringes shall be reimbursed in full.
    C.4 Road ambulance up to Rs 2,000 per hospitalisation.""",
    """SECTION D - WAITING PERIODS AND EXCLUSIONS
    D.1 No claim is admissible for any disease manifesting in the first 30 days from inception, other than injury.
    D.2 Expenses for cataract and benign prostatic hypertrophy are payable only after 1 year of continuous cover.
    D.3 Expenses for joint replacement surgery are payable only after 3 years of continuous cover.
    D.4 Any pre-existing disease is covered once 36 months of continuous cover have elapsed.
    D.5 We will never pay for: (a) bariatric surgery; (b) refractive error correction; (c) unproven treatments.""",
]
HARD_KEY = {
    "policy_start_date": "2023-06-15", "sum_insured": 750000,
    "room_rent_limit": ("percent_of_sum_insured", 2.0), "copay_percent": None, "consumables_payable": True,
    "initial_waiting_days": 30,
    "waiting_conditions": {"cataract": 12, "benign prostatic hypertrophy": 12, "joint replacement surgery": 36},
    "exclusions": ["bariatric surgery", "refractive error correction", "unproven treatments"],
}


def sample_key(plan: str) -> dict:
    k = json.loads((POLICY_DIR / f"{plan}.json").read_text())
    cap = k["room_rent_cap_per_day"]
    return {
        "policy_start_date": None, "sum_insured": k["sum_insured"],
        "room_rent_limit": ("no_limit", None) if cap is None else ("percent_of_sum_insured", 1.0),
        "copay_percent": k["copay_percent"], "consumables_payable": k["consumables_payable"],
        "initial_waiting_days": k["initial_waiting_days"],
        "waiting_conditions": dict.fromkeys(k["specific_waiting_conditions"], k["specific_waiting_months"]),
        "exclusions": k["exclusions"],
    }


def tidy(field: str, value):
    if field == "room_rent_limit" and isinstance(value, dict):
        return value["kind"], None if value["kind"] == "no_limit" else value["value"]
    if field == "waiting_conditions":
        return {k.lower(): v for k, v in value.items()}
    if field == "exclusions":
        return sorted(v.lower() for v in value)
    return value


def main() -> None:
    reader = GeminiExtractor()
    cases = [(p, [x.extract_text() for x in PdfReader(POLICY_DIR / f"{p}.pdf").pages], sample_key(p))
             for p in ("basic", "plus")] + [("hard", HARD_PAGES, HARD_KEY)]
    right = total = 0  # a field left blank because its check failed counts as wrong here
    out = []
    for name, pages, key in cases:
        rules = reader.extract_policy(pages)
        rows = check_rules(rules, pages)
        draft = draft_policy(rules, rows)
        wrong = {f: {"expected": tidy(f, v), "got": tidy(f, draft[f])}
                 for f, v in key.items() if tidy(f, draft[f]) != tidy(f, v)}
        right, total = right + len(key) - len(wrong), total + len(key)
        flagged = {r["rule"]: r["problem"] for r in rows if r["problem"]}
        print(f"{name}: {len(key) - len(wrong)}/{len(key)} fields correct\n  wrong: {wrong}\n  flagged: {flagged}", flush=True)
        out.append({"policy": name, "wrong": wrong, "flagged": flagged, "evidence": rows})
    print(f"total {right}/{total}")
    dest = Path(__file__).resolve().parents[1] / "eval_results" / "policy_reading.json"
    dest.write_text(json.dumps({"model": reader.model, "correct": right, "total": total, "results": out}, indent=2))


if __name__ == "__main__":
    main()
