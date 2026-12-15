"""Deterministic policy rules: required documents, checks and the payout calculation.

The LLM never does arithmetic. It reads documents into structured fields; this
module turns those fields into money with plain, testable Python.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path
from typing import Any

from claimsense.state import Finding

POLICY_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"

DOC_TYPES = [
    "claim_form",
    "discharge_summary",
    "hospital_bill",
    "pharmacy_bill",
    "investigation_report",
    "id_proof",
    "policy_document",  # optional: only needed when the plan is not one of the built-in ones
]
ALWAYS_REQUIRED = ["claim_form", "discharge_summary", "hospital_bill", "id_proof"]
# Scaled down in proportion when the room is costlier than the cap.
ASSOCIATED_CHARGES = ["nursing", "consultation", "surgery_ot", "investigations"]

CHECKS = [
    "initial_waiting_period",
    "specific_waiting_period",
    "excluded_treatment",
    "room_rent",
    "consumables",
]


@cache
def load_policy(plan: str) -> dict[str, Any]:
    return json.loads((POLICY_DIR / f"{plan}.json").read_text())


def policy_for(claim: dict[str, Any]) -> dict[str, Any]:
    """The uploaded, human-confirmed policy if there is one, else the built-in demo plan."""
    return claim.get("policy") or load_policy(claim["plan"])


def plan_from_code(plan_code: str | None) -> str | None:
    if not plan_code:
        return None
    code = plan_code.upper()
    if "SURAKSHA" not in code:  # another insurer's "Plus" plan is not our demo plan
        return None
    if "PLUS" in code:
        return "plus"
    if "BASIC" in code:
        return "basic"
    return None


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------


def required_documents(bill: dict[str, Any] | None) -> list[str]:
    """Pharmacy bills / investigation reports are needed only if the bill charges for them.

    Until the hospital bill arrives we can only ask for the always-required set.
    """
    docs = list(ALWAYS_REQUIRED)
    charges = (bill or {}).get("charges", {})
    if charges.get("pharmacy"):
        docs.append("pharmacy_bill")
    if charges.get("investigations"):
        docs.append("investigation_report")
    return docs


def missing_documents(received: set[str], bill: dict[str, Any] | None) -> list[str]:
    return sorted(d for d in required_documents(bill) if d not in received)


# ---------------------------------------------------------------------------
# Policy checks (each returns one Finding; they run in parallel in the graph)
# ---------------------------------------------------------------------------


def months_between(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + (end.month - start.month)
    return months - 1 if end.day < start.day else months


def check_initial_waiting(claim: dict, policy: dict) -> Finding:
    days = (date.fromisoformat(claim["admission_date"]) - date.fromisoformat(claim["policy_start_date"])).days
    limit = policy["initial_waiting_days"]
    clause = "3.1 Initial waiting period"
    if days >= limit:
        return Finding(check="initial_waiting_period", status="pass", clause=clause,
                       reason=f"Admitted {days} days after policy start (limit {limit}).")
    if claim.get("is_accident"):
        return Finding(check="initial_waiting_period", status="pass", clause=clause,
                       reason=f"Admitted {days} days after policy start, but the waiting period "
                              f"does not apply to accidents.")
    return Finding(check="initial_waiting_period", status="reject", clause=clause,
                   reason=f"Illness treated {days} days after policy start; the first {limit} days are not covered.")


def check_specific_waiting(claim: dict, policy: dict) -> Finding:
    clause = "3.2 Specific waiting period"
    condition = claim.get("specific_condition")  # set by the extractor / LLM, or None
    if not condition:
        return Finding(check="specific_waiting_period", status="pass", clause=clause,
                       reason="Treatment is not for a condition with a specific waiting period.")
    months = months_between(date.fromisoformat(claim["policy_start_date"]),
                            date.fromisoformat(claim["admission_date"]))
    # Uploaded policies can have a different period for each condition.
    limit = policy.get("condition_months", {}).get(condition) or policy["specific_waiting_months"]
    if months >= limit:
        return Finding(check="specific_waiting_period", status="pass", clause=clause,
                       reason=f"{condition.title()} is covered: {months} months of cover (needs {limit}).")
    return Finding(check="specific_waiting_period", status="reject", clause=clause,
                   reason=f"{condition.title()} needs {limit} months of continuous cover; policy is only "
                          f"{months} months old.")


def check_exclusion(claim: dict, policy: dict) -> Finding:
    clause = "4. Permanent exclusions"
    excl = claim.get("exclusion")  # set by the extractor / LLM, or None
    if excl:
        return Finding(check="excluded_treatment", status="reject", clause=clause,
                       reason=f"Treatment falls under the exclusion '{excl}'.")
    return Finding(check="excluded_treatment", status="pass", clause=clause,
                   reason="Treatment is not under any permanent exclusion.")


def check_room_rent(claim: dict, policy: dict) -> Finding:
    clause = "2. Room rent and associated expenses"
    cap = policy["room_rent_cap_per_day"]
    rent = claim["bill"]["room_rent_per_day"]
    if cap is None or rent <= cap:
        return Finding(check="room_rent", status="pass", clause=clause,
                       reason="Room rent within the policy limit." if cap else "Plan has no room rent limit.")
    return Finding(check="room_rent", status="deduction", clause=clause,
                   reason=f"Room rent Rs.{rent}/day exceeds the Rs.{cap}/day limit, so associated charges "
                          f"are paid in proportion {cap}/{rent} = {cap / rent:.1%}.")


def check_consumables(claim: dict, policy: dict) -> Finding:
    clause = "6. Non-payable items"
    amount = claim["bill"]["charges"].get("consumables", 0)
    if not amount or policy["consumables_payable"]:
        return Finding(check="consumables", status="pass", clause=clause,
                       reason="No consumables billed." if not amount else "Consumables are payable on this plan.")
    return Finding(check="consumables", status="deduction", clause=clause,
                   reason=f"Consumables of Rs.{amount} are not payable on this plan.")


CHECK_FUNCS = {
    "initial_waiting_period": check_initial_waiting,
    "specific_waiting_period": check_specific_waiting,
    "excluded_treatment": check_exclusion,
    "room_rent": check_room_rent,
    "consumables": check_consumables,
}


# ---------------------------------------------------------------------------
# Payout
# ---------------------------------------------------------------------------


def _rupees(x: Decimal) -> int:
    return int(x.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_assessment(claim: dict, policy: dict, findings: list[Finding]) -> dict[str, Any]:
    bill = claim["bill"]
    charges: dict[str, int] = bill["charges"]
    los = bill["days"]
    rent = bill["room_rent_per_day"]
    total_claimed = rent * los + sum(charges.values())

    rejections = [f for f in findings if f["status"] == "reject"]
    flags = sorted({f["check"] for f in rejections})
    if rejections:
        return {"decision": "likely_rejected", "flags": flags, "total_claimed": total_claimed,
                "admissible_amount": 0, "copay_amount": 0, "payable_amount": 0, "breakdown": {}}

    cap = policy["room_rent_cap_per_day"]
    ratio = Decimal(1)
    room = Decimal(rent * los)
    if cap is not None and rent > cap:
        ratio = Decimal(cap) / Decimal(rent)
        room = Decimal(cap * los)
        flags.append("room_rent_exceeded")

    associated = sum((Decimal(charges.get(k, 0)) * ratio for k in ASSOCIATED_CHARGES), Decimal(0))
    consumables = Decimal(charges.get("consumables", 0))
    if consumables and not policy["consumables_payable"]:
        consumables = Decimal(0)
        flags.append("consumables_not_payable")

    admissible = room + associated + Decimal(charges.get("pharmacy", 0)) + Decimal(charges.get("implants", 0)) + consumables
    admissible = min(admissible, Decimal(policy["sum_insured"]))
    copay = admissible * Decimal(policy["copay_percent"]) / Decimal(100)
    if copay:
        flags.append("copay_applied")

    return {
        "decision": "payable",
        "flags": sorted(flags),
        "total_claimed": total_claimed,
        "admissible_amount": _rupees(admissible),
        "copay_amount": _rupees(copay),
        "payable_amount": _rupees(admissible - copay),
        "breakdown": {
            "room_rent": _rupees(room),
            "associated_charges": _rupees(associated),
            "pharmacy": charges.get("pharmacy", 0),
            "implants": charges.get("implants", 0),
            "consumables": _rupees(consumables),
        },
    }
