"""Human-readable pre-check report, built only from computed facts (no LLM numbers)."""

from __future__ import annotations

from claimsense.state import Finding


def inr(n: int | float) -> str:
    s = str(int(round(n)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return f"Rs. {s}"


ICON = {"pass": "OK ", "deduction": "DED", "reject": "REJ"}


def render_report(claim: dict, findings: list[Finding], assessment: dict) -> str:
    lines = [
        f"Claim pre-check for {claim.get('insured_name') or 'insured'} "
        f"(policy {claim.get('policy_number')}, plan {claim.get('plan')})",
        f"Diagnosis: {claim.get('diagnosis')} | Procedure: {claim.get('procedure')}",
        f"Admitted {claim.get('admission_date')}, discharged {claim.get('discharge_date')}"
        + (" | accident" if claim.get("is_accident") else ""),
    ]
    if claim.get("reasoning"):
        lines.append(f"Medical review: {claim['reasoning']}")
    lines += ["", "Policy checks:"]
    for f in sorted(findings, key=lambda f: ["reject", "deduction", "pass"].index(f["status"])):
        lines.append(f"  [{ICON[f['status']]}] {f['check']}: {f['reason']} (clause {f['clause']})")

    a = assessment
    lines += ["", f"Amount claimed:    {inr(a['total_claimed'])}"]
    if a["decision"] == "likely_rejected":
        lines.append("Outcome: LIKELY TO BE REJECTED. Expected payout Rs. 0.")
    else:
        b = a["breakdown"]
        lines += [
            f"  room rent        {inr(b['room_rent'])}",
            f"  associated       {inr(b['associated_charges'])}",
            f"  pharmacy         {inr(b['pharmacy'])}",
            f"  implants         {inr(b['implants'])}",
            f"  consumables      {inr(b['consumables'])}",
            f"Admissible:        {inr(a['admissible_amount'])}",
            f"Co-pay:          - {inr(a['copay_amount'])}",
            f"Expected payout:   {inr(a['payable_amount'])}",
            f"You bear:          {inr(a['total_claimed'] - a['payable_amount'])}",
        ]
    if claim.get("warnings"):
        lines += ["", "Warnings:"] + [f"  - {w}" for w in claim["warnings"]]
    return "\n".join(lines)
