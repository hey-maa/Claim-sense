"""Gemini-backed extractor: structured output into Pydantic schemas.

Design choices:
  * Hybrid classification: a free title match first, the LLM only when that fails.
  * Structured output: Gemini must return JSON matching a Pydantic schema, so
    amounts arrive as ints and dates as dates, not prose.
  * The LLM extracts and interprets; it never computes the payout (see rules.py).
  * A shared rate limiter keeps parallel Send branches under the free-tier RPM,
    with retries and a cheaper fallback model.
"""

from __future__ import annotations

import os
import re
from datetime import date
from functools import cache
from typing import Any, Literal

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from claimsense.extractors import RuleBasedExtractor, clean
from claimsense.rules import POLICY_DIR

DocType = Literal[
    "claim_form", "discharge_summary", "hospital_bill", "pharmacy_bill", "investigation_report", "id_proof", "unknown"
]

# ---------------------------------------------------------------------------
# Schemas (field descriptions are part of the prompt)
# ---------------------------------------------------------------------------


class Classification(BaseModel):
    doc_type: DocType = Field(description="Which claim document this is; 'unknown' if none fit.")


class ClaimForm(BaseModel):
    policy_number: str | None
    plan_code: str | None = Field(description="Plan code, e.g. NGI-SURAKSHA-BASIC")
    policy_start_date: date | None
    insured_name: str | None
    admission_date: date | None
    discharge_date: date | None
    is_accident: bool = Field(description="True only if hospitalisation is due to an accident or injury")
    diagnosis: str | None
    total_claimed: int = Field(description="Total amount claimed in rupees, digits only")


class DischargeSummary(BaseModel):
    patient_name: str | None
    admission_date: date | None
    discharge_date: date | None
    room_category: str | None
    complaints: str | None
    diagnosis: str | None = Field(description="Final diagnosis")
    procedure: str | None = Field(description="Procedure or treatment given")


class BillCharges(BaseModel):
    nursing: int = 0
    consultation: int = Field(0, description="Doctor consultation / visit charges")
    surgery_ot: int = Field(0, description="Surgeon, anaesthetist and operation theatre charges")
    investigations: int = Field(0, description="Lab and radiology investigations")
    pharmacy: int = Field(0, description="Pharmacy and medicines")
    implants: int = Field(0, description="Implants such as stents, plates, lenses, mesh")
    consumables: int = Field(0, description="Medical consumables: gloves, syringes, kits")


class HospitalBill(BaseModel):
    patient_name: str | None
    room_type: str | None
    days: int = Field(description="Number of days of room rent billed")
    room_rent_per_day: int = Field(description="Room rent per day in rupees")
    charges: BillCharges = Field(description="Every other line item, in rupees. Use 0 if absent.")
    total: int = Field(description="Bill total in rupees")


class PharmacyBill(BaseModel):
    total: int


class InvestigationReport(BaseModel):
    has_results: bool
    tests: list[str] = Field(default_factory=list)


class IdProof(BaseModel):
    name: str | None


class MedicalInterpretation(BaseModel):
    specific_condition: str | None = Field(
        description="The policy's specific-waiting-period condition this treatment is for, copied exactly "
                    "from the list given, or null if none applies.")
    exclusion: str | None = Field(
        description="The policy's permanent exclusion this treatment falls under, copied exactly from the "
                    "list given, or null if none applies.")
    reasoning: str = Field(description="One or two sentences explaining the decision, citing the clause.")


SCHEMAS: dict[str, type[BaseModel]] = {
    "claim_form": ClaimForm,
    "discharge_summary": DischargeSummary,
    "hospital_bill": HospitalBill,
    "pharmacy_bill": PharmacyBill,
    "investigation_report": InvestigationReport,
    "id_proof": IdProof,
}

EXTRACT_PROMPT = """You extract fields from an Indian health-insurance claim document.
Document type: {doc_type}
Rules:
- Copy values exactly as written; do not guess. Use null when a field is absent.
- Amounts: rupees as plain integers ("Rs. 1,20,500" -> 120500).
- Dates in the document are DD-MM-YYYY.

Document text:
<document>
{text}
</document>"""

INTERPRET_PROMPT = """You review a hospital claim against an insurance policy.

Treatment:
- Diagnosis: {diagnosis}
- Procedure: {procedure}

Specific-waiting-period conditions in this policy: {conditions}
Permanent exclusions in this policy: {exclusions}

Relevant policy wording:
<policy>
{policy_text}
</policy>

Decide whether the treatment is FOR one of the listed specific-waiting conditions, and whether it falls
under one of the listed exclusions. Use medical knowledge: e.g. phacoemulsification treats cataract;
herniorrhaphy treats hernia. A condition only counts if it is the reason for this treatment, not a
coincidental mention. Answer with items copied exactly from the lists, or null."""


def ungrounded_fields(fields: dict[str, Any], text: str, prefix: str = "") -> list[str]:
    """Names of date/amount fields whose value does not literally appear in the source text.

    LLM extraction is not deterministic and can misread a date or a number. Every
    date and rupee amount we act on must be visible in the document, so we check.
    """
    digits_only = re.sub(r"(?<=\d),(?=\d)", "", text)  # "1,20,500" -> "120500"
    bad = []
    for key, value in fields.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            bad += ungrounded_fields(value, text, prefix=f"{name}.")
        elif isinstance(value, str) and ISO_DATE.fullmatch(value):
            y, m, d = value.split("-")
            if f"{d}-{m}-{y}" not in text:
                bad.append(name)
        elif isinstance(value, int) and not isinstance(value, bool) and value >= 100:
            if not re.search(rf"(?<!\d){value}(?!\d)", digits_only):
                bad.append(name)
    return bad


ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@cache
def _policy_text(plan: str) -> str:
    from claimsense.service import pdf_text

    return clean(pdf_text(POLICY_DIR / f"{plan}.pdf"))


@cache
def _rate_limiter() -> InMemoryRateLimiter:
    rps = float(os.getenv("CLAIMSENSE_LLM_RPS", "0.25"))  # 15 requests/minute: free-tier limit
    return InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1, max_bucket_size=2)


def _llm(model: str) -> ChatGoogleGenerativeAI:
    # Fail fast (timeout + few retries) so an overloaded model hands over to the fallback quickly.
    return ChatGoogleGenerativeAI(model=model, max_retries=2, timeout=45, rate_limiter=_rate_limiter())


class GeminiExtractor:
    name = "llm"

    def __init__(self, model: str | None = None, fallback_model: str | None = None):
        self.model = model or os.getenv("CLAIMSENSE_MODEL", "gemini-3.5-flash-lite")
        self.fallback_model = fallback_model or os.getenv("CLAIMSENSE_FALLBACK_MODEL", "gemini-3.1-flash-lite")
        self._rules = RuleBasedExtractor()

    def _structured(self, schema: type[BaseModel]):
        primary = _llm(self.model).with_structured_output(schema)
        if self.fallback_model and self.fallback_model != self.model:
            return primary.with_fallbacks([_llm(self.fallback_model).with_structured_output(schema)])
        return primary

    def classify(self, filename: str, text: str) -> str | None:
        cheap = self._rules.classify(filename, text)
        if cheap:
            return cheap
        prompt = (f"Classify this health-insurance claim document. Filename: {filename}\n\n"
                  f"<document>\n{clean(text)[:3000]}\n</document>")
        result: Classification = self._structured(Classification).invoke(prompt)
        return None if result.doc_type == "unknown" else result.doc_type

    def extract(self, doc_type: str, text: str) -> dict[str, Any]:
        text = clean(text)
        prompt = EXTRACT_PROMPT.format(doc_type=doc_type, text=text)
        fields: dict[str, Any] = {}
        for _attempt in range(2):  # one re-extraction if grounding fails
            result = self._structured(SCHEMAS[doc_type]).invoke(prompt)
            fields = result.model_dump(mode="json")  # dates -> "YYYY-MM-DD" strings, safe to checkpoint
            bad = ungrounded_fields(fields, text)
            if not bad:
                return fields
        # Still not grounded: keep the values but tell the reviewer which ones to verify.
        fields["_ungrounded"] = bad
        return fields

    def interpret_medical(self, claim: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
        result: MedicalInterpretation = self._structured(MedicalInterpretation).invoke(INTERPRET_PROMPT.format(
            diagnosis=claim.get("diagnosis"),
            procedure=claim.get("procedure"),
            conditions=", ".join(policy["specific_waiting_conditions"]),
            exclusions=", ".join(policy["exclusions"]),
            policy_text=_policy_text(policy["plan"]),
        ))
        # Guard against the model inventing labels outside the policy's lists.
        specific = result.specific_condition if result.specific_condition in policy["specific_waiting_conditions"] else None
        exclusion = result.exclusion if result.exclusion in policy["exclusions"] else None
        return {"specific_condition": specific, "exclusion": exclusion, "reasoning": result.reasoning}
