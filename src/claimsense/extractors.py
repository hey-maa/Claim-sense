"""Document understanding: classify a document, extract its fields, interpret the medical facts.

Two implementations share one interface:
  * RuleBasedExtractor: regex over the PDF text. Free, offline, used by unit tests.
  * GeminiExtractor (Step 3): LLM with structured output; handles layouts regexes can't.

Pick one with CLAIMSENSE_EXTRACTOR=rules|llm (default: llm when a Gemini key exists).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Protocol

from claimsense.policy_extractor import PolicyRules


ILLEGIBLE = "[illegible]"  # what transcribe() writes where a scan can't be read


class ScansNotSupported(Exception):
    pass


class Extractor(Protocol):
    name: str

    def transcribe(self, data: bytes, mime_type: str) -> str:
        """Text of a scanned PDF or photo."""
        ...

    def classify(self, filename: str, text: str) -> str | None: ...

    def extract(self, doc_type: str, text: str) -> dict[str, Any]: ...

    def extract_policy(self, pages: list[str]) -> PolicyRules: ...

    def interpret_medical(self, claim: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
        """Return {"specific_condition": str|None, "exclusion": str|None}."""
        ...


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

WATERMARK_LINE = re.compile(r"^SYNTHETIC - FOR DEMO ONLY.*$", re.M)


def clean(text: str) -> str:
    return WATERMARK_LINE.sub("", text).strip()


def money(s: str | None) -> int:
    """'Rs. 1,20,500' -> 120500"""
    if not s:
        return 0
    m = re.search(r"[\d,]+", re.sub(r"^\s*Rs\.?", "", s.strip()))
    return int(m.group(0).replace(",", "")) if m else 0


def iso(d: str | None) -> str | None:
    if not d:
        return None
    m = re.search(r"(\d{2})-(\d{2})-(\d{4})", d)
    return datetime.strptime(m.group(0), "%d-%m-%Y").date().isoformat() if m else None


def fields_by_label(text: str, labels: list[str]) -> dict[str, str]:
    """Value of each label = text between it and the next label found (handles wrapped cells)."""
    flat = re.sub(r"\s+", " ", text)
    hits = []
    for lab in labels:
        i = flat.find(lab)
        if i >= 0:
            hits.append((i, i + len(lab), lab))
    hits.sort()
    out: dict[str, str] = {}
    for i, (_start, end, lab) in enumerate(hits):
        nxt = hits[i + 1][0] if i + 1 < len(hits) else len(flat)
        out[lab] = flat[end:nxt].strip(" :")
    return out


# ---------------------------------------------------------------------------
# rule-based implementation
# ---------------------------------------------------------------------------

TITLE_TO_TYPE = [
    ("claim form", "claim_form"),
    ("discharge summary", "discharge_summary"),
    ("itemised bill", "hospital_bill"),
    ("pharmacy bill", "pharmacy_bill"),
    ("investigation report", "investigation_report"),
    ("identity card", "id_proof"),
    ("policy wording", "policy_document"),
    ("policy schedule", "policy_document"),
]

BILL_LABELS = {
    "Nursing charges": "nursing",
    "Doctor consultation": "consultation",
    "Surgeon, anaesthetist": "surgery_ot",
    "Investigations (lab": "investigations",
    "Pharmacy & medicines": "pharmacy",
    "Implants": "implants",
    "Medical consumables": "consumables",
}

SPECIFIC_KEYWORDS = {
    "cataract": "cataract",
    "hernia": "hernia",
    "knee replacement": "knee replacement",
    "kidney stone": "kidney stones",
    "renal calcul": "kidney stones",
    "sinusitis": "sinusitis",
}
EXCLUSION_KEYWORDS = {
    "cosmetic": "cosmetic or aesthetic surgery",
    "aesthetic": "cosmetic or aesthetic surgery",
    "dental": "dental treatment",
    "tooth": "dental treatment",
    "molar": "dental treatment",
    "infertility": "infertility treatment",
    "ivf": "infertility treatment",
    "self-inflicted": "self-inflicted injury",
}


class RuleBasedExtractor:
    name = "rules"

    def transcribe(self, data: bytes, mime_type: str) -> str:
        raise ScansNotSupported("reading scans and photos needs the Gemini extractor")

    def classify(self, filename: str, text: str) -> str | None:
        head = clean(text)[:400].lower()
        for needle, doc_type in TITLE_TO_TYPE:
            if needle in head:
                return doc_type
        return None

    def extract(self, doc_type: str, text: str) -> dict[str, Any]:
        text = clean(text)
        return getattr(self, f"_{doc_type}")(text)

    def extract_policy(self, pages: list[str]) -> PolicyRules:
        return PolicyRules.empty()  # regexes can't read arbitrary policies: the person fills in the form

    # --- per document type -------------------------------------------------

    def _claim_form(self, text: str) -> dict[str, Any]:
        f = fields_by_label(text, ["Policy number", "Plan", "Policy start date", "Insured person", "Hospital",
                                   "Date of admission", "Date of discharge", "Nature of hospitalisation",
                                   "Diagnosis (as per hospital)", "Total amount claimed",
                                   "Bank account for payment"])
        code = re.search(r"\(([A-Z-]+)\)", f.get("Plan", ""))
        return {
            "policy_number": f.get("Policy number"),
            "plan_code": code.group(1) if code else f.get("Plan"),
            "policy_start_date": iso(f.get("Policy start date")),
            "insured_name": (f.get("Insured person") or "").split(",")[0].strip() or None,
            "admission_date": iso(f.get("Date of admission")),
            "discharge_date": iso(f.get("Date of discharge")),
            "is_accident": (f.get("Nature of hospitalisation") or "").lower().startswith("accident"),
            "diagnosis": f.get("Diagnosis (as per hospital)"),
            "total_claimed": money(f.get("Total amount claimed")),
        }

    def _discharge_summary(self, text: str) -> dict[str, Any]:
        f = fields_by_label(text, ["Patient", "IP number", "Date of admission", "Date of discharge",
                                   "Room category", "Presenting complaints", "Final diagnosis",
                                   "Procedure / treatment", "Past history", "Course in hospital",
                                   "Condition at discharge", "Treating doctor"])
        return {
            "patient_name": (f.get("Patient") or "").split(",")[0].strip() or None,
            "admission_date": iso(f.get("Date of admission")),
            "discharge_date": iso(f.get("Date of discharge")),
            "room_category": f.get("Room category"),
            "complaints": f.get("Presenting complaints"),
            "diagnosis": f.get("Final diagnosis"),
            "procedure": f.get("Procedure / treatment"),
        }

    def _hospital_bill(self, text: str) -> dict[str, Any]:
        room = re.search(r"Room rent - (.+?) \((\d+) day\(s\) x Rs\. ([\d,]+)\)", text, re.S)
        charges: dict[str, int] = {}
        for line in text.splitlines():
            for label, key in BILL_LABELS.items():
                if line.startswith(label):
                    charges[key] = money(re.findall(r"Rs\. [\d,]+", line)[-1])
        total = re.search(r"TOTAL.*?(Rs\. [\d,]+)", text)
        patient = re.search(r"Patient: (.+?) \|", text)
        return {
            "patient_name": patient.group(1) if patient else None,
            "room_type": room.group(1).strip() if room else None,
            "days": int(room.group(2)) if room else 0,
            "room_rent_per_day": money(room.group(3)) if room else 0,
            "charges": charges,
            "total": money(total.group(1)) if total else 0,
        }

    def _pharmacy_bill(self, text: str) -> dict[str, Any]:
        total = re.search(r"TOTAL (Rs\. [\d,]+)", text)
        return {"total": money(total.group(1)) if total else 0}

    def _investigation_report(self, text: str) -> dict[str, Any]:
        return {"has_results": "Result" in text}

    def _id_proof(self, text: str) -> dict[str, Any]:
        f = fields_by_label(text, ["Name", "Year of birth", "Gender", "ID number"])
        return {"name": f.get("Name")}

    # --- medical interpretation ---------------------------------------------

    def interpret_medical(self, claim: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
        text = f"{claim.get('diagnosis', '')} {claim.get('procedure', '')}".lower()
        specific = next((v for k, v in SPECIFIC_KEYWORDS.items() if k in text), None)
        if specific not in policy["specific_waiting_conditions"]:
            specific = None
        exclusion = next((v for k, v in EXCLUSION_KEYWORDS.items() if k in text), None)
        return {"specific_condition": specific, "exclusion": exclusion,
                "reasoning": "keyword match on diagnosis and procedure"}


def get_extractor(name: str | None = None) -> Extractor:
    import os

    name = name or os.getenv("CLAIMSENSE_EXTRACTOR") or ("llm" if os.getenv("GOOGLE_API_KEY") else "rules")
    if name == "rules":
        return RuleBasedExtractor()
    if name == "llm":
        from claimsense.llm_extractor import GeminiExtractor  # added in Step 3

        return GeminiExtractor()
    raise ValueError(f"unknown extractor {name!r}")
