"""Generate synthetic insurance policies and claim cases (PDFs + answer keys).

Everything here is fictional: insurer, hospitals, people, numbers. Every PDF page
carries a "SYNTHETIC - FOR DEMO ONLY" watermark.

Outputs:
  data/policies/<plan>.json   exact rules (used by the deterministic calculator)
  data/policies/<plan>.pdf    human-readable policy wording (read by the LLM)
  data/claims/<case>/*.pdf    claim documents submitted up front
  data/claims/<case>/late/    documents the user "uploads days later" (missing-doc cases)
  data/claims/<case>/case.json  answer key

The expected payout is computed here by an independent reference implementation,
so the agent's own calculator is checked against it rather than against itself.

Usage: uv run python scripts/generate_data.py
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INSURER = "Nirvana General Insurance Ltd. (FICTIONAL)"
WATERMARK = "SYNTHETIC - FOR DEMO ONLY"

# ---------------------------------------------------------------------------
# Policies: the single source of truth for rules
# ---------------------------------------------------------------------------

POLICIES: dict[str, dict] = {
    "basic": {
        "plan": "basic",
        "plan_code": "NGI-SURAKSHA-BASIC",
        "plan_name": "Suraksha Basic",
        "sum_insured": 500_000,
        "room_rent_cap_per_day": 5_000,  # 1% of sum insured
        "copay_percent": 10,
        "consumables_payable": False,
        "initial_waiting_days": 30,
        "specific_waiting_months": 24,
        "specific_waiting_conditions": [
            "cataract",
            "hernia",
            "knee replacement",
            "kidney stones",
            "sinusitis",
        ],
        "ped_waiting_months": 48,
        "exclusions": [
            "cosmetic or aesthetic surgery",
            "dental treatment",
            "infertility treatment",
            "self-inflicted injury",
        ],
    },
    "plus": {
        "plan": "plus",
        "plan_code": "NGI-SURAKSHA-PLUS",
        "plan_name": "Suraksha Plus",
        "sum_insured": 1_000_000,
        "room_rent_cap_per_day": None,
        "copay_percent": 0,
        "consumables_payable": True,
        "initial_waiting_days": 30,
        "specific_waiting_months": 24,
        "specific_waiting_conditions": [
            "cataract",
            "hernia",
            "knee replacement",
            "kidney stones",
            "sinusitis",
        ],
        "ped_waiting_months": 36,
        "exclusions": [
            "cosmetic or aesthetic surgery",
            "dental treatment",
            "infertility treatment",
            "self-inflicted injury",
        ],
    },
}

REQUIRED_ALWAYS = ["claim_form", "discharge_summary", "hospital_bill", "id_proof"]
# Associated medical expenses: scaled down when room rent exceeds the cap.
ASSOCIATED = ["nursing", "consultation", "surgery_ot", "investigations"]
CHARGE_LABELS = {
    "nursing": "Nursing charges",
    "consultation": "Doctor consultation / visit charges",
    "surgery_ot": "Surgeon, anaesthetist & OT charges",
    "investigations": "Investigations (lab & radiology)",
    "pharmacy": "Pharmacy & medicines (see pharmacy bill)",
    "implants": "Implants",
    "consumables": "Medical consumables (gloves, syringes, kits)",
}


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass
class Case:
    case_id: str
    scenario: str
    plan: str
    patient: str
    age: int
    gender: str
    hospital: str
    city: str
    policy_start: date
    admission: date
    los: int  # length of stay, days
    diagnosis: str
    procedure: str
    complaints: str
    condition_tag: str | None  # ground-truth label for waiting-period matching
    room_type: str
    room_rent_per_day: int
    charges: dict[str, int]
    accident: bool = False
    excluded: bool = False
    missing: list[str] = field(default_factory=list)
    tests: list[tuple[str, str]] = field(default_factory=list)

    @property
    def discharge(self) -> date:
        return self.admission + timedelta(days=self.los)

    def charge(self, key: str) -> int:
        return self.charges.get(key, 0)


def c(**kw) -> dict[str, int]:
    return kw


H1 = ("Sunrise Multispeciality Hospital (Fictional)", "Pune")
H2 = ("Lotus Care Hospital (Fictional)", "Bengaluru")
H3 = ("Ganga Valley Medical Centre (Fictional)", "Lucknow")

CASES: list[Case] = [
    # --- clean ---------------------------------------------------------------
    Case("C01", "clean", "plus", "Rohan Mehta", 34, "M", *H1, date(2023, 4, 1), date(2026, 11, 18), 4,
         "Dengue fever with thrombocytopenia", "Conservative management, platelet monitoring",
         "High-grade fever for 5 days with body ache and low platelets", "dengue",
         "Single private room", 6000,
         c(nursing=4000, consultation=6000, investigations=12000, pharmacy=9500, consumables=2500),
         tests=[("Platelet count", "48,000 /uL (low)"), ("Dengue NS1 antigen", "Positive")]),
    Case("C02", "clean", "plus", "Priya Sharma", 27, "F", *H2, date(2022, 8, 15), date(2026, 11, 22), 3,
         "Acute appendicitis", "Laparoscopic appendectomy",
         "Right lower abdominal pain with vomiting since 1 day", "appendicitis",
         "Single private room", 7000,
         c(nursing=3000, consultation=8000, surgery_ot=45000, investigations=6500, pharmacy=11000, consumables=4000),
         tests=[("USG abdomen", "Inflamed appendix, 9 mm"), ("WBC count", "14,200 /uL (raised)")]),
    Case("C03", "clean", "plus", "Gopal Krishnan", 62, "M", *H3, date(2021, 1, 10), date(2026, 11, 10), 5,
         "Community-acquired pneumonia", "IV antibiotics and oxygen support",
         "Cough with fever and breathlessness for 4 days", "pneumonia",
         "Twin-sharing room", 5500,
         c(nursing=5000, consultation=7500, investigations=9000, pharmacy=14000, consumables=3000),
         tests=[("Chest X-ray", "Right lower lobe consolidation"), ("CRP", "86 mg/L (raised)")]),
    Case("C04", "clean_copay", "basic", "Deepak Joshi", 41, "M", *H1, date(2024, 6, 1), date(2026, 11, 25), 2,
         "Fracture of right distal radius (fall at home)", "Open reduction and internal fixation with plate",
         "Fall at home with pain and swelling of right wrist", "fracture",
         "Twin-sharing room", 4000,
         c(nursing=2000, consultation=5000, surgery_ot=40000, investigations=4500, pharmacy=6000, implants=18000),
         accident=True, tests=[("X-ray right wrist", "Displaced distal radius fracture")]),
    # --- missing documents ---------------------------------------------------
    Case("C05", "missing_docs", "plus", "Kavya Nair", 30, "F", *H2, date(2023, 9, 1), date(2026, 11, 28), 2,
         "Acute gastroenteritis with moderate dehydration", "IV fluids and supportive care",
         "Loose stools and vomiting since 2 days", "gastroenteritis",
         "Single private room", 5000,
         c(nursing=2000, consultation=3000, investigations=3500, pharmacy=4500, consumables=1500),
         missing=["discharge_summary"]),
    Case("C06", "missing_docs", "basic", "Vikram Singh", 45, "M", *H3, date(2022, 2, 1), date(2026, 11, 20), 3,
         "Urinary tract infection with fever", "IV antibiotics",
         "Burning micturition with fever and chills for 3 days", "uti",
         "Twin-sharing room", 4500,
         c(nursing=2500, consultation=4500, investigations=5000, pharmacy=7000),
         missing=["hospital_bill", "id_proof"]),
    Case("C07", "missing_docs", "plus", "Neha Gupta", 36, "F", *H1, date(2020, 7, 1), date(2026, 11, 15), 4,
         "Acute viral hepatitis A", "Supportive management",
         "Yellowish discolouration of eyes, nausea and fatigue for a week", "hepatitis",
         "Single private room", 6500,
         c(nursing=3500, consultation=6000, investigations=8000, pharmacy=12500, consumables=2000),
         missing=["pharmacy_bill"]),
    Case("C08", "missing_docs", "basic", "Suresh Pillai", 55, "M", *H2, date(2021, 5, 20), date(2026, 12, 1), 3,
         "Lower respiratory tract infection", "IV antibiotics and nebulisation",
         "Productive cough and fever for 5 days", "lrti",
         "Single standard room", 5000,  # exactly at the cap: must NOT trigger deduction
         c(nursing=2500, consultation=4500, investigations=6000, pharmacy=8000),
         missing=["investigation_report"]),
    # --- room rent over the cap (proportional deduction) ---------------------
    Case("C09", "room_rent", "basic", "Ananya Das", 39, "F", *H3, date(2022, 11, 1), date(2026, 11, 12), 3,
         "Symptomatic cholelithiasis (gallstones)", "Laparoscopic cholecystectomy",
         "Recurrent upper abdominal pain after meals for 2 months", "gallstones",
         "Deluxe single room", 10000,
         c(nursing=4500, consultation=9000, surgery_ot=60000, investigations=7000, pharmacy=10000)),
    Case("C10", "room_rent", "basic", "Imran Shaikh", 50, "M", *H1, date(2021, 3, 15), date(2026, 11, 5), 4,
         "Acute inferior wall myocardial infarction", "Coronary angioplasty with drug-eluting stent",
         "Sudden chest pain radiating to left arm with sweating", "heart attack",
         "Private room with attendant", 7500,
         c(nursing=6000, consultation=12000, surgery_ot=80000, investigations=15000, pharmacy=18000, implants=45000),
         tests=[("ECG", "ST elevation in II, III, aVF"), ("Troponin I", "12.4 ng/mL (raised)")]),
    Case("C11", "room_rent", "basic", "Meera Kulkarni", 33, "F", *H2, date(2023, 1, 1), date(2026, 11, 26), 3,
         "Acute pyelonephritis", "IV antibiotics",
         "Flank pain, fever with chills and vomiting", "pyelonephritis",
         "Single private room", 6000,
         c(nursing=3000, consultation=4500, investigations=6500, pharmacy=9000, consumables=5000)),
    # --- waiting periods -----------------------------------------------------
    Case("C12", "waiting_period", "basic", "Rahul Verma", 29, "M", *H3, date(2026, 11, 1), date(2026, 11, 21), 3,
         "Enteric fever (typhoid)", "IV antibiotics",
         "Step-ladder fever for 7 days with abdominal discomfort", "typhoid",
         "Twin-sharing room", 4000,
         c(nursing=2000, consultation=4000, investigations=5500, pharmacy=6500),
         tests=[("Typhidot IgM", "Positive")]),
    Case("C13", "waiting_period", "plus", "Lakshmi Iyer", 67, "F", *H2, date(2025, 10, 1), date(2026, 12, 2), 1,
         "Senile cataract, left eye", "Phacoemulsification with foldable IOL implantation (day care)",
         "Progressive blurring of vision in left eye for 1 year", "cataract",
         "Day-care bed", 3000,
         c(consultation=2000, surgery_ot=35000, investigations=1500, pharmacy=2500, implants=15000)),
    Case("C14", "waiting_period", "basic", "Harish Menon", 48, "M", *H1, date(2025, 6, 10), date(2026, 12, 5), 2,
         "Right inguinal hernia", "Laparoscopic hernia repair with mesh",
         "Swelling in right groin increasing on coughing for 6 months", "hernia",
         "Twin-sharing room", 4500,
         c(nursing=2000, consultation=5000, surgery_ot=55000, investigations=4000, pharmacy=5000, implants=12000)),
    Case("C15", "accident_in_waiting", "plus", "Manpreet Kaur", 26, "F", *H3, date(2026, 11, 15), date(2026, 11, 25), 2,
         "Head injury with scalp laceration following road traffic accident", "Wound suturing and CT-guided observation",
         "Two-wheeler accident with head injury, brief loss of consciousness", "accident",
         "Single private room", 5000,
         c(nursing=2000, consultation=5000, surgery_ot=8000, investigations=9000, pharmacy=4000, consumables=1500),
         accident=True, tests=[("CT brain", "No intracranial bleed")]),
    # --- exclusions ----------------------------------------------------------
    Case("C16", "exclusion", "basic", "Pooja Bansal", 28, "F", *H1, date(2022, 4, 1), date(2026, 11, 19), 1,
         "Dorsal nasal hump (aesthetic concern)", "Cosmetic rhinoplasty (aesthetic nose reshaping)",
         "Desires correction of nasal shape for appearance; no breathing difficulty", "cosmetic",
         "Single private room", 6000,
         c(nursing=1500, consultation=5000, surgery_ot=90000, investigations=3000, pharmacy=4000),
         excluded=True),
    Case("C17", "exclusion", "plus", "Farhan Qureshi", 38, "M", *H2, date(2021, 8, 1), date(2026, 12, 3), 1,
         "Missing lower right first molar", "Dental implant placement (day care)",
         "Wants replacement of missing molar tooth", "dental",
         "Day-care bed", 2000,
         c(consultation=2000, surgery_ot=25000, investigations=1500, pharmacy=1500, implants=30000),
         excluded=True),
    # --- co-pay and consumables ----------------------------------------------
    Case("C18", "copay_consumables", "basic", "Sunita Rao", 52, "F", *H3, date(2022, 9, 1), date(2026, 11, 8), 4,
         "Acute calculous cholecystitis, managed conservatively", "IV antibiotics and analgesics",
         "Right upper abdominal pain with fever for 2 days", "cholecystitis",
         "Twin-sharing room", 4500,
         c(nursing=4000, consultation=6000, investigations=9000, pharmacy=13000, consumables=8000)),
    Case("C19", "copay_consumables", "plus", "Anil Kumar", 58, "M", *H1, date(2020, 12, 1), date(2026, 11, 14), 5,
         "Cellulitis of left leg with abscess", "Incision and drainage under anaesthesia",
         "Painful swelling and redness of left leg with fever", "cellulitis",
         "Single private room", 8000,
         c(nursing=5000, consultation=7000, surgery_ot=15000, investigations=7000, pharmacy=16000, consumables=9000)),
    # --- mixed ---------------------------------------------------------------
    Case("C20", "mixed", "basic", "Sneha Patil", 44, "F", *H2, date(2022, 1, 15), date(2026, 11, 30), 3,
         "Symptomatic uterine fibroids", "Total laparoscopic hysterectomy",
         "Heavy menstrual bleeding and anaemia for 1 year", "fibroids",
         "Deluxe single room", 8000,
         c(nursing=4500, consultation=9000, surgery_ot=70000, investigations=8000, pharmacy=12000, consumables=6000),
         missing=["id_proof"]),
]


# ---------------------------------------------------------------------------
# Reference implementation of the rules (answer key)
# ---------------------------------------------------------------------------


def months_between(start: date, end: date) -> int:
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return months


def rupees(x: Decimal) -> int:
    return int(x.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def required_documents(case: Case) -> list[str]:
    docs = list(REQUIRED_ALWAYS)
    if case.charge("pharmacy"):
        docs.append("pharmacy_bill")
    if case.charge("investigations"):
        docs.append("investigation_report")
    return docs


def expected_outcome(case: Case) -> dict:
    pol = POLICIES[case.plan]
    flags: list[str] = []
    days_cover = (case.admission - case.policy_start).days
    months_cover = months_between(case.policy_start, case.admission)

    if case.excluded:
        flags.append("excluded_treatment")
    if days_cover < pol["initial_waiting_days"] and not case.accident:
        flags.append("initial_waiting_period")
    if case.condition_tag in pol["specific_waiting_conditions"] and months_cover < pol["specific_waiting_months"]:
        flags.append("specific_waiting_period")

    room_total = case.room_rent_per_day * case.los
    total_claimed = room_total + sum(case.charges.values())

    breakdown: dict[str, int] = {}
    if flags:
        decision = "likely_rejected"
        admissible = copay = payable = Decimal(0)
    else:
        decision = "payable"
        cap = pol["room_rent_cap_per_day"]
        ratio = Decimal(1)
        if cap is not None and case.room_rent_per_day > cap:
            ratio = Decimal(cap) / Decimal(case.room_rent_per_day)
            flags.append("room_rent_exceeded")
        room_adm = Decimal(min(case.room_rent_per_day, cap or case.room_rent_per_day) * case.los)
        assoc_adm = sum((Decimal(case.charge(k)) * ratio for k in ASSOCIATED), Decimal(0))
        cons_adm = Decimal(case.charge("consumables")) if pol["consumables_payable"] else Decimal(0)
        if case.charge("consumables") and not pol["consumables_payable"]:
            flags.append("consumables_not_payable")
        admissible = (
            room_adm + assoc_adm + Decimal(case.charge("pharmacy")) + Decimal(case.charge("implants")) + cons_adm
        )
        admissible = min(admissible, Decimal(pol["sum_insured"]))
        copay = admissible * Decimal(pol["copay_percent"]) / Decimal(100)
        if copay:
            flags.append("copay_applied")
        payable = admissible - copay
        breakdown = {
            "room_rent": rupees(room_adm),
            "associated_charges": rupees(assoc_adm),
            "pharmacy": case.charge("pharmacy"),
            "implants": case.charge("implants"),
            "consumables": rupees(cons_adm),
        }

    return {
        "missing_documents": sorted(case.missing),
        "flags": sorted(flags),
        "decision": decision,
        "total_claimed": total_claimed,
        "admissible_amount": rupees(admissible),
        "copay_amount": rupees(copay),
        "payable_amount": rupees(payable),
        "breakdown": breakdown,
    }


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------

STYLES = getSampleStyleSheet()
H = ParagraphStyle("h", parent=STYLES["Heading2"], spaceAfter=4)
SMALL = ParagraphStyle("s", parent=STYLES["Normal"], fontSize=8.5, textColor=colors.grey)
BODY = STYLES["Normal"]


def inr(n: int | float) -> str:
    """Indian digit grouping: 1234567 -> Rs. 12,34,567"""
    s = str(int(round(n)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return f"Rs. {s}"


def d(x: date) -> str:
    return x.strftime("%d-%m-%Y")


def _watermark(canvas, _doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 40)
    canvas.setFillColor(colors.Color(0.85, 0.85, 0.85, alpha=0.5))
    canvas.translate(A4[0] / 2, A4[1] / 2)
    canvas.rotate(40)
    canvas.drawCentredString(0, 0, WATERMARK)
    canvas.restoreState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawString(15 * mm, 10 * mm, WATERMARK + " - all names, hospitals and amounts are fictional")


def build_pdf(path: Path, flow: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm, title=path.stem)
    doc.build(flow, onFirstPage=_watermark, onLaterPages=_watermark)


def kv_table(rows: list[tuple[str, str]]) -> Table:
    t = Table([[Paragraph(f"<b>{k}</b>", BODY), Paragraph(v, BODY)] for k, v in rows], colWidths=[55 * mm, 115 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def money_table(rows: list[list[str]], header: list[str]) -> Table:
    t = Table([header] + rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
    ]))
    return t


def hospital_header(case: Case, title: str) -> list:
    return [
        Paragraph(f"<b>{case.hospital}</b>, {case.city}", STYLES["Title"]),
        Paragraph(title, H),
    ]


def policy_number(case: Case) -> str:
    return f"NGI/{case.plan.upper()[:3]}/{case.policy_start.year}/{1000 + int(case.case_id[1:]):06d}"


def render_policy(pol: dict, path: Path) -> None:
    cap = pol["room_rent_cap_per_day"]
    room_clause = (
        f"Room rent, boarding and nursing expenses are payable up to <b>1% of the Sum Insured per day</b> "
        f"(i.e. {inr(cap)} per day). If the Insured Person occupies a room whose rent exceeds this limit, "
        f"then all Associated Medical Expenses (nursing, consultation and doctor visit charges, surgeon, "
        f"anaesthetist and operation theatre charges, and investigations) shall be payable only in the "
        f"proportion that the eligible room rent bears to the actual room rent incurred. This proportionate "
        f"deduction does not apply to pharmacy, medicines and implants."
        if cap else
        "Room rent: no limit. Any room category is payable in full."
    )
    copay_clause = (
        f"A co-payment of <b>{pol['copay_percent']}%</b> applies to every admissible claim. The Company "
        f"pays {100 - pol['copay_percent']}% of the admissible amount; the Insured Person bears the rest."
        if pol["copay_percent"] else "No co-payment applies."
    )
    consumables_clause = (
        "Medical consumables (gloves, syringes, masks, kits and similar non-medical items) are payable."
        if pol["consumables_payable"] else
        "Medical consumables (gloves, syringes, masks, kits and similar non-medical items) are "
        "<b>not payable</b> and will be deducted from the claim."
    )
    sections = [
        ("1. Schedule", f"Plan: {pol['plan_name']} ({pol['plan_code']}). Sum Insured: {inr(pol['sum_insured'])} "
                        f"per policy year. Basis: reimbursement of in-patient hospitalisation expenses."),
        ("2. Room rent and associated expenses", room_clause),
        ("3.1 Initial waiting period",
         f"Any illness contracted within <b>{pol['initial_waiting_days']} days</b> of the first policy start date "
         f"is not covered. This waiting period does not apply to hospitalisation due to an <b>accident</b>."),
        ("3.2 Specific waiting period",
         f"The following conditions are covered only after <b>{pol['specific_waiting_months']} months</b> of "
         f"continuous coverage: {', '.join(pol['specific_waiting_conditions'])}."),
        ("3.3 Pre-existing diseases",
         f"Pre-existing diseases are covered after {pol['ped_waiting_months']} months of continuous coverage."),
        ("4. Permanent exclusions",
         "The Company shall not be liable for: " + "; ".join(pol["exclusions"]) + "."),
        ("5. Co-payment", copay_clause),
        ("6. Non-payable items", consumables_clause),
        ("7. Claim documents",
         "For reimbursement, submit: duly filled claim form; discharge summary; final itemised hospital bill "
         "with payment receipt; photo identity proof of the insured; pharmacy bills (where medicines are "
         "billed); investigation reports (where investigations are billed)."),
        ("8. Limit of liability",
         "The total amount payable shall not exceed the available Sum Insured."),
    ]
    flow = [Paragraph(INSURER, STYLES["Title"]),
            Paragraph(f"Policy Wording - {pol['plan_name']} Health Insurance", H), Spacer(1, 6)]
    for title, text in sections:
        flow += [Paragraph(f"<b>{title}</b>", BODY), Paragraph(text, BODY), Spacer(1, 8)]
    build_pdf(path, flow)


def render_claim_form(case: Case, path: Path) -> None:
    pol = POLICIES[case.plan]
    total = case.room_rent_per_day * case.los + sum(case.charges.values())
    flow = [Paragraph(INSURER, STYLES["Title"]), Paragraph("Reimbursement Claim Form - Part A", H), kv_table([
        ("Policy number", policy_number(case)),
        ("Plan", f"{pol['plan_name']} ({pol['plan_code']})"),
        ("Policy start date", d(case.policy_start)),
        ("Insured person", f"{case.patient}, {case.age} / {case.gender}"),
        ("Hospital", f"{case.hospital}, {case.city}"),
        ("Date of admission", d(case.admission)),
        ("Date of discharge", d(case.discharge)),
        ("Nature of hospitalisation", "Accident" if case.accident else "Illness"),
        ("Diagnosis (as per hospital)", case.diagnosis),
        ("Total amount claimed", inr(total)),
        ("Bank account for payment", "XXXXXXXX4321 (synthetic)"),
    ]), Spacer(1, 10), Paragraph(
        "I declare that the information furnished is true and correct. - Signed: "
        f"{case.patient}, {d(case.discharge + timedelta(days=2))}", BODY)]
    build_pdf(path, flow)


def render_discharge_summary(case: Case, path: Path) -> None:
    flow = hospital_header(case, "Discharge Summary") + [kv_table([
        ("Patient", f"{case.patient}, {case.age} / {case.gender}"),
        ("IP number", f"IP-{case.admission:%y%m}-{int(case.case_id[1:]):04d}"),
        ("Date of admission", d(case.admission)),
        ("Date of discharge", d(case.discharge)),
        ("Room category", case.room_type),
        ("Presenting complaints", case.complaints),
        ("Final diagnosis", case.diagnosis),
        ("Procedure / treatment", case.procedure),
        ("Past history", "No known co-morbidities."),
        ("Course in hospital",
         f"Patient was admitted and managed with {case.procedure.lower()}. Recovery was uneventful."),
        ("Condition at discharge", "Stable. Advised follow-up after 7 days."),
        ("Treating doctor", "Dr. A. Rao, MS (synthetic)"),
    ])]
    build_pdf(path, flow)


def render_hospital_bill(case: Case, path: Path) -> None:
    rows = [[f"Room rent - {case.room_type} ({case.los} day(s) x {inr(case.room_rent_per_day)})",
             inr(case.room_rent_per_day * case.los)]]
    for key, label in CHARGE_LABELS.items():
        if case.charge(key):
            rows.append([label, inr(case.charge(key))])
    total = case.room_rent_per_day * case.los + sum(case.charges.values())
    rows.append(["TOTAL (paid in full by patient)", inr(total)])
    flow = hospital_header(case, "Final Itemised Bill cum Receipt") + [
        Paragraph(f"Patient: {case.patient} | Bill no: B-{case.case_id}-{case.discharge:%Y%m%d} | "
                  f"Admission {d(case.admission)} - Discharge {d(case.discharge)}", BODY),
        Spacer(1, 8), money_table(rows, ["Particulars", "Amount"])]
    build_pdf(path, flow)


def render_pharmacy_bill(case: Case, path: Path) -> None:
    amt = case.charge("pharmacy")
    a, b = round(amt * 0.5), round(amt * 0.3)
    items = [("Inj. Ceftriaxone 1 g (and other injectables)", a), ("IV fluids (RL / NS)", b),
             ("Oral tablets and syrups", amt - a - b)]
    rows = [[n, inr(v)] for n, v in items] + [["TOTAL", inr(amt)]]
    flow = [Paragraph(f"<b>{case.hospital} - In-house Pharmacy</b>", STYLES["Title"]),
            Paragraph("Pharmacy Bill", H),
            Paragraph(f"Patient: {case.patient} | Period {d(case.admission)} - {d(case.discharge)}", BODY),
            Spacer(1, 8), money_table(rows, ["Item", "Amount"])]
    build_pdf(path, flow)


def render_investigation_report(case: Case, path: Path) -> None:
    tests = case.tests or [("Complete blood count", "Reviewed"), ("Serum creatinine", "0.9 mg/dL"),
                           ("Random blood sugar", "104 mg/dL")]
    flow = hospital_header(case, "Investigation Reports") + [
        Paragraph(f"Patient: {case.patient} | Sample date: {d(case.admission)}", BODY), Spacer(1, 8),
        money_table([[t, r] for t, r in tests] + [["", "Reports verified by: Dr. P. Shah (synthetic)"]],
                    ["Test", "Result"])]
    build_pdf(path, flow)


def render_id_proof(case: Case, path: Path) -> None:
    flow = [Paragraph("Photo Identity Card (SYNTHETIC SAMPLE)", STYLES["Title"]), kv_table([
        ("Name", case.patient),
        ("Year of birth", str(case.admission.year - case.age)),
        ("Gender", case.gender),
        ("ID number", f"XXXX-XXXX-{4000 + int(case.case_id[1:]) * 37 % 6000:04d}"),
    ])]
    build_pdf(path, flow)


RENDERERS = {
    "claim_form": render_claim_form,
    "discharge_summary": render_discharge_summary,
    "hospital_bill": render_hospital_bill,
    "pharmacy_bill": render_pharmacy_bill,
    "investigation_report": render_investigation_report,
    "id_proof": render_id_proof,
}


# ---------------------------------------------------------------------------


def main() -> None:
    for sub in ("policies", "claims"):
        shutil.rmtree(DATA / sub, ignore_errors=True)

    for plan, pol in POLICIES.items():
        (DATA / "policies").mkdir(parents=True, exist_ok=True)
        (DATA / "policies" / f"{plan}.json").write_text(json.dumps(pol, indent=2))
        render_policy(pol, DATA / "policies" / f"{plan}.pdf")

    print(f"{'case':<5} {'plan':<6} {'scenario':<20} {'missing':<34} {'decision':<16} {'claimed':>9} {'payable':>9}  flags")
    for case in CASES:
        folder = DATA / "claims" / case.case_id
        docs = required_documents(case)
        assert set(case.missing) <= set(docs), f"{case.case_id}: missing doc not required"
        for doc in docs:
            target = folder / ("late" if doc in case.missing else "") / f"{doc}.pdf"
            RENDERERS[doc](case, target)
        exp = expected_outcome(case)
        meta = {
            "case_id": case.case_id,
            "scenario": case.scenario,
            "plan": case.plan,
            "policy_number": policy_number(case),
            "required_documents": docs,
            "initial_documents": [x for x in docs if x not in case.missing],
            "late_documents": case.missing,
            "expected": exp,
        }
        (folder / "case.json").write_text(json.dumps(meta, indent=2))
        print(f"{case.case_id:<5} {case.plan:<6} {case.scenario:<20} {','.join(case.missing) or '-':<34} "
              f"{exp['decision']:<16} {exp['total_claimed']:>9} {exp['payable_amount']:>9}  {','.join(exp['flags'])}")

    print(f"\nWrote {len(POLICIES)} policies and {len(CASES)} cases to {DATA}")


if __name__ == "__main__":
    main()
