"""Policy rules must be backed by real quotes. Uses the real sample policy PDF; the LLM's answer is faked."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError
from pypdf import PdfReader

from claimsense import service
from claimsense.api import create_app
from claimsense.extractors import RuleBasedExtractor
from claimsense.graph import build_graph
from claimsense.policy_extractor import (
    ConfirmedPolicy,
    PolicyRules,
    check_rules,
    draft_policy,
    find_page,
    numbers_in,
    to_policy,
)
from claimsense.rules import POLICY_DIR, check_specific_waiting, plan_from_code

PAGES = [p.extract_text() for p in PdfReader(POLICY_DIR / "basic.pdf").pages]
WAIT = "The following conditions are covered only after 24 months of continuous coverage"


def answer(**changes) -> PolicyRules:
    """A correct reading of basic.pdf, with optional mistakes."""
    key = json.loads((POLICY_DIR / "basic.json").read_text())
    good = {
        "plan_name": "Suraksha Basic",
        "policy_start_date": {},
        "sum_insured": {"value": 500000, "quote": "Sum Insured: Rs. 5,00,000 per policy year", "page": 1},
        "room_rent_limit": {"kind": "percent_of_sum_insured", "value": 1,
                            "quote": "payable up to 1% of the Sum Insured per day", "page": 1},
        "copay_percent": {"value": 10, "quote": "A co-payment of 10% applies to every admissible claim", "page": 1},
        "consumables_payable": {"value": False, "quote": "are not payable and will be deducted", "page": 1},
        "initial_waiting_days": {"value": 30, "quote": "Any illness contracted within 30 days", "page": 1},
        "ped_waiting_months": {"value": 48, "quote": "covered after 48 months of continuous coverage", "page": 1},
        "specific_waiting_conditions": [{"name": n, "months": 24, "quote": WAIT, "page": 1}
                                        for n in key["specific_waiting_conditions"]],
        "exclusions": [{"name": n, "quote": "The Company shall not be liable for", "page": 1}
                       for n in key["exclusions"]],
    }
    return PolicyRules.model_validate(good | changes)


def problems(rules: PolicyRules) -> dict[str, str]:
    found = {r["rule"]: r["problem"] for r in check_rules(rules, PAGES) if r["problem"]}
    found.pop("policy_start_date", None)  # the generic wording doesn't state one; tested separately
    return found


def confirm(rules: PolicyRules, **edits) -> dict:
    evidence = check_rules(rules, PAGES)
    draft = draft_policy(rules, evidence, "2022-01-01")
    return to_policy(ConfirmedPolicy.model_validate(draft | edits), draft, evidence)


def test_correct_reading_has_no_problems_and_matches_the_answer_key():
    assert problems(answer()) == {}
    key = json.loads((POLICY_DIR / "basic.json").read_text())
    got = confirm(answer())
    for k in set(key) - {"plan", "plan_code", "ped_waiting_months"}:
        assert got[k] == key[k], k


def test_invented_quote_is_caught():
    bad = answer(copay_percent={"value": 20, "quote": "A co-payment of 20% applies to every claim", "page": 1})
    assert problems(bad) == {"copay_percent": "the quoted sentence is not in the policy"}


def test_value_that_disagrees_with_its_quote_is_caught():
    bad = answer(initial_waiting_days={"value": 90, "quote": "Any illness contracted within 30 days", "page": 1})
    assert "does not say 90" in problems(bad)["initial_waiting_days"]


def test_silent_policy_is_reported_and_never_assumed():
    rules = answer(copay_percent={"value": None})
    assert problems(rules) == {"copay_percent": "not found in the policy"}
    with pytest.raises(ValidationError, match="copay_percent"):
        confirm(rules)
    assert confirm(rules, copay_percent=5)["copay_percent"] == 5


def test_room_limit_not_stated_is_not_treated_as_no_limit():
    rules = answer(room_rent_limit={"kind": "not_stated"})
    with pytest.raises(ValidationError, match="room_rent_limit"):
        confirm(rules)
    assert confirm(rules, room_rent_limit={"kind": "no_limit"})["room_rent_cap_per_day"] is None


def test_percentage_room_limit_follows_an_edited_sum_insured():
    assert confirm(answer(), sum_insured=300000)["room_rent_cap_per_day"] == 3000


def test_edited_value_no_longer_cites_the_quote():
    assert "initial_waiting_days" in confirm(answer())["sources"]
    assert "initial_waiting_days" not in confirm(answer(), initial_waiting_days=60)["sources"]


def test_wrong_page_number_is_corrected():
    assert find_page("covers  Cataract\nsurgery", ["intro page", "It covers cataract surgery."], claimed=1) == 2


def test_indian_units():
    assert 500000 in numbers_in("Sum insured Rs. 5 Lakh")
    assert 24 in numbers_in("after 2 years of cover", "months")
    assert 2 in numbers_in("after 2 years of cover")


def test_start_date_is_checked_against_its_quote():
    rules = answer(policy_start_date={"value": "2022-04-01", "quote": "Policy starts 01/05/2022", "page": 1})
    row = check_rules(rules, ["Policy starts 01/05/2022"])[0]
    assert "does not say 2022-04-01" in row["problem"]


def test_current_policy_period_is_not_accepted_as_the_first_start_date():
    quote = "Policy period: 15/06/2026 to 14/06/2027"  # a real misreading by Gemini
    rules = answer(policy_start_date={"value": "2026-06-15", "quote": quote, "page": 1})
    evidence = check_rules(rules, [quote])
    assert "more than one date" in evidence[0]["problem"]
    assert draft_policy(rules, evidence)["policy_start_date"] is None  # blank, not prefilled with a wrong date


def test_other_insurers_plans_are_not_mistaken_for_the_demo_plans():
    assert plan_from_code("NGI-SURAKSHA-PLUS") == "plus"
    assert plan_from_code("Other Insurer Health Plus") is None


# --- through the graph and API ---------------------------------------------


class PolicyReader(RuleBasedExtractor):
    def __init__(self, rules: PolicyRules):
        self.rules = rules

    def extract_policy(self, pages):
        return self.rules


def documents(case: str, unknown_plan: bool = True) -> list:
    ups = [service.upload_from_path(f) for f in sorted((POLICY_DIR.parent / "claims" / case).glob("*.pdf"))]
    if unknown_plan:
        for u in ups:
            u["text"] = u["text"].replace("SURAKSHA", "OTHER")
    return ups


@pytest.mark.parametrize("case", ["C09", "C12", "C16", "C18"])  # basic-plan cases: rent, waiting, exclusion, co-pay
def test_uploaded_policy_gives_the_same_payout_as_the_answer_key(case):
    graph = build_graph(InMemorySaver(), PolicyReader(answer()))
    s = service.start(graph, case, documents(case))
    assert s["missing_documents"] == ["policy_document"]  # unknown plan: the agent asks for the policy

    s = service.add_documents(graph, case, [service.upload_from_path(POLICY_DIR / "basic.pdf")])
    assert s["status"] == "awaiting_policy_confirmation"
    assert s["assessment"] is None  # nothing is calculated before a person confirms

    s = service.confirm_policy(graph, case, ConfirmedPolicy.model_validate(s["waiting_for"][0]["draft"]))
    expected = json.loads((POLICY_DIR.parent / "claims" / case / "case.json").read_text())["expected"]
    assert s["status"] == "awaiting_review"
    assert s["assessment"]["payable_amount"] == expected["payable_amount"]
    assert s["assessment"]["decision"] == expected["decision"]
    assert any(f["clause"].startswith("page 1: ") for f in s["findings"])


def test_each_condition_uses_its_own_waiting_period():
    policy = {"specific_waiting_months": 48, "condition_months": {"hernia": 12, "knee replacement": 48}}
    claim = {"policy_start_date": "2024-01-01", "admission_date": "2026-01-01"}
    assert check_specific_waiting(claim | {"specific_condition": "hernia"}, policy)["status"] == "pass"
    assert check_specific_waiting(claim | {"specific_condition": "knee replacement"}, policy)["status"] == "reject"


def test_api_confirms_policy_and_rejects_incomplete_rules(monkeypatch):
    monkeypatch.delenv("CLAIMSENSE_API_KEY", raising=False)
    folder = POLICY_DIR.parent / "claims" / "C09"
    files = [("files", (f.name, f.read_bytes(), "application/pdf"))
             for f in [*sorted(folder.glob("*.pdf")), POLICY_DIR / "basic.pdf"]]
    with TestClient(create_app(InMemorySaver(), PolicyReader(answer()))) as c:
        body = c.post("/claims", files=files).json()
        url, draft = f"/claims/{body['claim_id']}/policy", body["waiting_for"][0]["draft"]
        assert c.post(url, json=draft | {"sum_insured": None}).status_code == 422
        assert c.post(url, json=draft).json()["status"] == "awaiting_review"
        assert c.post(url, json=draft).status_code == 409  # already confirmed
