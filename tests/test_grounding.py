"""Grounding check: every date and amount the LLM returns must appear in the source text."""

from claimsense.graph import consistency_warnings
from claimsense.llm_extractor import ungrounded_fields

TEXT = """Policy start date 01-04-2022 Date of admission 19-11-2026
Room rent - Deluxe (3 day(s) x Rs. 10,000) Rs. 30,000  Surgeon Rs. 90,000  TOTAL Rs. 1,09,500"""


def test_correct_values_are_grounded():
    fields = {"policy_start_date": "2022-04-01", "admission_date": "2026-11-19", "days": 3,
              "room_rent_per_day": 10000, "charges": {"surgery_ot": 90000, "nursing": 0}, "total": 109500,
              "is_accident": False, "name": "x"}
    assert ungrounded_fields(fields, TEXT) == []


def test_misread_date_is_caught():
    # the C16 failure: a date that is not in the document
    assert ungrounded_fields({"policy_start_date": "2026-11-01"}, TEXT) == ["policy_start_date"]


def test_amounts_must_match_whole_numbers():
    # 9000 is a substring of 90000 but not a number in the text
    assert ungrounded_fields({"charges": {"surgery_ot": 9000}, "total": 109500}, TEXT) == ["charges.surgery_ot"]


def test_ungrounded_fields_become_reviewer_warnings():
    w = consistency_warnings({"claim_form": {"_ungrounded": ["policy_start_date"]}})
    assert any("verify claim form" in x and "policy_start_date" in x for x in w)
