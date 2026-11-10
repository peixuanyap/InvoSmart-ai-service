"""Behavioural tests for the classification layer (rules, context, gate)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.classify import get_model  # noqa: E402
from app.lexicon import SCENARIO_CODES, normalise, rule_match  # noqa: E402

m = get_model()

CASES = [
    # description, supplier, expected code
    ("Dell Latitude Laptop", None, "003"),
    ("IPHONE 15 CASE", None, "022"),                     # accessory, not the device
    ("USB-C CABLE 1M", None, "022"),
    ("Unifi 300Mbps", None, "017"),
    ("Consultation Fee", None, "022"),                   # professional fee without medical context
    ("Consultation Fee", "Klinik Mesra Sdn Bhd", "020"),  # same words at a clinic
    ("Scaling & Polishing", None, "041"),
    ("Badminton court 2 hrs", None, "038"),
    ("Court 2 hours", "Sunway Sports Centre", "038"),
    ("Takaful premium", None, "015"),
    ("Premium beef 500g", None, "022"),
    ("Exercise book A4 120pgs", None, "022"),
    ("Novel paperback", None, "026"),
    ("Sugar free gum", None, "022"),
    ("Monthly fee", "Tadika Ceria", "002"),
    ("Monthly fee", "Anytime Fitness Bangsar", "013"),
    ("Wheelchair foldable", None, "039"),
    ("Sewa kereta Bezza 3 hari", None, "028"),
    ("Servis kereta 10000km", None, "030"),
    ("Derma masjid", None, "007"),
    ("EV charging 25kWh", None, "029"),
    ("Cement OPC 50kg", None, "005"),
    ("Interest on term loan", None, "016"),
    ("Vaccination influenza", None, "020"),
    ("Staff claim reimbursement parking", None, "027"),
    ("Nasi lemak ayam", None, "022"),
    ("Panadol 10s", None, "022"),
    ("Breast pump electric", None, "001"),
    ("IVF cycle 1", None, "042"),
    ("Gym towel", None, "022"),
]


@pytest.mark.parametrize("desc,supplier,expected", CASES)
def test_classification(desc, supplier, expected):
    r = m.predict(desc, supplier_name=supplier)
    assert r["code"] == expected, f"{desc!r} @ {supplier!r} -> {r['code']} ({r['source']}: {r['reason']})"
    assert 0 <= r["confidence"] <= 99
    assert "alternatives" in r and "source" in r


def test_scenario_codes_never_predicted_from_text():
    for text in ["Self-billed invoice", "Consolidated e-Invoice August", "Petroleum operations", "Foreign income",
                 "Goods on consignment", "Importation of services"]:
        assert m.predict(text)["code"] not in SCENARIO_CODES


def test_document_hint_for_self_billed():
    r = m.predict("Commission payment", context={"is_self_billed": True})
    assert r.get("document_code_hint", {}).get("code") == "036"


def test_normalise_expands_receipt_abbreviations():
    assert normalise("SVC CHRG 10%") == "service charge 10%"
    assert "handphone" not in normalise("HP PAVILION 15")     # brand must not be expanded
    assert normalise("CAT FOOD 1.5KG") == "cat food"


def test_negative_guard_blocks_rule():
    assert rule_match(normalise("Exercise book A4")) is None
    assert rule_match(normalise("Laptop bag")) is None
    assert rule_match(normalise("Dental floss")) is None
