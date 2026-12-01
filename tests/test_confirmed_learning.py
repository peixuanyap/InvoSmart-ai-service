"""
A value the user CONFIRMS without pointing at it (often one the LLM read
correctly) must teach the layout just like a corrected one, so the next
document of that layout is read right even with the LLM switched off.
Run:  python -m pytest -q tests/test_confirmed_learning.py
Names and numbers are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import annotate, learning, memory  # noqa: E402
from app.extract import extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402
from tests.test_layout_learning import FIRST, SECOND, form  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_store(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("KIE_OWN_DIR", str(tmp_path / "own"))
    memory._store = memory.LearningStore(tmp_path / "learning.json", tmp_path / "corrections.jsonl")
    yield
    memory._store = None


def tax_invoice(customer: str, street: str, town: str, number: str, total: str):
    """A seller's tax invoice: the customer block under "BILL TO:", its first
    address line ending in punctuation ("No. 7, Jalan …,")."""
    return build([
        [("SYARIKAT CONTOH CAHAYA SDN. BHD.", 40), ("TAX INVOICE", 560)],
        [("No. 18, Jalan Industri 1/3, 47600 Subang Jaya", 40)],
        [("TIN: C24681357900", 40)],
        [("BILL TO:", 40), ("Invoice No", 520), (": " + number, 620)],
        [(customer, 40), ("Date", 520), (": 14/03/2025", 620)],
        [(street, 40)],
        [(town, 40)],
        [("Description", 40), ("Qty", 420), ("Amount (RM)", 640)],
        [("Installation Service", 40), ("1", 430), right(total, 760)],
        [("Total Payable (RM)", 420), right(total, 760)],
    ], page_width=800)


# ── the matcher behind the review boxes and the learner ─────────────────────
def test_words_ending_in_punctuation_still_match():
    line = build([[("No. 7, Jalan Bunga Raya 2,", 40)]]).lines[0]
    assert annotate._find_span(line.words, "No. 7")             # was missed: "NO||7"
    assert annotate._find_span(line.words, "Jalan Bunga Raya 2")


def test_an_address_over_two_lines_is_boxed():
    r = build([[("No. 7, Jalan Bunga Raya 2,", 40)], [("41200 Klang, Selangor", 40)]])
    boxes = annotate._locate_block(r, "No. 7, Jalan Bunga Raya 2, 41200 Klang, Selangor", set())
    assert boxes and len(boxes) == 4                              # one box per part, in order


# ── learning from a confirmation, without pointing ─────────────────────────
def test_a_confirmed_address_teaches_the_layout():
    first = extract_all(tax_invoice("KEDAI ELEKTRIK SERI MURNI SDN. BHD.", "No. 7, Jalan Bunga Raya 2,",
                                    "41200 Klang, Selangor", "INV-2025-0412", "800.00"), keep_snapshot=True)
    snap = learning.load_snapshot(first["extraction_id"])
    final = {"supplier_name": "SYARIKAT CONTOH CAHAYA SDN. BHD.", "tin": "C24681357900",
             "buyer_name": "KEDAI ELEKTRIK SERI MURNI SDN. BHD.",
             "buyer_address": "No. 7, Jalan Bunga Raya 2, 41200 Klang, Selangor"}
    learned = learning.learn(snap, final, final["supplier_name"], marks={})     # nothing pointed at
    fields = {f["field"]: f for f in learned["fields"]}
    assert "buyer_address" in fields and not fields["buyer_address"]["pointed"]

    nxt = extract_all(tax_invoice("PERNIAGAAN MAJU JAYA", "Lot 3, Jln. Kenari 5,", "47100 Puchong, Selangor",
                                  "INV-2025-0413", "450.00"))
    assert nxt["fields"]["buyer_address"]["value"].startswith("Lot 3, Jln. Kenari 5")
    assert "template" in nxt["fields"]["buyer_address"]["source"]


def test_values_the_llm_got_right_and_the_user_confirmed_beat_the_rules_next_time():
    # The rules misread this layout (see test_layout_learning). The LLM read it
    # right; the user changed nothing and pointed at nothing.
    first = extract_all(form(**FIRST), keep_snapshot=True)
    assert first["fields"]["invoice_number"]["value"] != "77310"
    snap = learning.load_snapshot(first["extraction_id"])
    final = {"supplier_name": "Contoso Traders", "invoice_number": "77310", "issue_date": "2025-01-03",
             "total_payable": "33.00", "buyer_name": "NORTHWIND"}
    learning.learn(snap, final, "Contoso Traders", marks={})

    nxt = extract_all(form(**SECOND))                             # LLM off
    assert nxt["fields"]["supplier_name"]["value"] == "Fabrikam Goods"
    assert nxt["fields"]["invoice_number"]["value"] == "77455"


# ── reading a learned layout back ───────────────────────────────────────────
def test_a_label_glued_to_its_value_is_cut_off_again():
    assert learning._glued_lead("INVOICE//INV071124", "invoice_number", "INV071124") == "INVOICE//"
    assert learning._glued_lead("Tel:603-62522348", "supplier_phone", "60362522348") == "Tel:"
    assert learning._glued_lead("No.:W10-2408-32000022", "sst", "W10-2408-32000022") == "No.:"
    assert learning._glued_lead("07/11/2024", "issue_date", "2024-11-07") == ""     # a date is not a label
    assert learning._glued_lead("INV071124", "invoice_number", "INV071124") == ""


def glued(number: str):
    return build([
        [("INVOICE//" + number, 40), ("Email 2@example.com", 520)],
        [("ABSS tower", 40)],
        [("CUSTOMER", 40)],
        [("KL", 40)],
        [("Item", 40), ("Qty", 420), ("Total (RM)", 640)],
        [("Training", 40), ("1", 430), right("100.00", 760)],
        [("GRAND TOTAL", 420), right("100.00", 760)],
    ], page_width=800)


def test_a_glued_number_is_read_back_without_its_label():
    first = extract_all(glued("INV071124"), keep_snapshot=True)
    snap = learning.load_snapshot(first["extraction_id"])
    learning.learn(snap, {"invoice_number": "INV071124", "supplier_name": "ABSS tower"}, "ABSS tower", marks={})
    nxt = extract_all(glued("INV071199"))
    assert nxt["fields"]["invoice_number"]["value"] == "INV071199"


def test_the_rules_address_block_is_kept_when_it_starts_on_the_learned_line():
    first = extract_all(tax_invoice("KEDAI ELEKTRIK SERI MURNI SDN. BHD.", "No. 7, Jalan Bunga Raya 2,",
                                    "41200 Klang, Selangor", "INV-2025-0412", "800.00"), keep_snapshot=True)
    snap = learning.load_snapshot(first["extraction_id"])
    # learned from a two-line address …
    # (Continue confirms every field together, the name too: so the name is
    # known to change and the fixed "BILL TO:" heading becomes the anchor.)
    learning.learn(snap, {"supplier_name": "SYARIKAT CONTOH CAHAYA SDN. BHD.", "tin": "C24681357900",
                          "buyer_name": "KEDAI ELEKTRIK SERI MURNI SDN. BHD.",
                          "buyer_address": "No. 7, Jalan Bunga Raya 2, 41200 Klang, Selangor"},
                   "SYARIKAT CONTOH CAHAYA SDN. BHD.", marks={})
    # … the next customer's address runs over three lines: the whole block is kept
    r = build([
        [("SYARIKAT CONTOH CAHAYA SDN. BHD.", 40), ("TAX INVOICE", 560)],
        [("No. 18, Jalan Industri 1/3, 47600 Subang Jaya", 40)],
        [("TIN: C24681357900", 40)],
        [("BILL TO:", 40), ("Invoice No", 520), (": INV-2025-0414", 620)],
        [("PERNIAGAAN MAJU JAYA", 40), ("Date", 520), (": 15/03/2025", 620)],
        [("Lot 3, Jln. Kenari 5,", 40)],
        [("Bandar Puchong Jaya,", 40)],
        [("47100 Puchong, Selangor", 40)],
        [("Description", 40), ("Qty", 420), ("Amount (RM)", 640)],
        [("Installation Service", 40), ("1", 430), right("300.00", 760)],
        [("Total Payable (RM)", 420), right("300.00", 760)],
    ], page_width=800)
    v = extract_all(r)["fields"]["buyer_address"]
    assert "47100 Puchong" in v["value"] and "template" in v["source"]


def test_an_old_company_number_without_its_hyphen_is_accepted():
    from app.extract import _model_value
    assert _model_value("registration_no", "289892V") == "289892V"
    assert _model_value("registration_no", "289892-V") == "289892-V"
    assert _model_value("registration_no", "Watsons") is None
