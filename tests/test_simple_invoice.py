"""
A plain template invoice (the kind made in Canva or Word): a logo instead of a
printed company name, a "Billed to:" heading with the customer under it, whole
dollar amounts with no cents ("$80"), and the seller's bank details at the
bottom. Names and numbers are the template's placeholder text.

    python -m pytest -q tests/test_simple_invoice.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import extract_all  # noqa: E402
from app.items import money_value  # noqa: E402
from tests.helpers import build, right  # noqa: E402


def invoice(bottom: bool = True, sign: str = "$"):
    m = lambda n: f"{sign}{n}"
    lines = [
        [("J/S", 90), ("Invoice", 660)],
        [("Billed to:", 93), ("Invoice No. 12345", 718)],
        [("Estelle Darcy", 91), ("30 July 2025", 772)],
        [("+123-456-7890", 94)],
        [("123 Anywhere St., Any City, ST 12345", 94)],
        [("Item", 90), ("Quantity", 460), ("Unit Price", 600), ("Total", 805)],
        [("White Basic Tank Top", 90), ("2", 465), (m("80"), 598), right(m("160"), 860)],
        [("Denim Jacket", 90), ("1", 465), (m("320"), 598), right(m("320"), 860)],
        [("Bamboo Underwear", 90), ("3", 465), (m("50"), 598), right(m("150"), 860)],
        [("Striped Pants", 90), ("1", 465), (m("240"), 598), right(m("240"), 860)],
        [("Subtotal", 600), right(m("870"), 860)],
        [("Tax (10%)", 600), right(m("87"), 860)],
    ]
    if bottom:
        lines += [
            [("Total", 600), right(m("957"), 860)],
            [("Thank you!", 95)],
            [("PAYMENT INFORMATION", 95)],
            [("Briard Bank", 95)],
            [("Account Name: Samira Hadid", 95)],
            [("Account No.: 123-456-7890", 95), ("Samira Hadid", 700)],
            [("Pay by: 5 July 2025", 95), ("123 Anywhere St., Any City", 620)],
        ]
    return build(lines, page_width=990)


def _v(p, k):
    return p["fields"][k]["value"]


def test_whole_amounts_need_a_currency_sign():
    assert money_value("$80")[0] == 80.0
    assert money_value("RM1,250")[0] == 1250.0
    assert money_value("(RM5)")[1] is True
    assert money_value("80") is None              # a bare number may be a quantity or a code
    assert money_value("12.50")[0] == 12.5        # the usual form is unchanged


def test_items_and_totals_in_whole_dollars():
    p = extract_all(invoice())
    got = [(i["description"], i["quantity"], i["unit_price"], i["total_excluding_tax"]) for i in p["items"]]
    assert got == [("White Basic Tank Top", 2, 80.0, 160.0), ("Denim Jacket", 1, 320.0, 320.0),
                   ("Bamboo Underwear", 3, 50.0, 150.0), ("Striped Pants", 1, 240.0, 240.0)]
    assert float(_v(p, "subtotal")) == 870.0
    assert float(_v(p, "total_tax_amount")) == 87.0
    assert float(_v(p, "total_payable")) == 957.0
    assert p["fields"]["total_payable"]["source"] == "printed"


def test_billed_to_heading_is_the_buyer_never_the_supplier():
    p = extract_all(invoice(bottom=False))
    assert _v(p, "buyer_name") == "Estelle Darcy"
    assert _v(p, "supplier_name") in (None, "")   # only a logo at the top: nothing to read, not "Billed to"


def test_seller_is_the_bank_account_holder_when_no_name_is_printed_on_top():
    p = extract_all(invoice())
    assert _v(p, "supplier_name") == "Samira Hadid"
    assert p["fields"]["supplier_name"]["confidence"] < 75     # a guess from evidence: shown for review


def test_pay_by_date_is_not_a_payment_mode():
    p = extract_all(invoice())
    assert _v(p, "payment_mode") == "03"          # bank details to pay into: a bank transfer
    assert _v(p, "issue_date") == "2025-07-30"    # the invoice date, not the "Pay by" date


def test_overlay_boxes_every_value_read_from_the_page():
    """The picture boxes whole-dollar amounts ("$957" for 957.00), a long date
    ("30 July 2025"), the "$" of USD and the bank details behind payment mode 03."""
    from app.annotate import plan
    from app.extract import prepare_result
    r = prepare_result(invoice())                 # as make_annotated_overlay does
    p = extract_all(r, already_prepared=True)
    placed = plan(r, p)
    assert placed["missing"] == []
    for k in ("total_payable", "subtotal", "total_tax_amount", "issue_date", "currency", "payment_mode"):
        assert k in placed["fields"], k
    words = {(w.x, w.y): w.text for w in r.words}
    x0, y0 = placed["fields"]["total_payable"][:2]
    assert words.get((x0, y0)) == "$957"


@pytest.mark.parametrize("sign,code", [("$", "USD"), ("€", "EUR"), ("£", "GBP"), ("¥", "JPY"),
                                       ("₹", "INR"), ("S$", "SGD"), ("RM", "MYR"), ("฿", "THB")])
def test_any_currency(sign, code):
    """The same invoice printed in another currency reads the same way."""
    from app.annotate import plan
    from app.extract import prepare_result
    r = prepare_result(invoice(sign=sign))
    p = extract_all(r, already_prepared=True)
    assert _v(p, "currency") == code
    assert [i["total_excluding_tax"] for i in p["items"]] == [160.0, 320.0, 150.0, 240.0]
    assert (float(_v(p, "subtotal")), float(_v(p, "total_tax_amount")), float(_v(p, "total_payable"))) \
        == (870.0, 87.0, 957.0)
    placed = plan(r, p)
    assert placed["missing"] == [] and "currency" in placed["fields"]


def test_a_row_where_ocr_dropped_the_currency_sign():
    """OCR missed the "₹" on one row: "Denim Jacket 1 320 320". Its numbers stand
    in the signed price and amount columns, so they are still the amounts; the
    quantity "1" (a column with no sign) stays a quantity."""
    r = build([
        [("Item", 90), ("Quantity", 460), ("Unit Price", 600), ("Total", 805)],
        [("White Basic Tank Top", 90), ("2", 465), ("₹80", 598), right("₹160", 860)],
        [("Denim Jacket", 90), ("1", 465), ("320", 598), right("320", 860)],
        [("Bamboo Underwear", 90), ("3", 465), ("₹50", 598), right("₹150", 860)],
        [("Subtotal", 600), right("₹630", 860)],
    ], page_width=990)
    p = extract_all(r)
    assert [(i["quantity"], i["unit_price"], i["total_excluding_tax"]) for i in p["items"]] == \
        [(2, 80.0, 160.0), (1, 320.0, 320.0), (3, 50.0, 150.0)]
    assert _v(p, "currency") == "INR"


# ── the buyer's phone ─────────────────────────────────────────────────────
def test_phone_under_billed_to_is_the_buyers():
    """The number under "Billed to:" is the customer's (LHDN asks for the
    buyer's contact number), read the first time, as printed; it is never the
    supplier's phone."""
    p = extract_all(invoice())
    assert _v(p, "buyer_phone") == "+123-456-7890"
    assert p["fields"]["buyer_phone"]["source"] == "anchor"
    assert _v(p, "supplier_phone") is None


def test_malaysian_bill_to_block_with_a_tel_label():
    r = build([
        "KEDAI MAJU SDN BHD",
        "Tel: 03-7712 3456",
        [("Bill To:", 40), ("Invoice No: INV-77", 470)],
        [("Syarikat Pelanggan Sdn Bhd", 40)],
        [("Tel: 012-345 6789", 40)],
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
        [("TOTAL", 40), right("5.00", 760)],
    ], page_width=800)
    p = extract_all(r)
    assert _v(p, "supplier_phone") == "0377123456"        # the shop's, above the buyer block
    assert _v(p, "buyer_phone") == "0123456789"           # the customer's, inside it
    assert p["fields"]["buyer_phone"]["confidence"] >= 80  # labelled "Tel:"


def test_no_buyer_block_no_buyer_phone():
    r = build(["KEDAI MAJU SDN BHD", "Tel: 03-7712 3456",
               [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
               [("TOTAL", 40), right("5.00", 760)]], page_width=800)
    p = extract_all(r)
    assert _v(p, "buyer_phone") is None and _v(p, "supplier_phone") == "0377123456"
