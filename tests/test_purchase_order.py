"""
A4 purchase order (receipt_08 layout).  Run:  python -m pytest -q tests/test_purchase_order.py

The issuer's letterhead is the BUYER; the seller is named under a SUPPLIER
heading; "PO No" is the document number; the date is US style; amounts are in
dollars; and the table has an ITEM CODE column but no No. column. Names are
fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import _parse_date, extract_all, extract_currency  # noqa: E402
from tests.helpers import build, right  # noqa: E402


def po():
    r = build([
        [("NORTHWIND", 40), ("Purchase Order", 460)],
        [("Boston Office", 40), ("PO No: PO00495", 460)],
        [("1 Post Street, Suite 300", 40), ("04/26/2017", 460)],
        [("Boston MA, 02109", 40), ("PO Status Closed", 460)],
        [("USA", 40)],
        [("SUPPLIER", 40), ("DELIVERY ADDRESS", 460)],
        [("Contoso Traders", 40), ("Boston Office", 460)],
        [("70 Bowman St.", 40), ("1 Post Street, Suite 300", 460)],
        [("Phone No: 800-123-4567", 40), ("Attn: Patrick", 460)],
        [("DELIVERY DATE", 40), ("REQUESTED BY", 300)],
        [("04/28/2017", 40), ("Patrick Smith", 300)],
        [("ITEM NAME", 40), ("ITEM CODE", 330), ("QTY", 470), ("PRICE", 570), ("TOTAL", 700)],
        [("Instant Coffee 200g", 40), ("QD2-00350", 330), ("1.00", 470), right("34.99", 620), right("34.99", 760)],
        [("3 Tier Letter Tray", 40), ("QD2-1523055", 330), ("3.00", 470), right("23.89", 620), right("71.67", 760)],
        [("Copier Paper A4", 40), ("QD2-9537", 330), ("5.00", 470), right("3.59", 620), right("17.95", 760)],
        [("ORDER TOTAL", 500), right("$124.61", 760)],
    ], page_width=800)
    for w in r.words:                       # a letterhead is printed large
        if w.text in ("NORTHWIND", "Purchase", "Order"):
            w.h = 28
    return r


def test_purchase_order_header():
    f = extract_all(po())["fields"]
    assert f["supplier_name"]["value"] == "Contoso Traders"       # under SUPPLIER, not the title
    assert f["buyer_name"]["value"] == "NORTHWIND"                # the issuer's letterhead
    assert f["invoice_number"]["value"] == "PO00495"              # not the phone number
    assert f["issue_date"]["value"] == "2017-04-26"               # not the delivery date
    assert f["currency"]["value"] == "USD" and f["currency"]["confidence"] < 75   # bare $: reviewed
    assert f["supplier_phone"]["value"] == "+18001234567"
    assert f["total_payable"]["value"] == "124.61"


def test_item_code_column_and_a_leading_number_in_the_name():
    items = extract_all(po())["items"]
    assert [i["description"] for i in items] == ["Instant Coffee 200g", "3 Tier Letter Tray", "Copier Paper A4"]
    assert [i["item_code"] for i in items] == ["QD2-00350", "QD2-1523055", "QD2-9537"]
    assert [i["quantity"] for i in items] == [1, 3, 5]


def test_us_dates_only_when_day_first_is_impossible():
    fmts = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"]
    assert _parse_date("04/26/2017", fmts) == "2017-04-26"        # no month 26: read as US
    assert _parse_date("04/05/2017", fmts) == "2017-05-04"        # ambiguous: Malaysian day-first wins
    assert _parse_date("26/04/2017", fmts) == "2017-04-26"


def test_currency_symbols():
    def cur(text):
        return extract_currency(build([text, [("TOTAL", 40), right("10.00", 760)]])).value
    assert cur("TOTAL RM 10.00") == "MYR"
    assert cur("Amount S$10.00") == "SGD"
    assert cur("Amount €10.00") == "EUR"
    assert cur("Amount $10.00") == "USD"
    assert cur("Kedai Maju") == "MYR"                              # nothing printed: the default
