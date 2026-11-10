"""
Where the overlay claims each value came from.  Run:  python -m pytest -q tests/test_overlay.py

A box drawn around the wrong number is a false statement about provenance —
"this total was read here" — so placement is asserted directly through plan(),
without rendering or looking at an image.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.annotate import _aligned, _find_span, _marked, plan  # noqa: E402
from app.extract import extract_all, prepare_result  # noqa: E402
from tests.helpers import build, build_lines  # noqa: E402
from tests.test_items import _hyatt_rows  # noqa: E402


def _plan(result):
    r = prepare_result(result)
    p = extract_all(r, already_prepared=True)
    return r, p, plan(r, p)


def _line(r, box):
    """The printed line a box sits on."""
    for l in r.lines:
        if any(w.x <= box[0] <= w.right and l.top - 3 <= box[1] <= l.bottom for w in l.words):
            return l.text
    return None


def _on(r, pl, key):
    box = pl["fields"].get(key)
    return _line(r, box) if box else None


def _inside(r, pl, key):
    """The words a field's box encloses, in reading order."""
    x1, y1, x2, y2 = pl["fields"][key]
    return " ".join(w.text for w in sorted(r.words, key=lambda w: (w.y, w.x))
                    if w.x >= x1 - 1 and w.right <= x2 + 1 and w.y >= y1 - 1 and w.bottom <= y2 + 1)


# The line structure of a real RapidOCR run on a pharmacy receipt
# (people and card numbers replaced with fictional values).
PHARMACY = [
    "Caring Pharmacy Sdn Bhd",
    "199401011222 (296901-H)",
    "26 Jalan Batu Ambar, Off Jalan Ipoh, Taman Kok",
    "Tel:603-62522348",
    "CASH SALES",
    "1004-01-1233264",
    "Date : 25/08/2026 1:57:05 PM",
    "Cashier : C0850824",
    "Description Qty Unit Price Amt (RM)",
    "1 DESLY INTENSIVE HYDRATING AQUA GEL",
    "MOISTURISER 50ML",
    "3316202450015 1 189.00 189.00",
    "2 PROTECLITE SPF50 50ML",
    "745760411030 1 85.00 85.00",
    "3 CMDAHA/BHA ACNE CLEANSER 100G",
    "9555730902571 1 69.90 62.91",
    "Saving (6.99)",
    "4 CMD BHA ACNE SOLUTION 50G",
    "9555730902595 1 76.00 68.40",
    "Saving (7.60)",
    "5 CMD POSTBIOTIC CICA CLEANSER 100G",
    "9555730902731 1 53.80 43.04",
    "Saving (10.76)",
    "6 TRETINON 0.05% CREAM 20G",
    "9557892100253 1 25.60 25.60",
    "7 TIDACT GEL 20G",
    "9557892104435 1 21.80 21.80",
    "Total Item(s) 7",
    "Gross Total 495.75",
    "Rounding Adj. 0.00",
    "Nett Total 495.75",
    "Credit Card 411111XXXXXX1111 495.75",
    "TID:73000001",
    "Customer ID : (XXX) XXX - 1234",
    "Name : TAN AH KOW",
    "THANK YOU & PLEASE COME AGAIN!",
]


def test_totals_sharing_one_value_each_sit_on_their_own_label():
    """subtotal, total payable and paid amount are all 495.75 on this receipt."""
    r, p, pl = _plan(build_lines(PHARMACY))
    assert _on(r, pl, "subtotal").startswith("Gross Total")
    assert _on(r, pl, "total_payable").startswith("Nett Total")
    assert _on(r, pl, "paid_amount").startswith("Credit Card")
    assert _on(r, pl, "rounding_amount").startswith("Rounding Adj.")


def test_calculated_tax_borrows_nobody_elses_box():
    """No tax line is printed; total_tax_amount = 0.00 is calculated. It must not
    claim the 0.00 printed beside "Rounding Adj."."""
    r, p, pl = _plan(build_lines(PHARMACY))
    assert "total_tax_amount" not in pl["fields"]
    assert "total_tax_amount" in [k for k, _ in pl["not_read"]]


def test_code_fields_are_boxed_on_the_words_that_justify_them():
    r, p, pl = _plan(build_lines(PHARMACY))
    assert "(RM)" in _on(r, pl, "currency")
    assert _on(r, pl, "payment_mode").startswith("Credit Card")
    assert _on(r, pl, "item_count").startswith("Total Item(s)")
    assert _on(r, pl, "issue_time").startswith("Date")          # 13:57:05 printed as 1:57:05 PM
    assert _inside(r, pl, "issue_time").endswith("PM")
    assert _on(r, pl, "buyer_name") == "Name : TAN AH KOW"


def test_every_item_is_split_into_its_parts():
    r, p, pl = _plan(build_lines(PHARMACY))
    assert len(pl["items"]) == 7
    for it in pl["items"]:
        parts = it["parts"]
        assert parts["desc"] and parts["qty"] and parts["price"] and parts["amount"], it["item"]
        assert parts["barcode"], it["item"]
    with_discount = [it["item"]["line_number"] for it in pl["items"] if it["parts"]["discount"]]
    assert with_discount == [3, 4, 5]


def test_price_and_amount_resolve_left_and_right_when_equal():
    """"189.00 189.00": the left one is the unit price, the right one the amount."""
    r, p, pl = _plan(build_lines(PHARMACY))
    parts = pl["items"][0]["parts"]
    assert parts["price"][0][0] < parts["amount"][0][0]


def test_every_value_is_boxed_or_explained():
    """Nothing silently skipped: each value has a box, or a footer line saying
    it was calculated, or that it equals a value boxed elsewhere."""
    r, p, pl = _plan(build_lines(PHARMACY))
    assert pl["missing"] == []
    accounted = set(pl["fields"]) | {k for k, _ in pl["same"]} | {k for k, _ in pl["not_read"]}
    assert accounted == {k for k, _, _ in pl["entries"]}


def test_a_total_is_never_read_from_inside_an_item():
    """AEON prints the receipt total as a discount base inside the item
    ("DISC 50% @ 119.50"). The total payable is the LAST total line."""
    from tests.test_items import right
    r, p, pl = _plan(build([
        "AEON CO. (M) BHD (126926-H)",
        "ST ID : W10-1808-32000514",
        [("1x 2373087239006", 40), right("239.00", 760)],
        "CROCODILE BB (MIROZA)",
        [("DISC 50% @ 119.50", 40), right("-119.50", 760)],
        [("Sub-total", 40), right("119.50", 760)],
        [("Total Sales INCL SVC TAX", 40), right("119.50", 760)],
        [("Total After Adj INCL SVC TAX", 40), right("119.50", 760)],
        [("Visa", 40), right("119.50", 760)],
        "25/09/2026 08:17 PM 1011 102 1020143",
    ], page_width=800))
    assert _on(r, pl, "total_payable").startswith("Total After Adj")
    assert _on(r, pl, "subtotal").startswith("Sub-total")
    assert _on(r, pl, "issue_time").startswith("25/09/2026")     # 20:17:00 printed as 08:17 PM
    assert _inside(r, pl, "issue_time") == "08:17 PM"            # the PM is what makes it 20:17


def test_item_count_shares_a_line_with_the_change():
    """AEON prints "Item Count 1   Change Amt 0.00": both values are boxed."""
    from tests.test_items import right
    r, p, pl = _plan(build([
        "AEON CO. (M) BHD (126926-H)",
        [("1x 2373087239006", 40), right("239.00", 760)],
        "CROCODILE BB (MIROZA)",
        [("Sub-total", 40), right("239.00", 760)],
        [("Total After Adj INCL SVC TAX", 40), right("239.00", 760)],
        [("Visa", 40), right("239.00", 760)],
        [("Item Count 1   Change Amt", 40), right("0.00", 760)],
    ], page_width=800))
    assert p["summary"]["item_count"] == 1
    assert _inside(r, pl, "item_count") == "1"
    assert _inside(r, pl, "change_amount") == "0.00"


def test_folio_tax_type_and_date_are_boxed_where_they_were_read():
    r, p, pl = _plan(build(_hyatt_rows(), page_width=1040))
    assert "8%" in _on(r, pl, "tax_type_code")                   # not the 6 % line at 0.00
    assert "316.00" in _on(r, pl, "total_tax_amount")
    box = pl["fields"]["issue_date"]
    line = next(l for l in r.lines if l.text.startswith("Date / Tarikh"))
    assert box[2] >= max(w.right for w in line.words if w.text == "26")   # "27 Sep 26", all of it


def test_digit_runs_must_match_whole():
    assert _aligned(_marked("RM1,158.60"), "115860")
    assert not _aligned(_marked("10.00"), "000")                 # 0.00 is not inside 10.00
    assert not _aligned(_marked("40990"), "4099")
    assert _aligned(_marked("(202501213322¢821012025"), "202501213322")   # OCR noise is a boundary


def test_a_complete_match_beats_a_partial_one():
    from app.ocr import Word
    words = [Word(t, 99, 10 + 40 * i, 10, 30, 12) for i, t in enumerate(["27", "Sep", "26"])]
    assert _find_span(words, "27SEP26") == (10, 10, 120, 22)
