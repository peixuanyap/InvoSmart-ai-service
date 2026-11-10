"""
Bold and large text (app/emphasis.py).  Run:  python -m pytest -q tests/test_emphasis.py

Emphasis is a tie-break, never the decider: these tests pin down both what it
changes (a quiet later total no longer replaces a loud one; a bold trading
name beats a regular tagline) and what it must not change (a bold logo never
beats the legal name; a stronger label still wins; a photo is never measured).
Suppliers and numbers are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import emphasis  # noqa: E402
from app.extract import extract_all  # noqa: E402
from app.ocr import Word  # noqa: E402
from tests.helpers import build, right  # noqa: E402


def _emphasise(result, line_text: str, weight: float | None = 1.3, height: int | None = None,
               value_only: bool = False):
    """Mark the words of the line containing `line_text` as bold and/or taller."""
    line = next(l for l in result.lines if line_text in l.text)
    for w in line.words:
        if value_only and not any(c.isdigit() for c in w.text):
            continue
        if weight is not None:
            w.weight = weight
        if height is not None:
            w.h = height
    return result


def _all_regular(result):
    for w in result.words:
        w.weight = 1.0
    result.weight_source = "image_stroke"
    return result


# ── measuring ───────────────────────────────────────────────────────────────
def test_pdf_font_flags_and_names_say_bold():
    assert emphasis.pdf_span_is_bold({"flags": 16, "font": "Helvetica"})
    assert emphasis.pdf_span_is_bold({"flags": 0, "font": "Inter-SemiBold"})
    assert emphasis.pdf_span_is_bold({"flags": 4, "font": "ArialMT,Bold"})
    assert not emphasis.pdf_span_is_bold({"flags": 4, "font": "Inter-Regular"})


def _rendered_page(rows):
    """A clean white 'screenshot' with text drawn regular (thickness 1) or bold (3)."""
    img = np.full((40 * len(rows) + 40, 700, 3), 255, np.uint8)
    words = []
    for i, (text, thick) in enumerate(rows):
        x, y = 20, 40 + 40 * i
        for tok in text.split():
            (tw, th), base = cv2.getTextSize(tok, cv2.FONT_HERSHEY_SIMPLEX, 0.8, thick)
            cv2.putText(img, tok, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), thick, cv2.LINE_AA)
            words.append(Word(tok, 99.0, x - 2, y - th - 4, tw + 4, th + base + 8))
            x += tw + 18
    return img, words


def test_stroke_width_separates_bold_from_regular_on_a_screenshot():
    rows = [("KEDAI MAJU SDN BHD", 3), ("No 12 Jalan Contoh Petaling Jaya", 1),
            ("Tel 03 1234 5678 email shop", 1), ("Cashier Siti Counter One", 1),
            ("TOTAL 45.50", 3), ("Cash 50.00 Change 4.50", 1)]
    img, words = _rendered_page(rows)
    assert emphasis.measure_image(img, words) is True
    bold = [w.weight for w in words if w.text in ("KEDAI", "MAJU", "SDN", "BHD", "TOTAL", "45.50")]
    regular = [w.weight for w in words if w.text in ("Jalan", "Contoh", "Cashier", "Counter", "Cash", "Change")]
    assert min(bold) >= emphasis.BOLD_AT
    assert max(regular) < emphasis.BOLD_AT


def test_a_photo_is_never_measured():
    rng = np.random.default_rng(0)
    img, words = _rendered_page([("KEDAI MAJU SDN BHD", 3)] + [("regular words on a row", 1)] * 6)
    photo = np.clip(img.astype(int) + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)  # sensor noise
    assert emphasis.measure_image(photo, words) is False
    assert all(w.weight is None for w in words)


# ── supplier name ───────────────────────────────────────────────────────────
def _shop_header():
    return build([
        "PENGEDAR SAH BARANG KEMAS",
        "EMAS SINAR JAYA",
        "No 12 Jalan Contoh, 47300 Petaling Jaya",
        "Tel: 03-1234 5678",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("RANTAI EMAS", 40), ("1", 430), right("45.50", 620), right("45.50", 760)],
        [("TOTAL", 40), right("45.50", 760)],
    ], page_width=800)


def test_a_bold_trading_name_beats_a_regular_tagline():
    r = _all_regular(_shop_header())
    before = extract_all(r)["fields"]["supplier_name"]["value"]
    r = _emphasise(_all_regular(_shop_header()), "EMAS SINAR JAYA")
    after = extract_all(r)
    assert before == "PENGEDAR SAH BARANG KEMAS"          # rules alone take the top line
    assert after["fields"]["supplier_name"]["value"] == "EMAS SINAR JAYA"
    assert after["emphasis"]["supplier_name_bold"] is True


def test_a_bold_logo_never_beats_the_legal_name():
    r = _all_regular(build([
        "sinarjaya",
        "Sinar Jaya Runcit Sdn Bhd",
        "No 12 Jalan Contoh, 47300 Petaling Jaya",
        [("TOTAL", 40), right("45.50", 760)],
    ], page_width=800))
    _emphasise(r, "sinarjaya", weight=1.8)
    assert extract_all(r)["fields"]["supplier_name"]["value"] == "Sinar Jaya Runcit Sdn Bhd"


def test_without_measurement_nothing_changes():
    r = _shop_header()                                     # weight None everywhere, as on a photo
    p = extract_all(r)
    assert p["fields"]["supplier_name"]["value"] == "PENGEDAR SAH BARANG KEMAS"
    assert p["emphasis"]["measured_by"] == "none" and p["emphasis"]["supplier_name_bold"] is None


# ── total payable ───────────────────────────────────────────────────────────
def _with_points_panel():
    return build([
        "KEDAI MAJU RUNCIT SDN BHD",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("BERAS 5KG", 40), ("1", 430), right("30.00", 620), right("30.00", 760)],
        [("MINYAK 2KG", 40), ("1", 430), right("15.50", 620), right("15.50", 760)],
        [("TOTAL", 40), right("45.50", 760)],
        [("Total Points Earned", 40), right("125.00", 760)],
    ], page_width=800)


def test_a_quiet_later_total_does_not_replace_a_loud_one():
    plain = extract_all(_all_regular(_with_points_panel()))
    loud = _all_regular(_with_points_panel())
    _emphasise(loud, "TOTAL 45.50", weight=1.3, height=26)
    p = extract_all(loud)
    assert p["fields"]["total_payable"]["value"] == "45.50"
    assert all(c["ok"] for c in p["checks"])
    assert p["emphasis"]["total_payable_emphasis"] >= emphasis.BOLD_AT
    # On their own the rules take the LAST total line: the points balance.
    assert plain["fields"]["total_payable"]["value"] == "125.00"


def test_a_stronger_label_still_beats_a_louder_amount():
    r = _all_regular(build([
        "KEDAI MAJU RUNCIT SDN BHD",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("BERAS 5KG", 40), ("1", 430), right("50.00", 620), right("50.00", 760)],
        [("TOTAL", 40), right("50.00", 760)],
        [("Member Discount", 40), right("-5.00", 760)],
        [("Amount Due", 40), right("45.00", 760)],
    ], page_width=800))
    _emphasise(r, "TOTAL 50.00", weight=1.4, height=26)
    assert extract_all(r)["fields"]["total_payable"]["value"] == "45.00"


def test_regrouping_columns_keeps_the_measurement():
    from app.extract import prepare_result
    r = _all_regular(_shop_header())
    assert prepare_result(r).weight_source == "image_stroke"


def test_supplier_beside_a_bill_to_column_is_still_found():
    """A PDF invoice prints the seller top left and "Bill to" top right. After
    the columns are regrouped, "Bill to" can come first in reading order; the
    seller's block in the other column must stay a candidate. (Found while
    checking bold on a real PDF, where the supplier came back empty.)"""
    r = build([
        "Invoice",
        "Invoice number AB12-0006",
        [("Example Software, PBC", 40), ("Bill to", 460)],
        [("548 Contoh Street", 40), ("Kedai Pelanggan Sdn Bhd", 460)],
        [("San Francisco, CA 94104", 40), ("4, Jalan Contoh", 460)],
        [("United States", 40), ("52000 Kuala Lumpur", 460)],
        [("Description", 40), ("Qty", 420), ("Amount", 700)],
        [("Pro plan", 40), ("1", 430), right("20.00", 760)],
        [("Amount due", 40), right("20.00", 760)],
    ], page_width=800)
    for w in r.words:
        w.weight = emphasis.PDF_BOLD_WEIGHT if w.text in ("Example", "Software,", "PBC", "Bill", "to") else 1.0
    r.weight_source = "pdf_font"
    p = extract_all(r)
    assert p["fields"]["supplier_name"]["value"] == "Example Software, PBC"
    assert p["emphasis"]["supplier_name_bold"] is True
