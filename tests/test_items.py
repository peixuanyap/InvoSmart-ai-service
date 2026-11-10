"""
Layout coverage for the line-item / summary parser.  Run:  python -m pytest -q
Each test is a receipt shape seen on real Malaysian receipts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402

A, P, Q = 760, 620, 470   # right edges: amount col, price col, qty col


def _items(p):
    return {i["line_number"]: i for i in p["items"]}


def _ok(p, name):
    return next(c for c in p["checks"] if c["name"] == name)["ok"]


# ── 1. Single-line table with bill-level SST + rounding ──────────────────────
def test_single_line_items_bill_tax_rounding():
    r = build([
        "SYARIKAT MAJU JAYA SDN BHD",
        "TIN: C2345678901 SST: W10-1808-32000001",
        "TAX INVOICE",
        "Invoice No : INV-2026-0085",
        "Date : 15/08/2026",
        [("Description", 40), ("Qty", 440), ("Price", 560), ("Amount", 690)],
        [("Consultation Fee", 40), right("2", Q), right("350.00", P), right("700.00", A)],
        [("Dell Latitude Laptop", 40), right("1", Q), right("3200.00", P), right("3200.00", A)],
        [("Printing A4 Colour", 40), right("50", Q), right("0.80", P), right("40.00", A)],
        [("SUBTOTAL", 40), right("3940.00", A)],
        [("SST 6%", 40), right("236.40", A)],
        [("ROUNDING", 40), right("0.00", A)],
        [("TOTAL PAYABLE", 40), ("RM", 600), right("4176.40", A)],
        [("CASH", 40), right("4200.00", A)],
        [("CHANGE", 40), right("23.60", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 3
    assert it[1]["quantity"] == 2 and it[1]["unit_price"] == 350.0 and it[1]["total_excluding_tax"] == 700.0
    assert it[3]["quantity"] == 50 and it[3]["unit_price"] == 0.8
    s = p["summary"]
    assert s["subtotal"] == 3940.0 and s["total_tax_amount"] == 236.40 and s["total_payable"] == 4176.40
    assert _ok(p, "items_sum_equals_subtotal") and _ok(p, "excl_plus_tax_plus_rounding_equals_payable")
    # bill tax allocated to lines and sums back
    assert abs(sum(i["tax_amount"] for i in p["items"]) - 236.40) < 0.011
    assert it[1]["tax_amount"] == 42.0 and it[1]["tax_type_code"] == "02" and it[1]["tax_rate"] == 6.0
    assert p["fields"]["tin"]["value"] == "C2345678901"
    assert p["fields"]["invoice_number"]["value"] == "INV-2026-0085"
    assert p["fields"]["payment_mode"]["value"] == "01"


# ── 2. Two-line POS layout with numbered items and per-item "Saving" rows ────
def test_two_line_pos_layout_with_item_savings():
    r = build([
        "Caring Pharmacy Sdn Bhd",
        "199401011222 (296901-H)",
        "26 Jalan Batu Ambar, Off Jalan Ipoh, Taman Kok",
        "CASH SALES",
        "Date : 25/08/2026 1:57:05 PM",
        [("Description", 60), ("Qty", 430), ("Unit Price", 540), ("Amt (RM)", 680)],
        [("1", 30), ("DESLY INTENSIVE HYDRATING AQUA GEL", 60)],
        [("MOISTURISER 50ML", 60)],
        [("3316202450015", 60), right("1", Q), right("189.00", P), right("189.00", A)],
        [("2", 30), ("PROTECLITE SPF50 50ML", 60)],
        [("745760411030", 60), right("1", Q), right("85.00", P), right("85.00", A)],
        [("3", 30), ("CMD AHA/BHA ACNE CLEANSER 100G", 60)],
        [("9555730902571", 60), right("1", Q), right("69.90", P), right("62.91", A)],
        [("Saving", 440), right("(6.99)", P)],
        [("4", 30), ("TIDACT GEL 20G", 60)],
        [("9557892104435", 60), right("1", Q), right("21.80", P), right("21.80", A)],
        [("Total Item(s)", 60), ("4", 470)],
        [("Gross Total", 400), right("358.71", A)],
        [("Rounding Adj.", 400), right("0.00", A)],
        [("Nett Total", 40), right("358.71", A)],
        [("Credit Card 411111XXXXXX1111", 40), right("358.71", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 4
    assert it[1]["description"] == "DESLY INTENSIVE HYDRATING AQUA GEL MOISTURISER 50ML"
    assert it[1]["barcode"] == "3316202450015"
    assert it[3]["discount_amount"] == 6.99 and it[3]["total_excluding_tax"] == 62.91 and it[3]["subtotal"] == 69.90
    assert it[3]["amount_is_net"] is True
    assert p["summary"]["subtotal"] == 358.71 and p["summary"]["total_payable"] == 358.71
    assert p["summary"]["item_count"] == 4 and _ok(p, "item_count_matches")
    assert p["summary"]["total_tax_amount"] == 0.0
    assert all(i["tax_type_code"] == "06" for i in p["items"])
    assert p["fields"]["registration_no"]["value"] == "199401011222"
    assert p["fields"]["payment_mode"]["value"] == "04"
    assert p["fields"]["supplier_name"]["value"] == "Caring Pharmacy Sdn Bhd"


# ── 3. Per-item discount printed as GROSS amount then "Disc -x.xx" ───────────
def test_item_discount_gross_amount_then_discount_row():
    r = build([
        "KEDAI RUNCIT AH SENG",
        "Receipt No: 000123",
        [("Item", 40), ("Qty", 440), ("Price", 560), ("Amount", 690)],
        [("MILO 1KG", 40), right("2", Q), right("15.90", P), right("31.80", A)],
        [("Disc 10%", 60), right("-3.18", A)],
        [("GARDENIA BREAD", 40), right("1", Q), right("3.50", P), right("3.50", A)],
        [("Sub Total", 40), right("32.12", A)],
        [("Total", 40), right("32.12", A)],
        [("Cash", 40), right("50.00", A)],
        [("Change", 40), right("17.88", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 2
    assert it[1]["discount_amount"] == 3.18 and it[1]["discount_rate"] == 10.0
    assert it[1]["amount_is_net"] is False and it[1]["total_excluding_tax"] == 28.62
    assert _ok(p, "items_sum_equals_subtotal")
    assert p["summary"]["total_payable"] == 32.12


# ── 4. Bill-level discount + service charge + SST, tax lines as a block ──────
def test_bill_level_discount_service_charge_and_tax():
    r = build([
        "RESTORAN SELERA SDN BHD",
        "Table: 5   Pax: 2",
        [("Nasi Lemak Ayam", 40), right("2", Q), right("12.00", P), right("24.00", A)],
        [("Teh Tarik", 40), right("2", Q), right("3.50", P), right("7.00", A)],
        [("Subtotal", 40), right("31.00", A)],
        [("Discount 10%", 40), right("-3.10", A)],
        [("Service Charge 10%", 40), right("2.79", A)],
        [("Service Tax 6%", 40), right("1.84", A)],
        [("Rounding", 40), right("0.02", A)],
        [("TOTAL", 40), right("32.55", A)],
        [("TNG eWallet", 40), right("32.55", A)],
    ])
    p = extract_all(r)
    s = p["summary"]
    assert len(p["items"]) == 2
    assert s["subtotal"] == 31.0 and s["discount_amount"] == 3.10 and s["discount_rate"] == 10.0
    assert s["charge_amount"] == 2.79 and s["total_tax_amount"] == 1.84
    assert s["total_excluding_tax"] == 30.69 and s["total_payable"] == 32.55
    assert _ok(p, "excl_plus_tax_plus_rounding_equals_payable")
    assert s["tax_lines"][0]["type_code"] == "02"
    assert p["fields"]["payment_mode"]["value"] == "06"
    assert p["fields"]["tax_type_code"]["value"] == "02"


# ── 5. Per-item tax line inside the table + tax-code flags ───────────────────
def test_item_level_tax_rows_and_zero_rated_flags():
    r = build([
        "ABC HARDWARE TRADING",
        [("Description", 40), ("Qty", 440), ("Price", 560), ("Amount", 690)],
        [("Cement 50kg", 40), right("4", Q), right("20.00", P), right("80.00S", A)],
        [("SST 10%", 60), right("8.00", A)],
        [("Rice 10kg", 40), right("1", Q), right("30.00", P), right("30.00Z", A)],
        [("Total Excl. Tax", 40), right("110.00", A)],
        [("Total SST", 40), right("8.00", A)],
        [("Total Incl. Tax", 40), right("118.00", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert it[1]["tax_amount"] == 8.0 and it[1]["tax_rate"] == 10.0 and it[1]["tax_type_code"] == "01"
    assert it[2]["tax_amount"] == 0.0
    assert p["summary"]["total_tax_amount"] == 8.0 and p["summary"]["total_payable"] == 118.0
    assert _ok(p, "excl_plus_tax_plus_rounding_equals_payable")


# ── 6. Tax-inclusive pricing: split lines into net + tax ─────────────────────
def test_tax_inclusive_receipt_is_split():
    r = build([
        "KOPITIAM UNCLE LIM",
        [("Kopi O", 40), right("1", Q), right("2.12", P), right("2.12", A)],
        [("Roti Bakar", 40), right("1", Q), right("3.18", P), right("3.18", A)],
        [("Total (Inclusive of 6% SST)", 40), right("5.30", A)],
        [("SST 6%", 40), right("0.30", A)],
        [("Cash", 40), right("10.00", A)],
    ])
    p = extract_all(r)
    s = p["summary"]
    assert s["tax_inclusive"] is True
    assert abs(sum(i["total_excluding_tax"] for i in p["items"]) - 5.0) < 0.011
    assert abs(sum(i["tax_amount"] for i in p["items"]) - 0.30) < 0.011
    assert s["total_payable"] == 5.30 and abs(s["total_excluding_tax"] - 5.0) < 0.011


# ── 7. "2 x 3.50" quantity notation and price-before-qty layout ──────────────
def test_qty_x_price_notation():
    r = build([
        "WARUNG MAKAN",
        [("Nasi Goreng Kampung", 40)],
        [("2 x 8.50", 60), right("17.00", A)],
        [("Air Limau Ais", 40), ("3.50 @ 2", 300), right("7.00", A)],
        [("Total", 40), right("24.00", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert it[1]["quantity"] == 2 and it[1]["unit_price"] == 8.5 and it[1]["total_excluding_tax"] == 17.0
    assert it[2]["quantity"] == 2 and it[2]["unit_price"] == 3.5
    assert p["summary"]["total_payable"] == 24.0 and p["summary"]["subtotal"] == 24.0


# ── 8. Missing-decimal OCR error repaired only when the receipt then adds up ─
def test_repair_amount_from_qty_price_when_subtotal_disagrees():
    r = build([
        "MY MART",
        [("Item", 40), ("Qty", 440), ("Price", 560), ("Amount", 690)],
        [("Coke 1.5L", 40), right("3", Q), right("3.20", P), right("9.60", A)],
        [("Chips", 40), right("1", Q), right("4.90", P), right("49.00", A)],   # misread 4.90 -> 49.00
        [("Subtotal", 40), right("14.50", A)],
        [("Total", 40), right("14.50", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert it[2]["total_excluding_tax"] == 4.90
    assert "amount_repaired_from_qty_x_price" in it[2]["flags"]
    assert it[2]["confidence"] <= 75


# ── 9. Text that CONTAINS a keyword must not be mistaken for a summary row ───
def test_product_names_containing_total_or_free_are_items():
    r = build([
        "GUARDIAN",
        [("TOTAL CARE SHAMPOO 400ML", 40), right("1", Q), right("18.90", P), right("18.90", A)],
        [("SUGAR FREE GUM", 40), right("2", Q), right("2.50", P), right("5.00", A)],
        [("Total", 40), right("23.90", A)],
    ])
    p = extract_all(r)
    assert len(p["items"]) == 2
    assert p["summary"]["total_payable"] == 23.90 and p["summary"]["subtotal"] == 23.90


# ── 10. Unexplained gap is reported, never turned into a fake tax figure ─────
def test_gap_without_tax_evidence_is_flagged_not_invented():
    r = build([
        "SOME SHOP",
        [("Pen", 40), right("1", Q), right("2.00", P), right("2.00", A)],
        [("Total", 40), right("12.00", A)],          # a line was lost
    ])
    p = extract_all(r)
    assert p["summary"]["total_tax_amount"] in (None, 0.0) or p["summary"]["sources"].get("total_tax_amount") != "derived"
    assert any(c["name"] == "unexplained_gap" and not c["ok"] for c in p["checks"])


# ── 11. Watsons-style: product codes, unlabelled promo rows, (QTY n) subtotal ─
def test_pos_receipt_with_codes_and_unlabelled_promo_discounts():
    r = build([
        "Watson's Personal Care Stores Sdn Bhd",
        "Company Reg No. :289892V",
        "SST Reg No. :W10-2408-32000022",
        "Laman Rimbunan, Kepong (LARK)",
        [("88084 L/BOY B/WSH MOISTU", 40), right("22.90", A)],
        [("1004565L/BOY B/WSH LAVEND", 40), right("22.90", A)],
        [("2ND @ RM0.10", 70), right("-22.80", A)],
        [("1030368SHOK BW GREEN FRES", 40), right("22.50", A)],
        [("PWP @ 20% SEP26", 70), right("-4.50", A)],
        [("1030368SHOK BW GREEN FRES", 40), right("22.50", A)],
        [("PWP @ 20% SEP26", 70), right("-4.50", A)],
        [("95448 WS BASKET TRACKING", 40), right("0.00", A)],
        [("SUBTOTAL (QTY 5)", 40), right("RM59.00", A)],
        [("DUITNOW QR", 40), right("RM59.00", A)],
        [("CHANGE CASH", 40), right("RM0.00", A)],
    ])
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 5
    assert it[1]["description"] == "L/BOY B/WSH MOISTU" and it[1]["barcode"] == "88084"
    assert it[2]["description"] == "L/BOY B/WSH LAVEND" and it[2]["barcode"] == "1004565"
    assert it[2]["discount_amount"] == 22.80 and it[2]["total_excluding_tax"] == 0.10
    assert it[3]["discount_amount"] == 4.50 and it[3]["discount_rate"] == 20.0 and it[3]["total_excluding_tax"] == 18.0
    assert it[4]["discount_amount"] == 4.50 and it[4]["total_excluding_tax"] == 18.0
    assert "zero_amount" in it[5]["flags"]
    s = p["summary"]
    assert s["subtotal"] == 59.0 and s["item_count"] == 5 and s["total_payable"] == 59.0 and s["change_amount"] == 0.0
    assert _ok(p, "items_sum_equals_subtotal") and _ok(p, "item_count_matches")
    assert p["fields"]["payment_mode"]["value"] == "03"          # DuitNow, not the "CHANGE CASH" line
    assert p["fields"]["sst"]["value"] == "W10-2408-32000022"
    assert p["fields"]["registration_no"]["value"] == "289892V"
    assert p["fields"]["supplier_name"]["value"] == "Watson's Personal Care Stores Sdn Bhd"


# ── 12. Formal tax invoice: header columns, wrapped line BELOW the row, totals ─
def test_formal_invoice_header_columns_and_wrapped_description_below():
    hdr = [("No", 30), ("Description", 80), ("Qty", 300), ("Price/Unit", 370), ("Discount", 450),
           ("Sub Total", 520), ("Total Excl. GST", 590), ("GST Amt", 660), ("Total Incl. GST", 720), ("Tax", 790)]
    r = build([
        "Testing Company Sdn Bhd (202501213322(821012025-K))",
        "No 1, Jalan Setia Dagang AK U 13/AK, Setia Alam, 40170,",
        "Phone: 03-78901300 email: sales@SQL.com.my",
        "(TIN No: C43536454544)",
        "TAX INVOICE",
        [("E Stream Software Sdn Bhd", 40), ("Tax Invoice : IV-00036", 420)],
        [("Terms : 30 Days", 420)],
        [("Date : 20/01/2025", 420)],
        hdr,
        [("1", 30), ("Creative Curvy Modern Style", 80), ("1.00 UNIT", 290), ("85.00", 380), ("85.00", 525),
         ("85.00", 600), ("0.00", 670), ("85.00", 725)],
        [("Eames Chair (Grey)", 80)],
        [("2", 30), ("Creative Curvy Modern Style", 80), ("1.00 UNIT", 290), ("85.00", 380), ("85.00", 525),
         ("85.00", 600), ("0.00", 670), ("85.00", 725)],
        [("Eames Chair (White)", 80)],
        [("3", 30), ("Creative Curvy Modern Style", 80), ("1.00 UNIT", 290), ("85.00", 380), ("85.00", 525),
         ("85.00", 600), ("0.00", 670), ("85.00", 725)],
        [("Eames Chair (Black)", 80)],
        "RINGGIT MALAYSIA : TWO HUNDRED AND FIFTY FIVE ONLY",
        [("Notes :", 30), ("Total Amount Due", 400), ("255.00", 525), ("255.00", 600), ("0.00", 670), ("255.00", 725)],
        [("1. All cheques should be crossed and made payable to", 30)],
        [("GST Amount (MYR)", 520), ("Total Payable (MYR)", 660)],
        [("2. Goods sold are neither returnable nor refundable.", 30), ("0.00", 560), ("255.00", 700)],
    ], page_width=830)
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 3, [i["description"] for i in p["items"]]
    assert it[1]["description"] == "Creative Curvy Modern Style Eames Chair (Grey)"
    assert it[3]["description"] == "Creative Curvy Modern Style Eames Chair (Black)"
    assert it[1]["quantity"] == 1.0 and it[1]["unit_price"] == 85.0 and it[1]["total_excluding_tax"] == 85.0
    assert it[1]["tax_amount"] == 0.0
    assert p["unparsed_items"] == []
    s = p["summary"]
    assert s["total_payable"] == 255.0 and s["subtotal"] == 255.0 and (s["total_tax_amount"] or 0.0) == 0.0
    assert s["tax_inclusive"] is False
    assert _ok(p, "excl_plus_tax_plus_rounding_equals_payable")
    assert p["fields"]["invoice_number"]["value"] == "IV-00036"
    assert p["fields"]["tin"]["value"] == "C43536454544"
    assert p["fields"]["registration_no"]["value"] == "202501213322"
    assert p["fields"]["supplier_name"]["value"].startswith("Testing Company Sdn Bhd")
    assert p["fields"]["issue_date"]["value"] == "2025-01-20"


# ── 13. Two-row header merged by the detector (real fragments from invoice_testing.png) ─
def test_formal_invoice_two_row_header_columns_learned_from_data():
    # Fragments exactly as PP-OCR returned them: "Total Excl. GST Amt @" is ONE
    # fragment spanning two columns and the second header row sits underneath.
    hdr = [("No", 21), ("Description", 159), ("Qty", 292), ("Price/Unit", 348), ("iscount", 418), ("Sub Total", 485),
           ("Total Excl. GST Amt @", 560), ("GST (RM)", 563), ("6% (RM)", 626), ("Total Incl.", 696), ("GST (RM)", 697),
           ("Tax", 751)]
    row = lambda i, colour: [(str(i), 27), ("Creative Curvy Modern Style", 55), ("1.00 UNIT", 273), ("85.00", 366),
                             ("85.00", 497), ("85.00", 571), ("0.00", 645), ("85.00", 709)]
    r = build([
        "Testing Company Sdn Bhd (202501213322(821012025-K))",
        "Tax Invoice: IV-00036",
        hdr,
        row(1, "Grey"), [("Eames Chair (Grey)", 55)],
        row(2, "White"), [("Eames Chair (White)", 55)],
        row(3, "Black"), [("Eames Chair (Black", 55)],
        "RINGGIT MALAYSIA :TWO HUNDRED AND FIFTY FIVE ONLY",
        [("Notes:", 21), ("Total Amount Due", 400), ("255.00", 497), ("255.00", 571), ("0.00", 645), ("255.00", 709)],
        [("2. Goods sold are neither returnable nor refundable.", 21), ("0.00", 560), ("255.00", 700)],
    ], page_width=800)
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 3 and p["unparsed_items"] == []
    assert it[2]["description"] == "Creative Curvy Modern Style Eames Chair (White)"
    for i in (1, 2, 3):
        assert it[i]["quantity"] == 1.0 and it[i]["unit_price"] == 85.0
        assert it[i]["subtotal"] == 85.0 and it[i]["total_excluding_tax"] == 85.0 and it[i]["tax_amount"] == 0.0
    s = p["summary"]
    assert s["subtotal"] == 255.0 and s["total_tax_amount"] == 0.0 and s["total_payable"] == 255.0
    assert s["change_amount"] is None            # "refundable" in the footer is not a change line


# ── 14. Accounting-software layout: Qty  U/Price  Disc  Amount  Tax  Total ───
def test_invoice_with_discount_and_tax_columns():
    hdr = [("Description", 40), ("Qty", 330), ("U/Price", 400), ("Disc", 480), ("Amount", 550), ("SST 6%", 630), ("Total", 720)]
    r = build([
        "ABC SERVICES SDN BHD",
        "Invoice No: INV-1001",
        hdr,
        [("Consulting hours", 40), ("10", 335), ("100.00", 400), ("50.00", 480), ("950.00", 550), ("57.00", 630), ("1,007.00", 720)],
        [("Travel", 40), ("2", 340), ("150.00", 400), ("0.00", 490), ("300.00", 550), ("18.00", 630), ("318.00", 720)],
        [("Subtotal", 40), ("1,250.00", 550)],
        [("SST 6%", 40), ("75.00", 630)],
        [("Total", 40), ("1,325.00", 720)],
    ], page_width=800)
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 2
    assert it[1]["quantity"] == 10 and it[1]["unit_price"] == 100.0 and it[1]["subtotal"] == 1000.0
    assert it[1]["discount_amount"] == 50.0 and it[1]["total_excluding_tax"] == 950.0
    assert it[1]["tax_amount"] == 57.0 and it[1]["total_including_tax"] == 1007.0
    assert it[2]["tax_amount"] == 18.0 and it[2]["total_excluding_tax"] == 300.0
    s = p["summary"]
    assert s["subtotal"] == 1250.0 and s["total_tax_amount"] == 75.0 and s["total_payable"] == 1325.0
    assert _ok(p, "items_sum_equals_subtotal") and _ok(p, "excl_plus_tax_plus_rounding_equals_payable")


# ── 15. AEON POS: scan line ABOVE the product name, discount BELOW it ───────
def test_aeon_price_row_before_product_name():
    r = build([
        "AEON CO. (M) BHD (126926-H)",
        "ST ID : W10-1808-32000514",
        "VALUED CUSTOMER: 4000000001",
        [("1x 2373087239006", 40), right("239.00", 760)],
        "CROCODILE BB (MIROZA)",
        [("DISC 50% @ 119.50", 40), right("-119.50", 760)],
        "E-Voucher Entitlement : 1",
        [("Sub-total", 40), right("119.50", 760)],
        [("Total Sales INCL SVC TAX", 40), right("119.50", 760)],
        [("Total After Adj INCL SVC TAX", 40), right("119.50", 760)],
        [("Visa", 40), right("119.50", 760)],
        [("Item Count 1   Change Amt", 40), right("0.00", 760)],
    ], page_width=800)
    p = extract_all(r)
    it = _items(p)
    assert len(it) == 1 and p["unparsed_items"] == []
    # the product name comes from the row BELOW the scan line, not from the
    # "DISC 50%" modifier row that follows it
    assert it[1]["description"] == "CROCODILE BB (MIROZA)"
    assert it[1]["barcode"] == "2373087239006"
    assert it[1]["quantity"] == 1.0 and it[1]["unit_price"] == 239.0
    assert it[1]["discount_amount"] == 119.5 and it[1]["discount_rate"] == 50.0
    assert it[1]["total_excluding_tax"] == 119.5
    s = p["summary"]
    # "Total After Adj" is a total, not a rounding line, and "Total Sales INCL
    # SVC TAX" is a total, not 119.50 of tax
    assert s["rounding_amount"] == 0.0 and s["total_payable"] == 119.5
    assert s["total_tax_amount"] == 0.0
    # count and change share one line; both are read
    assert s["item_count"] == 1 and s["change_amount"] == 0.0
    assert p["fields"]["supplier_name"]["value"] == "AEON CO. (M) BHD"   # "(M)" kept, "(126926-H)" dropped
    assert p["fields"]["issue_time"]["value"] is None                # trading hours are not the issue time
    assert _ok(p, "items_sum_equals_subtotal") and _ok(p, "excl_plus_tax_plus_rounding_equals_payable")


# ── 16. Hotel folio: two-column letterhead, DEBIT/CREDIT ledger ─────────────
def _hyatt_rows():
    L, R, V = 60, 560, 800
    return [
        [("HYATT REGENCY RESORT", L), ("HYATT REGENCY KUANTAN RESORT", R)],
        [("Telok Chempedak, 25050 Kuantan", R)],
        [("Pahang Darul Makmur, Malaysia", R)],
        [("Phone: +609 518 1234", R)],
        [("Alicia Tan", L), ("Fax: +609 567 7577", R)],
        [("12 Jalan Contoh 3 Taman Contoh", L), ("Email: kuantan.regency@hyatt.com", R)],
        [("Kuala Lumpur", L), ("Property SST No: W10-1808-31021093", R)],
        [("Malaysia", L)],
        [("Room / Bilik", R), ("1206", V)],
        [("Arrival / Ketibaan", R), ("25 Sep 26", V)],
        [("Departure / Perlepasan", R), ("27 Sep 26", V)],
        [("Confirmation No.", R), ("1000001", V)],
        [("Page / Mukasurat", R), ("1 of 1", V)],
        [("Date / Tarikh", R), ("27 Sep 26", V)],
        [("Cashier / Juruwang", R), ("10010609", V)],
        [("COMPANY: Booking.com Pay Hotel", L), ("Invoice No. / No. Invois", R)],
        [("INFORMATION INVOICE", R)],
        [("DATE/TARIKH", L), ("DESCRIPTION/DESKRIPSI", 230), ("REFERENCE/RUJUKAN", 470),
         right("DEBIT/DEBIT", 880), right("CREDIT/KREDIT", 1000)],
        [("25 Sep 26", L), ("Accommodation", 230), right("1,158.60", 880)],
        [("25 Sep 26", L), ("Accommodation", 230), ("Alicia Tan #1207=>Alicia", 470), right("980.40", 880)],
        [("Tan #1206", 470)],
        [("26 Sep 26", L), ("Accommodation", 230), right("1,158.60", 880)],
        [("26 Sep 26", L), ("Accommodation", 230), ("Alicia Tan #1207=>Alicia", 470), right("980.40", 880)],
        [("Tan #1206", 470)],
        [("27 Sep 26", L), ("Visa", 230), ("XXXXXXXXXXXX1111 XX/XX", 470), right("4,278.00", 1000)],
        [right("Total in MYR", 760), right("4,278.00", 880), right("4,278.00", 1000)],
        [("World of Hyatt Summary", L), right("Total Service Tax 6% MYR", 760), right("0.00", 880)],
        [right("Total Service Tax 8% MYR", 760), right("316.00", 880)],
        [("Membership:", L), ("XXXXXX900M", 280), right("Total Tourism Tax MYR", 760), right("0.00", 880)],
        [("Membership Level :", L), ("MEMB", 280), right("Total Sustainability Charges MYR", 760), right("12.00", 880)],
        [right("Balance MYR", 760), right("0.00", 880)],
    ]


def test_hotel_folio_two_column_letterhead_and_credit_column():
    p = extract_all(build(_hyatt_rows(), page_width=1040))
    f = p["fields"]
    # The hotel name only exists as a line once the letterhead's two columns
    # are grouped separately; before that it was interleaved with the guest's
    # address and the guest's name was returned as the supplier.
    assert f["supplier_name"]["value"] == "HYATT REGENCY KUANTAN RESORT"
    assert f["sst"]["value"] == "W10-1808-31021093"
    assert f["supplier_phone"]["value"] == "+6095181234"
    assert f["issue_date"]["value"] == "2026-09-27"              # "27 Sep 26"

    it = _items(p)
    assert len(it) == 4                                          # the Visa CREDIT row is a settlement
    # the REFERENCE column's guest name / room note is not part of the item name
    assert all(i["description"] == "Accommodation" for i in it.values())
    assert all(i["quantity"] == 1.0 for i in it.values())        # not 26, the day of month
    assert p["unparsed_items"] == []

    s = p["summary"]
    assert s["total_payable"] == 4278.0                          # not the 12.00 sustainability charge
    assert s["total_tax_amount"] == 316.0                        # the 8 % line, not the 6 % line at 0.00
    assert s["charge_amount"] == 12.0
    assert s["total_excluding_tax"] == 3962.0                    # 4278.00 - 316.00
    assert f["tax_rate"]["value"] == "8"
    assert _ok(p, "excl_plus_tax_plus_rounding_equals_payable")


def test_two_column_split_leaves_a_totals_block_alone():
    """A label/amount totals block has a wide gutter too — it must not split."""
    p = extract_all(build([
        "Watson's Personal Care Stores Sdn Bhd",
        "Company Reg No. :289892V",
        [("88084 L/BOY B/WSH MOISTU", 40), right("22.90", 760)],
        [("95448 WS BASKET TRACKING", 40), right("0.00", 760)],
        [("SUBTOTAL (QTY 2)", 40), right("RM22.90", 760)],
        [("DUITNOW QR", 40), right("RM22.90", 760)],
        [("CHANGE CASH", 40), right("RM0.00", 760)],
    ], page_width=800))
    assert p["summary"]["subtotal"] == 22.90
    assert p["summary"]["total_payable"] == 22.90


# ── 18. Curled photo: the two columns chain into interleaved mega-rows ──────
def test_word_level_gutter_recovers_a_chained_letterhead():
    """
    A page photographed with a curl puts the right column's rows at different
    heights from the left's, so grouping chains them together. Sorting the
    merged row by x then INTERLEAVES the columns and destroys the gutter, so a
    row-level search finds nothing. The words still sit in their own columns.
    """
    from app.ocr import OcrResult, Word, find_gutter, group_into_lines, regroup_columns

    words = []

    def row(texts, x0, y, h=26, step=12):
        cur = x0
        for t in texts:
            words.append(Word(t, 95.0, cur, y, 11 * len(t), h))
            cur += 11 * len(t) + step

    left = [["YATTREGENCY", "RESORT"], ["Alicia", "Tan"],
            ["12", "Jalan", "Contoh", "3", "Taman", "Contoh"],
            ["Kuala", "Lumpur"], ["Malaysia"]]
    right = [["HYATT", "REGENCY", "KUANTAN", "RESORT"],
             ["Telok", "Chempedak,", "25050", "Kuantan"],
             ["Pahang", "Darul", "Makmur,", "Malaysia"],
             ["Phone:", "+609", "518", "1234"], ["Fax:", "+609", "567", "7577"],
             ["Email:", "kuantan.regency@hyatt.com"],
             ["Property", "SST", "No:W10-1808-31021093"]]
    for i, l in enumerate(left):
        row(l, 60, 100 + i * 22)
    for i, r in enumerate(right):
        row(r, 760, 108 + i * 16)

    lines = group_into_lines(words)

    assert find_gutter(words, 1400) is not None
    res = OcrResult(words=words, lines=lines, mean_conf=95.0, raw_text="",
                    engine="fixture", page_width=1400, page_height=400)
    out = regroup_columns(res, protect=(len(lines), len(lines)))
    texts = [l.text for l in out.lines]
    assert "HYATT REGENCY KUANTAN RESORT" in texts
    assert "Alicia Tan" in texts
    assert "Phone: +609 518 1234" in texts


def test_gutter_is_not_found_on_a_single_column_receipt():
    """A thermal receipt has one column; a margin is not a gutter."""
    from app.ocr import find_gutter
    r = build([
        "CARING PHARMACY SDN BHD",
        "26 Jalan Batu Ambar, Kuala Lumpur",
        "Tel: 603-62522348",
        [("DESLY AQUA GEL 50ML", 40), right("189.00", 760)],
        [("PROTECLITE SPF50", 40), right("85.00", 760)],
        [("Total", 40), right("274.00", 760)],
    ], page_width=800)
    assert find_gutter(r.words, 800) is None


def test_buyer_name_without_a_bill_to_anchor():
    """A hotel folio never prints "Bill To" — the guest is simply the block in
    the column opposite the letterhead, with their own address under it."""
    p = extract_all(build(_hyatt_rows(), page_width=1040))
    assert p["fields"]["buyer_name"]["value"] == "Alicia Tan"
    assert p["fields"]["buyer_name"]["source"] == "position"


def test_thermal_receipt_gets_no_invented_buyer():
    p = extract_all(build([
        "CARING PHARMACY SDN BHD",
        "26 Jalan Batu Ambar, Off Jalan Ipoh",
        "Kuala Lumpur",
        "Tel: 603-62522348",
        [("DESLY AQUA GEL 50ML", 40), right("189.00", 760)],
        [("Total", 40), right("189.00", 760)],
    ], page_width=800))
    assert p["fields"]["buyer_name"]["value"] is None


def _photo_words(rows):
    """Rows of (text, x, y, h) detector boxes, one fragment per box, split into
    words the way the OCR layer splits them."""
    from app.ocr import Word
    words = []
    for frag, (text, x, y, h) in enumerate(rows):
        cur = x
        for t in text.split():
            words.append(Word(t, 95.0, cur, y, 11 * len(t), h, frag))
            cur += 11 * len(t) + 12
    return words


def test_stacked_rows_on_a_curled_page_are_split():
    """
    Geometry measured from a real RapidOCR run on a photographed A4 folio: the
    detector boxes are taller than the row pitch, so each row overlaps the next
    and grouping chained two tax lines into one:
        "Total Total Service Tourism Tax Tax 8% MYR MYR 316.00 0.00"
    The 8 % tax amount was then unreadable.
    """
    from app.ocr import group_into_lines
    lines = group_into_lines(_photo_words([
        ("Total Service Tax 8% MYR", 1152, 2064, 44), ("316.00", 1722, 2062, 40),
        ("Total Tourism Tax MYR", 1193, 2119, 43), ("0.00", 1756, 2117, 39),
    ]))
    assert [l.text for l in lines] == ["Total Service Tax 8% MYR 316.00", "Total Tourism Tax MYR 0.00"]


def test_stacked_letterhead_rows_are_split():
    """Boxes 75-80 px tall on a 31 px row pitch: five letterhead rows chained."""
    from app.ocr import group_into_lines
    lines = group_into_lines(_photo_words([
        ("HYATT REGENCY KUANTAN RESORT", 1379, 668, 81),
        ("Telok Chempedak, 25050 Kuantan", 1379, 701, 77),
        ("Pahang Darul Makmur, Malaysia", 1377, 735, 73),
        ("Phone: +609 518 1234", 1377, 769, 58),
        ("Fax: +609 567 7577", 1379, 803, 52),
    ]))
    assert [l.text for l in lines] == ["HYATT REGENCY KUANTAN RESORT", "Telok Chempedak, 25050 Kuantan",
                                       "Pahang Darul Makmur, Malaysia", "Phone: +609 518 1234",
                                       "Fax: +609 567 7577"]


def test_a_straight_row_is_never_split():
    """Words that merely sit at slightly different heights on one row (a
    tilted receipt) are side by side, never stacked, so the row stays whole."""
    from app.ocr import group_into_lines
    lines = group_into_lines(_photo_words([
        ("TOTAL SALES INCL SST", 40, 500, 30), ("119.50", 700, 508, 30),
    ]))
    assert [l.text for l in lines] == ["TOTAL SALES INCL SST 119.50"]


def test_street_keyword_survives_the_jln_misread():
    """RapidOCR prints "Jln" as "JIn"; the address must still read as one."""
    from app.items import ADDRESS_LIKE
    assert ADDRESS_LIKE.search("12 JIn Contoh Off JIn Mawar")
    assert ADDRESS_LIKE.search("12 J1n Contoh")
    assert not ADDRESS_LIKE.search("Nasi Goreng Kampung")
