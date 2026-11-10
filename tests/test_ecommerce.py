"""
E-commerce order receipts (Shopee / Lazada style).  Run:  python -m pytest -q tests/test_ecommerce.py

The layout is a digital render, not a till slip, and it breaks four habits the
thermal-receipt rules had:

  * the seller's name, its registration number and the document title share
    ONE baseline ("THUNDER MATCH TECHNOLOGY SDN BHD 200101005756  ORDER RECEIPT");
  * the bill adds a shipping fee, its own tax, and several vouchers;
  * a "For service tax on shipping fee purposes:" block RESTATES the shipping
    figures after the amount paid, ending in a total of just the fee;
  * the PDF carries the platform's own SST number in a footer note.

The seller is a business (public record); the customer and order numbers are
fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import extract_all  # noqa: E402
from app.quality import assess_image  # noqa: E402
from tests.helpers import build, right  # noqa: E402


def _rows(pdf_layout: bool = False):
    item = ([[("Apple AirPods Pro 2nd Generation with", 70)],
             [("1", 10), right("979.00", 600), ("1", 630), right("979.00", 760)],
             [("MagSafe Charging Case (USB-C)", 70)]]
            if pdf_layout else
            [[("1", 10), ("Apple AirPods Pro 2nd Generation with", 70), right("979.00", 600), ("1", 630),
              right("979.00", 760)],
             [("MagSafe Charging Case (USB-C)", 70)]])
    rows = [
        [("THUNDER MATCH TECHNOLOGY SDN BHD 200101005756", 10), ("ORDER RECEIPT", 640)],
        "BLOCK D-10 CONNAUGHT AVENUE JALAN 9 TAMAN BUKIT",
        "CHERAS",
        [("Customer Name: Alicia Tan", 30), ("Receipt Number: 250101AB0C123D", 400)],
        [("Customer Address: 12, Jalan Contoh", 30), ("Receipt Date: 03/01/2025", 400)],
        [("Kuala Lumpur, 52000, Kuala Lumpur", 30)],
        [("Order SN: 250101AB0C123D", 30), ("Order Paid Date: 01/01/2025", 400)],
        "Payment Method: Online Banking",
        "Order Details",
        [("No.", 10), ("Product", 70), ("Variation", 400), ("Net Product Price", 470), ("Qty", 620),
         ("Subtotal", 690)],
        *item,
        [("Subtotal RM", 480), right("979.00", 760)],
        [("Total Quantity (Active) 1 items", 480)],
        [("Merchandise Subtotal", 420), right("979.00", 760)],
        [("Shipping Fee", 420), right("4.90", 760)],
        [("Shipping Fee SST", 420), right("0.29", 760)],
        [("Shopee Voucher Applied", 420), right("-105.74", 760)],
        [("Shop Voucher Applied", 420), right("-97.90", 760)],
        [("Redeemed 55 Shopee Coins", 420), right("-0.55", 760)],
        [("Total Paid RM", 420), right("780.00", 760)],
        [("For service tax on shipping fee purposes:", 420)],
        [("Total exclusive of service tax", 420), right("4.90", 760)],
        [("Service tax on shipping fee (6%)", 420), right("0.29", 760)],
        [("Total inclusive of service tax", 420), right("5.19", 760)],
    ]
    if pdf_layout:
        rows += [
            "Note This document is issued by Shopee Mobile Malaysia Sdn Bhd (Business address: Level 25,",
            "Menara Southpoint, Mid Valley City, Lingkaran Syed Putra, 59200 Kuala Lumpur; LVG",
            "Registration No. 2302010004; SST Registration No. W10-1808-32001158) for the purposes of",
            "sales tax on low value goods under Sales Tax Act 2018 and service tax on delivery fees under",
        ]
    return rows


def _extract(pdf_layout=False):
    return extract_all(build(_rows(pdf_layout), page_width=800))


def _v(p, key):
    return p["fields"][key]["value"]


def test_seller_name_shares_a_line_with_its_number_and_the_title():
    for pdf in (False, True):
        p = _extract(pdf)
        assert _v(p, "supplier_name") == "THUNDER MATCH TECHNOLOGY SDN BHD"
        assert _v(p, "registration_no") == "200101005756"
        # never the town that ends the address, never the customer's label line
        assert "CHERAS" not in p["fields"]["supplier_name"]["candidates"]


def test_customer_name_is_cut_from_its_label_and_the_next_column():
    p = _extract()
    assert _v(p, "buyer_name") == "Alicia Tan"


def test_bill_with_shipping_tax_vouchers_and_a_breakdown_block():
    s = _extract()["summary"]
    assert s["subtotal"] == 979.0
    assert s["charge_amount"] == 4.9 and s["charge_label"] == "Shipping Fee"
    assert s["discount_amount"] == 204.19                 # 105.74 + 97.90 + 0.55 coins
    assert s["total_tax_amount"] == 0.29                  # counted once, not twice
    assert s["total_excluding_tax"] == 779.71
    assert s["total_payable"] == 780.0                    # "Total Paid", not the fee's 5.19
    tl = s["tax_lines"]
    assert len(tl) == 1 and tl[0]["on_charge"] and tl[0]["rate"] == 6.0 and tl[0]["type_code"] == "02"


def test_tax_on_the_shipping_fee_is_not_spread_over_the_goods():
    p = _extract()
    it = p["items"][0]
    assert it["tax_amount"] == 0.0 and it["tax_type_code"] == "06"
    assert _v(p, "tax_rate") == "6" and _v(p, "tax_type_code") == "02"
    assert all(c["ok"] for c in p["checks"]), p["checks"]


def test_payment_method_label():
    assert _v(_extract(), "payment_mode") == "03"         # online banking = bank transfer


def test_pdf_name_split_around_its_number_row():
    it = _extract(pdf_layout=True)["items"]
    assert len(it) == 1
    assert it[0]["description"] == "Apple AirPods Pro 2nd Generation with MagSafe Charging Case (USB-C)"


def test_platform_sst_in_the_footer_is_not_the_sellers():
    assert _v(_extract(pdf_layout=True), "sst") is None


def test_screenshot_and_pdf_agree():
    a, b = _extract(False), _extract(True)
    for k in ("supplier_name", "buyer_name", "invoice_number", "issue_date", "payment_mode", "subtotal",
              "discount_amount", "charge_amount", "total_tax_amount", "total_payable"):
        assert _v(a, k) == _v(b, k), k


def _screenshot() -> np.ndarray:
    """White page, light-grey panels, thin black text covering < 5 % of it."""
    img = np.full((800, 610, 3), 255, np.uint8)
    cv2.rectangle(img, (10, 70), (600, 160), (245, 245, 245), -1)
    cv2.rectangle(img, (280, 420), (600, 780), (245, 245, 245), -1)
    for i, y in enumerate(range(100, 760, 34)):
        cv2.putText(img, "Shipping Fee 4.90" if i % 2 else "Customer Name", (30 + (i % 3) * 200, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def test_clean_screenshot_is_not_called_faint_or_washed_out():
    r = assess_image(_screenshot())
    assert r.kind == "digital"
    assert r.label == "good", r.warnings
