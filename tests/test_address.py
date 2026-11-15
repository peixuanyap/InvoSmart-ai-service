"""
Addresses (supplier, buyer, shipping) and the parts LHDN asks for.
Run:  python -m pytest -q tests/test_address.py      Names and places are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import learning  # noqa: E402
from app.address import looks_like_address, parse  # noqa: E402
from app.extract import extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402


def _v(p, k):
    return p["fields"][k]["value"]


# ── parsing ─────────────────────────────────────────────────────────────────
def test_parts_of_a_malaysian_address():
    a = parse("12 Jalan Contoh, Taman Maju, 47300 Petaling Jaya, Selangor")
    assert (a["postcode"], a["city"], a["state"], a["state_code"], a["country_code"]) == \
        ("47300", "Petaling Jaya", "Selangor", "10", "MYS")
    assert a["state_from"] == "printed"


def test_a_town_named_like_a_state_keeps_its_name():
    a = parse("Lot 5, Jalan Industri 3, 81100 Johor Bahru")
    assert (a["city"], a["state_code"]) == ("Johor Bahru", "01")
    a = parse("8 Jalan Lain, 50450 Kuala Lumpur")
    assert (a["city"], a["state_code"]) == ("Kuala Lumpur", "14")


def test_state_from_the_postcode_is_marked_so():
    a = parse("No 3, Jln SS2/24, 47300 Petaling Jaya")
    assert a["state_code"] == "10" and a["state_from"] == "postcode"


def test_foreign_addresses():
    a = parse("10 Orchard Road, Singapore 238826")
    assert (a["postcode"], a["country_code"], a["state_code"]) == ("238826", "SGP", "17")
    a = parse("123 Anywhere St., Any City, ST 12345")       # a template's US-style address
    assert (a["postcode"], a["city"], a["state_code"], a["country_code"]) == ("12345", "Any City", None, None)


def test_what_is_and_is_not_an_address_line():
    for t in ("12 Jalan Contoh", "456 Sample Rd., Any City, ST 54321", "47300 Petaling Jaya", "Selangor"):
        assert looks_like_address(t), t
    for t in ("Marcus Lee", "+123-456-7891", "Invoice No. 12378", "Account No: 987-654-3210",
              "Pay by: 30 November 2026", "sales@kedai.my"):
        assert not looks_like_address(t), t


# ── extraction ──────────────────────────────────────────────────────────────
def malaysian_invoice():
    """A letterhead, then "Bill To" and "Ship To" blocks SIDE BY SIDE."""
    return build([
        "KEDAI MAJU SDN BHD",
        "(Co. Reg 201901000123)",
        "12 Jalan Contoh, Taman Maju",
        "47300 Petaling Jaya, Selangor",
        "Tel: 03-7712 3456",
        [("Bill To:", 40), ("Ship To:", 470)],
        [("Syarikat Pelanggan Sdn Bhd", 40), ("Gudang Pelanggan", 470)],
        [("8 Jalan Lain", 40), ("Lot 7, Jalan Industri 2", 470)],
        [("50450 Kuala Lumpur", 40), ("81100 Johor Bahru, Johor", 470)],
        [("Tel: 012-345 6789", 40)],
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
        [("TOTAL", 40), right("5.00", 760)],
    ], page_width=800)


def test_letterhead_bill_to_and_ship_to_side_by_side():
    p = extract_all(malaysian_invoice())
    assert _v(p, "supplier_address") == "12 Jalan Contoh, Taman Maju, 47300 Petaling Jaya, Selangor"
    assert _v(p, "buyer_name") == "Syarikat Pelanggan Sdn Bhd"
    assert _v(p, "buyer_address") == "8 Jalan Lain, 50450 Kuala Lumpur"
    assert _v(p, "buyer_phone") == "0123456789"
    assert _v(p, "shipping_name") == "Gudang Pelanggan"
    assert _v(p, "shipping_address") == "Lot 7, Jalan Industri 2, 81100 Johor Bahru, Johor"
    assert _v(p, "supplier_phone") == "0377123456"
    a = p["addresses"]
    assert (a["supplier"]["state_code"], a["buyer"]["state_code"], a["shipping"]["state_code"]) == ("10", "14", "01")
    assert a["shipping"]["city"] == "Johor Bahru"


def test_no_blocks_no_buyer_or_shipping_address():
    p = extract_all(build(["KEDAI MAJU SDN BHD", "12 Jalan Contoh, 47300 Petaling Jaya",
                           [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
                           [("TOTAL", 40), right("5.00", 760)]], page_width=800))
    assert _v(p, "supplier_address") == "12 Jalan Contoh, 47300 Petaling Jaya"
    for k in ("buyer_address", "shipping_name", "shipping_address"):
        assert _v(p, k) is None
    assert p["addresses"]["shipping"] == parse(None)               # every key there, all empty


def test_seller_address_under_the_name_at_the_foot_of_a_template():
    from tests.test_simple_invoice import invoice
    p = extract_all(invoice())
    assert _v(p, "supplier_name") == "Samira Hadid"
    assert _v(p, "supplier_address") == "123 Anywhere St., Any City"
    assert _v(p, "buyer_address") == "123 Anywhere St., Any City, ST 12345"


def test_an_address_is_learned_by_pointing_at_its_lines():
    """A layout whose buyer address the rules miss (no heading, no street
    word): pointed once, read from the second document on."""
    def doc(addr1, addr2, number):
        return build([
            "KEDAI MAJU SDN BHD", "Tel: 03-7712 3456",
            [("CLIENT", 40), ("Invoice No: " + number, 470)],
            [("Pelanggan Satu", 40)],
            [(addr1, 40)],
            [(addr2, 40)],
            [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
            [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
            [("TOTAL", 40), right("5.00", 760)],
        ], page_width=800)
    first = extract_all(doc("Blok C-3-1, Pusat Niaga", "Bandar Baru", "INV-1"), keep_snapshot=True)
    words = [w[0] for w in first["page"]["words"]]
    ids = [i for i, w in enumerate(words) if w in ("Blok", "C-3-1,", "Pusat", "Niaga", "Bandar", "Baru")]
    snap = learning.load_snapshot(first["extraction_id"])
    marks = dict(first["field_words"])
    marks["buyer_address"] = ids
    final = {k: first["fields"][k]["value"] for k in marks if k in first["fields"]}
    final["buyer_address"] = "Blok C-3-1, Pusat Niaga, Bandar Baru"
    learning.learn(snap, final, "KEDAI MAJU SDN BHD", marks, [])
    nxt = extract_all(doc("Unit 9, Wisma Contoh", "Seri Kembangan", "INV-2"))
    assert _v(nxt, "buyer_address") == "Unit 9, Wisma Contoh, Seri Kembangan"
    assert "template" in nxt["fields"]["buyer_address"]["source"]


def test_overlay_boxes_every_line_of_an_address():
    from app.annotate import plan
    from app.extract import prepare_result
    r = prepare_result(malaysian_invoice())
    p = extract_all(r, already_prepared=True)
    pl = plan(r, p)
    assert "shipping_address" in pl["fields"] and len(pl["extra"]["shipping_address"]) >= 1
    assert "supplier_address" in pl["fields"] and "buyer_address" in pl["fields"]
    assert {"supplier_address", "buyer_address", "shipping_address"} <= set(p["field_words"])
