"""
Click-to-correct layout learning.  Run:  python -m pytest -q tests/test_layout_learning.py

The goal being tested: a layout the rules have never seen is read WRONGLY the
first time; the user corrects it once by pointing at the words; the next
document of that layout — different values, even a different supplier — is
read RIGHT. Names and numbers are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import learning, memory  # noqa: E402
from app.extract import extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_store(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("KIE_OWN_DIR", str(tmp_path / "own"))
    memory._store = memory.LearningStore(tmp_path / "learning.json", tmp_path / "corrections.jsonl")
    yield
    memory._store = None


def form(vendor: str, ref: str, day: str, rows: list[tuple[str, str, str, str]], settled: str):
    """A buyer's own order form: the buyer's letterhead on top, the seller under
    "BILL FROM", a reference number with an unusual label, a table with
    unusual headings and a total labelled "AMOUNT SETTLED"."""
    lines = [
        [("NORTHWIND", 40), ("Order Form", 470)],
        [("12 Jalan Contoh, 47300 Petaling Jaya", 40), ("Ref Code", 470), ("ref", 580)],
        [("Doc Day", 470), (day, 580)],
        [("BILL FROM", 40), ("DELIVER TO", 470)],
        [(vendor, 40), ("Northwind Store", 470)],
        [("8 Jalan Lain, 50450 Kuala Lumpur", 40), ("12 Jalan Contoh", 470)],
        [("DESCRIPTION", 40), ("PCS", 420), ("RATE", 560), ("NET", 720)],
    ]
    lines[1][2] = (ref, 580)
    for desc, pcs, rate, net in rows:
        lines.append([(desc, 40), (pcs, 430), right(rate, 620), right(net, 760)])
    lines.append([("AMOUNT SETTLED", 40), right(settled, 760)])
    r = build(lines, page_width=800)
    for w in r.words:
        if w.text == "NORTHWIND":
            w.h = 28                                   # the letterhead is printed large
    return r


FIRST = dict(vendor="Contoso Traders", ref="77310", day="03/01/2025",
             rows=[("Copier Paper A4", "2", "12.50", "25.00"), ("Stapler", "1", "8.00", "8.00")], settled="33.00")
SECOND = dict(vendor="Fabrikam Goods", ref="77455", day="10/01/2025",
              rows=[("Whiteboard Marker", "4", "3.00", "12.00")], settled="12.00")


def _ids(payload, *texts):
    """Word ids of these consecutive words on the page (what the user clicks)."""
    words = [w[0] for w in payload["page"]["words"]]
    n = len(texts)
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) == texts:
            return list(range(i, i + n))
    raise AssertionError(f"{texts} not on the page")


def _v(p, k):
    return p["fields"][k]["value"]


def _correct_first(p):
    """What the review screen sends after the user points at each value."""
    snap = learning.load_snapshot(p["extraction_id"])
    marks = {"supplier_name": _ids(p, "Contoso", "Traders"), "invoice_number": _ids(p, "77310"),
             "issue_date": _ids(p, "03/01/2025"), "total_payable": _ids(p, "33.00")[-1:],
             "buyer_name": _ids(p, "NORTHWIND")}
    final = {"supplier_name": "Contoso Traders", "invoice_number": "77310", "issue_date": "2025-01-03",
             "total_payable": "33.00", "buyer_name": "NORTHWIND"}
    items = [{"quantity": _ids(p, "2"), "unit_price": _ids(p, "12.50"), "total_excluding_tax": _ids(p, "25.00")}]
    return learning.learn(snap, final, "Contoso Traders", marks, items)


def test_rules_alone_misread_this_layout():
    p = extract_all(form(**FIRST))
    wrong = [k for k, want in (("supplier_name", "Contoso Traders"), ("invoice_number", "77310"))
             if _v(p, k) != want]
    assert wrong, "the test layout must be one the rules cannot read"


def test_wrong_first_time_right_from_the_second():
    first = extract_all(form(**FIRST), keep_snapshot=True)
    learned = _correct_first(first)
    rels = {f["field"]: (f["rel"], f["anchor"]) for f in learned["fields"]}
    assert rels["supplier_name"] == ("above", "bill from")     # the heading over it, in its column
    assert rels["invoice_number"] == ("left", "ref code")      # the label before it on its line
    assert {"label": "amount settled", "family": "total"} in learned["labels"]

    # A different supplier, different number, date and amounts — same form.
    nxt = extract_all(form(**SECOND))
    assert nxt["learning"]["template"] == "layout"             # recognised by its fixed words
    assert _v(nxt, "supplier_name") == "Fabrikam Goods"
    assert _v(nxt, "invoice_number") == "77455"
    assert _v(nxt, "issue_date") == "2025-01-10"
    assert _v(nxt, "total_payable") == "12.00"
    assert _v(nxt, "buyer_name") == "NORTHWIND"
    assert nxt["fields"]["invoice_number"]["source"] in ("template", "anchor+template")


def test_confidence_grows_with_confirmations():
    p1 = extract_all(form(**FIRST), keep_snapshot=True)
    _correct_first(p1)
    once = extract_all(form(**SECOND))["fields"]["invoice_number"]["confidence"]
    p2 = extract_all(form(**FIRST), keep_snapshot=True)
    _correct_first(p2)
    twice = extract_all(form(**SECOND))["fields"]["invoice_number"]["confidence"]
    assert once == 86 and twice == 92


def test_a_newer_correction_replaces_an_old_rule():
    p = extract_all(form(**FIRST), keep_snapshot=True)
    snap = learning.load_snapshot(p["extraction_id"])
    learning.learn(snap, {"invoice_number": "77310", "supplier_name": "Contoso Traders"}, "Contoso Traders",
                   {"invoice_number": _ids(p, "77310"), "supplier_name": _ids(p, "Contoso", "Traders")})
    # the user later decides the document number is the date's row (a deliberate change)
    learning.learn(snap, {"invoice_number": "03/01/2025", "supplier_name": "Contoso Traders"}, "Contoso Traders",
                   {"invoice_number": _ids(p, "03/01/2025"), "supplier_name": _ids(p, "Contoso", "Traders")})
    tpl = learning.find_template(["name:contoso traders"], form(**FIRST))[0]
    assert tpl["fields"]["invoice_number"]["anchor"] == ["doc", "day"]
    assert tpl["fields"]["invoice_number"]["count"] == 1


def test_item_columns_are_learned_from_the_pointed_words():
    p = extract_all(form(**FIRST), keep_snapshot=True)
    learned = _correct_first(p)
    cols = {c["part"]: c["column"] for c in learned["columns"]}
    assert cols == {"quantity": "pcs", "unit_price": "rate", "total_excluding_tax": "net"}
    nxt = extract_all(form(**SECOND))
    assert nxt["learning"]["template_columns"]["qty"] == "pcs"
    it = nxt["items"][0]
    assert (it["quantity"], it["unit_price"], it["total_excluding_tax"]) == (4, 3.0, 12.0)


def test_a_correction_becomes_a_verified_training_record(tmp_path):
    import json
    p = extract_all(form(**FIRST), keep_snapshot=True)
    learned = _correct_first(p)
    rec = json.loads((tmp_path / "own" / f"{learned['training_record']}.json").read_text())
    assert rec["verified"] is True and len(rec["words"]) == len(rec["labels"])
    lab = dict(zip([w["text"] for w in rec["words"]], rec["labels"]))
    assert lab["Contoso"] == "B-SUPPLIER_NAME" and lab["Traders"] == "I-SUPPLIER_NAME"
    assert lab["77310"] == "B-INVOICE_NO" and lab["NORTHWIND"] == "B-BUYER_NAME"


def test_page_words_and_where_each_value_was_read():
    p = extract_all(build(["KEDAI LAIN SDN BHD", "Invoice No: INV-9",
                           [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
                           [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
                           [("TOTAL", 40), right("5.00", 760)]], page_width=800))
    words = p["page"]["words"]
    assert all(len(w) == 5 for w in words)
    assert [words[i][0] for i in p["field_words"]["invoice_number"]] == ["INV-9"]
    tot = p["field_words"]["total_payable"]
    assert words[tot[-1]][0] == "5.00" and words[tot[-1] - 1][0] == "TOTAL"
    assert {words[i][0] for i in p["item_words"][0]["description"]} == {"MILO"}


def test_unknown_page_is_not_mistaken_for_a_learned_layout():
    p = extract_all(form(**FIRST), keep_snapshot=True)
    _correct_first(p)
    other = extract_all(build(["KEDAI LAIN SDN BHD", "Invoice No: INV-9",
                               [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
                               [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
                               [("TOTAL", 40), right("5.00", 760)]], page_width=800))
    assert other["learning"]["template"] == ""
    assert _v(other, "invoice_number") == "INV-9"


def test_forget_template_undoes_a_layout():
    p = extract_all(form(**FIRST), keep_snapshot=True)
    _correct_first(p)
    assert learning.forget_template("name:contoso traders") is True
    assert extract_all(form(**SECOND))["learning"]["template"] == ""


# ── the API the review screen uses ──────────────────────────────────────────
def _png(text_rows):
    import cv2
    import numpy as np
    img = np.full((60 + 40 * len(text_rows), 700, 3), 255, np.uint8)
    for i, t in enumerate(text_rows):
        cv2.putText(img, t, (20, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()


def test_extract_with_page_and_corrections_with_words():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    png = _png(["KEDAI MAJU SDN BHD", "Docket: A-88213", "MILO 1KG    1    25.00", "TOTAL      25.00"])
    r = c.post("/extract?page=true", files={"file": ("r.png", png, "image/png")}).json()
    page = r["page"]
    assert page["image"].startswith("data:image/jpeg;base64,") and page["words"]
    assert "field_words" in page and "item_words" in page
    ids = [i for i, w in enumerate(page["words"]) if w[0] in ("A-88213",)]
    if not ids:
        pytest.skip("OCR did not read the docket number on this machine")
    res = c.post("/corrections", json={
        "extraction_id": r["extraction_id"], "supplier_name": "KEDAI MAJU SDN BHD",
        "fields": {"invoice_number": {"extracted": r["fields"]["invoice_number"]["value"],
                                      "corrected": "A-88213", "words": ids}}, "items": []}).json()
    assert res["layout_learning"] == "ok"
    assert any(f["field"] == "invoice_number" and f["pointed"] for f in res["layout_learned"]["fields"])
    assert "review" in c.get("/debug/review").text.lower()
    assert c.post("/learning/forget-template", json={"key": "name:kedai maju"}).json()["removed"] is True


# ── a layout is learned from its FIXED words, never from another value ─────
def billed(buyer: str, phone: str, number: str, day: str, total: str):
    """A template invoice: the customer block under "Billed to:" (name, phone,
    address), the number and a RIGHT-ALIGNED date in the other column."""
    return build([
        [("J/S", 90), ("Invoice", 660)],
        [("Billed to:", 93), right(f"Invoice No. {number}", 900)],
        [(buyer, 93), right(day, 900)],
        [(phone, 93)],
        [("456 Sample Rd., Any City, ST 54321", 93)],
        [("Item", 90), ("Quantity", 460), ("Unit Price", 600), ("Total", 805)],
        [("Linen Shirt", 90), ("2", 465), ("$95", 598), right("$190", 860)],
        [("Total", 600), right(f"${total}", 860)],
        [("PAYMENT INFORMATION", 95)],
        [("Account Name: Juliana Silva", 95)],
        [("Account No: 987-654-3210", 95)],
    ], page_width=990)


def _teach_phone(p, phone_text):
    """The review screen's save: every field confirmed, the phone pointed at."""
    snap = learning.load_snapshot(p["extraction_id"])
    marks = dict(p["field_words"])
    marks["supplier_phone"] = _ids(p, phone_text)
    final = {k: p["fields"][k]["value"] for k in marks if k in p["fields"]}
    final["supplier_phone"] = phone_text
    return learning.learn(snap, final, _v(p, "supplier_name"), marks, [])


def test_a_value_is_never_anchored_to_another_value():
    first = extract_all(billed("Estelle Darcy", "+123-456-7890", "12345", "30 July 2025", "190"),
                        keep_snapshot=True)
    assert _v(first, "supplier_phone") is None                  # no "Tel:" label: the rules cannot know
    learned = _teach_phone(first, "+123-456-7890")
    rels = {f["field"]: (f["rel"], f["anchor"]) for f in learned["fields"]}
    # under the HEADING, two lines down: not "under Estelle Darcy", which the
    # next invoice does not print
    assert rels["supplier_phone"] == ("above", "billed to")
    assert rels["issue_date"] == ("above", "invoice no")        # a label beside a value is still a label
    assert "payment_mode" not in rels                           # a code, not text on the page

    nxt = extract_all(billed("Marcus Lee", "+123-456-7891", "12378", "14 November 2026", "190"))
    assert _v(nxt, "supplier_phone") == "+123-456-7891"         # THIS invoice's number, as printed
    assert nxt["fields"]["supplier_phone"]["source"] == "template"
    assert _v(nxt, "buyer_name") == "Marcus Lee"
    assert _v(nxt, "issue_date") == "2026-11-14"                # right-aligned: a longer date starts further left
    assert "template" in nxt["fields"]["issue_date"]["source"]
    assert "payment_mode" not in nxt["learning"]["template_fields"]


def test_an_earlier_documents_value_is_not_filled_in():
    """Nothing printed where the layout says the phone is: the field stays
    empty. Last invoice's number is not this invoice's."""
    from app.main import app
    from fastapi.testclient import TestClient
    first = extract_all(billed("Estelle Darcy", "+123-456-7890", "12345", "30 July 2025", "190"),
                        keep_snapshot=True)
    _teach_phone(first, "+123-456-7890")
    TestClient(app).post("/corrections", json={
        "supplier_name": "Juliana Silva",
        "fields": {"supplier_phone": {"extracted": None, "corrected": "+123-456-7890"}}, "items": []})
    r = billed("Marcus Lee", "x", "12378", "14 November 2026", "190")
    r.lines[:] = [l for l in r.lines if l.text != "x"]
    r.words[:] = [w for w in r.words if w.text != "x"]
    nxt = extract_all(r)
    assert _v(nxt, "supplier_phone") is None
