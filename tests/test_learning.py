"""
Learning layouts from corrections.  Run:  python -m pytest -q tests/test_learning.py

Each test is the real sequence: a receipt the rules misread -> the user saves
the right values -> the NEXT receipt from that supplier (different amounts,
same layout) comes out right. Suppliers and numbers are fictional.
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
    memory._store = memory.LearningStore(tmp_path / "learning.json", tmp_path / "corrections.jsonl")
    yield
    memory._store = None


def kedai(reg="201901000001", name="KEDAI RUNCIT MAJU SDN BHD", sub="30.00", tip="2.00", total="32.00",
          paid="50.00", change="18.00", docket="A-88213", label="Grand Sum"):
    """A shop whose bill uses words no rule knows: 'Service Tip', 'Grand Sum', 'Docket'."""
    a, b = float(sub) * 5 / 6, float(sub) / 6
    return build([
        name,
        f"Reg No: {reg}",
        "12 Jalan Contoh, 47300 Petaling Jaya",
        f"Docket: {docket}",
        "Date: 03/01/2025",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO 1KG", 40), ("1", 430), right(f"{a:.2f}", 620), right(f"{a:.2f}", 760)],
        [("GARDENIA BREAD", 40), ("1", 430), right(f"{b:.2f}", 620), right(f"{b:.2f}", 760)],
        [("Subtotal", 40), right(sub, 760)],
        [("Service Tip", 40), right(tip, 760)],
        [(label, 40), right(total, 760)],
        [("Cash Tendered", 40), right(paid, 760)],
        [("Change", 40), right(change, 760)],
    ], page_width=800)


def _v(p, k):
    return p["fields"][k]["value"]


def _save(payload, final: dict, supplier: str):
    """What Node sends on save: every field's final value."""
    snap = learning.load_snapshot(payload["extraction_id"])
    return learning.learn(snap, final, supplier)


def test_rules_alone_misread_this_layout():
    p = extract_all(kedai())
    assert _v(p, "total_payable") != "32.00" or _v(p, "charge_amount") != "2.00" or _v(p, "invoice_number") != "A-88213"


def test_a_correction_teaches_the_next_receipt_from_that_supplier():
    first = extract_all(kedai(), keep_snapshot=True)
    learned = _save(first, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                            "total_payable": "32.00", "charge_amount": "2.00", "subtotal": "30.00",
                            "invoice_number": "A-88213", "issue_date": "2025-01-03"},
                    "KEDAI RUNCIT MAJU SDN BHD")
    assert {"label": "grand sum", "family": "total"} in learned["labels"]
    assert {"label": "service tip", "family": "charge"} in learned["labels"]
    assert any(f["field"] == "invoice_number" and f["anchor"] == "docket" and f["rel"] == "left"
               for f in learned["fields"])

    nxt = extract_all(kedai(sub="12.00", tip="1.00", total="13.00", paid="20.00", change="7.00", docket="A-90001"))
    assert _v(nxt, "total_payable") == "13.00"
    assert _v(nxt, "charge_amount") == "1.00"
    assert _v(nxt, "invoice_number") == "A-90001"
    assert nxt["fields"]["invoice_number"]["source"] == "template" or "template" in nxt["fields"]["invoice_number"]["source"]
    assert all(c["ok"] for c in nxt["checks"]), nxt["checks"]
    assert "grand sum" in nxt["learning"]["labels_applied"]


def test_one_suppliers_labels_do_not_leak_to_another():
    first = extract_all(kedai(), keep_snapshot=True)
    _save(first, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                  "total_payable": "32.00", "charge_amount": "2.00"}, "KEDAI RUNCIT MAJU SDN BHD")
    other = extract_all(kedai(reg="201801999999", name="SYARIKAT LAIN SDN BHD", sub="12.00", tip="1.00",
                              total="13.00", paid="20.00", change="7.00"))
    assert "grand sum" not in other["learning"]["labels_applied"]


def test_a_label_confirmed_at_several_suppliers_becomes_global():
    shops = [("201901000001", "KEDAI SATU SDN BHD"), ("201901000002", "KEDAI DUA SDN BHD"),
             ("201901000003", "KEDAI TIGA SDN BHD")]
    for reg, name in shops:
        p = extract_all(kedai(reg=reg, name=name), keep_snapshot=True)
        _save(p, {"supplier_name": name, "registration_no": reg, "total_payable": "32.00"}, name)
    assert learning.learned_labels([]).get("grand sum") == "total"
    new_shop = extract_all(kedai(reg="201901000009", name="KEDAI BARU SDN BHD", sub="12.00", tip="1.00",
                                 total="13.00", paid="20.00", change="7.00"))
    assert _v(new_shop, "total_payable") == "13.00"


def test_one_supplier_alone_never_makes_a_global_label():
    for _ in range(3):
        p = extract_all(kedai(), keep_snapshot=True)
        _save(p, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                  "total_payable": "32.00"}, "KEDAI RUNCIT MAJU SDN BHD")
    assert "grand sum" not in learning.learned_labels([])


def test_supplier_recognised_by_registration_when_ocr_garbles_the_name():
    first = extract_all(kedai(), keep_snapshot=True)
    _save(first, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                  "total_payable": "32.00"}, "KEDAI RUNCIT MAJU SDN BHD")
    nxt = extract_all(kedai(name="KEDAl RUNC1T MAJU SDN BHD"))          # OCR misread
    assert _v(nxt, "supplier_name") == "KEDAI RUNCIT MAJU SDN BHD"


def test_a_summed_discount_teaches_each_of_its_lines():
    def shop(v1, v2, total):
        sub = 50.00
        return build([
            "KEDAI DISKAUN SDN BHD", "Reg No: 201901000077",
            [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
            [("BERAS 5KG", 40), ("1", 430), right("50.00", 620), right("50.00", 760)],
            [("Subtotal", 40), right(f"{sub:.2f}", 760)],
            [("Member Burn", 40), right(f"-{v1}", 760)],
            [("Kupon Kedai", 40), right(f"-{v2}", 760)],
            [("Amount Settled", 40), right(total, 760)],
        ], page_width=800)
    p = extract_all(shop("1.50", "3.00", "45.50"), keep_snapshot=True)
    learned = _save(p, {"supplier_name": "KEDAI DISKAUN SDN BHD", "registration_no": "201901000077",
                        "discount_amount": "4.50", "total_payable": "45.50"}, "KEDAI DISKAUN SDN BHD")
    fams = {l["label"]: l["family"] for l in learned["labels"]}
    assert fams.get("member burn") == "discount" and fams.get("kupon kedai") == "discount"
    assert fams.get("amount settled") == "total"


def test_an_amount_on_several_lines_is_not_learned_from():
    p = extract_all(kedai(sub="32.00", tip="0.00", total="32.00", paid="32.00", change="0.00"), keep_snapshot=True)
    learned = _save(p, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                        "total_payable": "32.00"}, "KEDAI RUNCIT MAJU SDN BHD")
    assert not any(l["family"] == "total" for l in learned["labels"])


def test_forget_undoes_a_learned_label():
    first = extract_all(kedai(), keep_snapshot=True)
    _save(first, {"supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "registration_no": "201901000001",
                  "total_payable": "32.00"}, "KEDAI RUNCIT MAJU SDN BHD")
    assert learning.forget_label("Grand Sum") is True
    nxt = extract_all(kedai(sub="12.00", tip="1.00", total="13.00", paid="20.00", change="7.00"))
    assert "grand sum" not in nxt["learning"]["labels_applied"]


def test_corrections_endpoint_learns_from_the_extraction_id():
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    first = extract_all(kedai(), keep_snapshot=True)
    r = client.post("/corrections", json={
        "supplier_name": "KEDAI RUNCIT MAJU SDN BHD", "extraction_id": first["extraction_id"],
        "fields": {"total_payable": {"extracted": _v(first, "total_payable"), "corrected": "32.00"},
                   "registration_no": {"extracted": "201901000001", "corrected": None},
                   "invoice_number": {"extracted": _v(first, "invoice_number"), "corrected": "A-88213"}},
        "items": []}).json()
    assert r["layout_learning"] == "ok"
    assert {"label": "grand sum", "family": "total"} in r["layout_learned"]["labels"]
    # without an id the rest of /corrections still works, layout learning is skipped
    r2 = client.post("/corrections", json={"supplier_name": "X SDN BHD", "fields": {}, "items": []}).json()
    assert r2["status"] == "ok" and r2["layout_learning"].startswith("skipped")
    labels = client.get("/learning/labels").json()
    assert any("grand sum" in s["labels"] for s in labels["suppliers"].values())
    assert client.post("/learning/forget", json={"label": "Grand Sum"}).json()["removed"] is True


def test_a_bad_extraction_id_is_rejected_safely():
    assert learning.load_snapshot("../../etc/passwd") is None
    assert learning.load_snapshot("0" * 32) is None
