"""End-to-end API tests: /extract on the bundled samples, /corrections learning loop."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Isolated learning store for the test run
_tmp = tempfile.mkdtemp()
os.environ["LEARNING_STORE"] = os.path.join(_tmp, "learning.json")

from fastapi.testclient import TestClient  # noqa: E402

from app import memory  # noqa: E402
from app.main import app  # noqa: E402

memory._store = None
client = TestClient(app)
SAMPLES = ROOT / "samples"


def _extract(name: str, ct: str) -> dict:
    with open(SAMPLES / name, "rb") as f:
        r = client.post("/extract", files={"file": (name, f, ct)})
    assert r.status_code == 200, r.text
    return r.json()


def test_health():
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["classifier_loaded"] and j["codes"] == 45


@pytest.mark.skipif(not (SAMPLES / "caring_receipt.jpeg").exists(), reason="sample missing")
def test_extract_caring_receipt_end_to_end():
    j = _extract("caring_receipt.jpeg", "image/jpeg")
    assert j["fields"]["supplier_name"]["value"] == "Caring Pharmacy Sdn Bhd"
    assert len(j["items"]) == 7
    assert j["items"][0]["description"].startswith("DESLY INTENSIVE HYDRATING AQUA GEL")
    assert j["items"][2]["discount_amount"] == 6.99 and j["items"][2]["total_excluding_tax"] == 62.91
    assert j["summary"]["total_payable"] == 495.75
    assert all(c["ok"] for c in j["checks"])
    assert all(i["classification_code"] == "022" for i in j["items"])


@pytest.mark.skipif(not (SAMPLES / "watsons.png").exists(), reason="sample missing")
def test_extract_watsons_end_to_end():
    j = _extract("watsons.png", "image/png")
    it = {i["line_number"]: i for i in j["items"]}
    assert len(it) == 5
    assert it[2]["discount_amount"] == 22.80 and it[2]["total_excluding_tax"] == 0.10
    assert it[3]["discount_rate"] == 20.0 and it[3]["total_excluding_tax"] == 18.0
    assert j["summary"]["subtotal"] == 59.0 and j["summary"]["item_count"] == 5
    assert j["fields"]["payment_mode"]["value"] == "03"
    assert j["fields"]["registration_no"]["value"] == "289892V"


@pytest.mark.skipif(not (SAMPLES / "invoice_testing.png").exists(), reason="sample missing")
def test_extract_formal_invoice_end_to_end():
    j = _extract("invoice_testing.png", "image/png")
    assert len(j["items"]) == 3 and j["unparsed_items"] == []
    for i in j["items"]:
        assert i["quantity"] == 1.0 and i["unit_price"] == 85.0 and i["total_excluding_tax"] == 85.0
        assert "Eames Chair" in i["description"]
    assert j["summary"]["total_payable"] == 255.0 and j["summary"]["total_tax_amount"] == 0.0
    assert j["fields"]["invoice_number"]["value"] == "IV-00036"
    assert j["fields"]["tin"]["value"] == "C43536454544"
    assert j["fields"]["supplier_name"]["value"] == "Testing Company Sdn Bhd"


def test_corrections_are_learned_immediately():
    # Before: a generic line at an unknown supplier is Others
    before = client.post("/classify", json={"description": "MONTHLY FEE", "supplier_name": "Pusat Tuisyen Bestari"}).json()
    r = client.post("/corrections", json={
        "document_id": "inv_1",
        "supplier_name": "Pusat Tuisyen Bestari Sdn Bhd",
        "fields": {"tin": {"extracted": None, "corrected": "C9876543210"},
                   "sst": {"extracted": None, "corrected": "W10-1111-22000033"}},
        "items": [{"description": "MONTHLY FEE", "extracted_code": before["code"], "corrected_code": "010"}],
    })
    assert r.status_code == 200 and r.json()["status"] == "ok"
    after = client.post("/classify", json={"description": "Monthly fee", "supplier_name": "PUSAT TUISYEN BESTARI"}).json()
    assert after["code"] == "010" and after["source"] == "memory"
    # global (supplier-less) lookup also works, at slightly lower confidence
    glob = client.post("/classify", json={"description": "MONTHLY FEE"}).json()
    assert glob["code"] == "010"
    # supplier profile remembered
    stats = client.get("/learning/stats").json()
    assert stats["suppliers"] == 1 and stats["classification_entries"] >= 2
    csv_text = client.get("/corrections/export").text
    assert "MONTHLY FEE,010" in csv_text


def test_supplier_memory_fills_missing_tin(monkeypatch):
    """Filling a field from an EARLIER document's value is off by default (the
    service reads the page and learns layouts; master data is Node's), and
    still available with SUPPLIER_MEMORY=1."""
    from app.extract import extract_all
    from tests.helpers import build, right
    client.post("/corrections", json={
        "supplier_name": "Kedai Runcit Ah Seng",
        "fields": {"tin": {"extracted": None, "corrected": "C1122334455"}},
        "items": [],
    })
    r = build([
        "KEDAI RUNCIT AH SENG",
        [("MILO 1KG", 40), right("1", 470), right("15.90", 620), right("15.90", 760)],
        [("Total", 40), right("15.90", 760)],
    ])
    assert extract_all(r)["fields"]["tin"]["value"] is None          # default: nothing remembered is filled in
    monkeypatch.setenv("SUPPLIER_MEMORY", "1")
    p = extract_all(r)
    assert p["fields"]["tin"]["value"] == "C1122334455" and p["fields"]["tin"]["source"] == "memory"


def test_response_always_carries_the_document_code_hint():
    """A fixed response shape: `document_code_hint` is always there, null for
    an ordinary invoice, a code for a consolidated / self-billed / e-commerce one."""
    import cv2
    import numpy as np

    def png(rows):
        img = np.full((60 + 40 * len(rows), 700, 3), 255, np.uint8)
        for i, t in enumerate(rows):
            cv2.putText(img, t, (20, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        return cv2.imencode(".png", img)[1].tobytes()

    r = client.post("/extract", files={"file": ("r.png", png(["KEDAI MAJU SDN BHD", "MILO 1KG  1  25.00",
                                                              "TOTAL  25.00"]), "image/png")}).json()
    assert "document_code_hint" in r and r["document_code_hint"] is None
    assert "buyer_phone" in r["fields"]
