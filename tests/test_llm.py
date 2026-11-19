"""
Local LLM fallback (app/llm.py).  Run:  python -m pytest -q tests/test_llm.py

No real model is needed: a fake client stands in for Llama 3.2, and a tiny
fake Ollama server checks the HTTP request the real client sends. What is
tested is the part that protects the invoice: the LLM may only fill gaps
with values PRINTED on the page, never overwrite the rules, and never decide
an amount. Suppliers and numbers are fictional.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import llm  # noqa: E402
from app.extract import extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402


class FakeLLM:
    model = "fake-llama"

    def __init__(self, answer: dict | Exception):
        self.answer, self.calls = answer, 0

    def extract(self, lines, timeout=None):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    monkeypatch.delenv("LLM_MODE", raising=False)
    yield
    llm.set_llm(None)


def odd_receipt():
    """The rules read the totals but not the invoice number ("Ref Code") or the date ("On")."""
    return build([
        "KEDAI RUNCIT MAJU SDN BHD",
        "12 Jalan Contoh, 47300 Petaling Jaya",
        "Ref Code 50021",
        "On 3rd January 2025",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO 1KG", 40), ("1", 430), right("25.00", 620), right("25.00", 760)],
        [("GARDENIA BREAD", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
        [("TOTAL", 40), right("30.00", 760)],
    ], page_width=800)


def _v(p, k):
    return p["fields"][k]["value"]


def test_off_by_default_and_never_called():
    p = extract_all(odd_receipt())
    assert p["llm"] == {"used": False, "choice": "off"}


def test_fills_a_missing_field_with_a_value_printed_on_the_page():
    before = extract_all(odd_receipt())
    assert _v(before, "invoice_number") is None                 # the rules miss "Ref Code 50021"
    llm.set_llm(FakeLLM({"invoice_number": "50021", "supplier_name": "KEDAI RUNCIT MAJU SDN BHD",
                         "total_payable": 30.0}))
    p = extract_all(odd_receipt())
    f = p["fields"]["invoice_number"]
    # printed after "Ref Code": label evidence -> 80 (quick check, still below auto-accept)
    assert f["value"] == "50021" and f["source"] == "llm" and f["confidence"] == 80
    assert "invoice_number" in [x["field"] for x in p["llm"]["filled"]]
    assert "supplier_name" in p["llm"]["agree"] and "total_payable" in p["llm"]["agree"]


def test_an_invented_value_is_rejected():
    llm.set_llm(FakeLLM({"invoice_number": "INV-99999", "tin": "C99999999090", "total_payable": 31.0}))
    p = extract_all(odd_receipt())
    rejected = {r["field"] for r in p["llm"]["rejected"]}
    assert {"invoice_number", "tin", "total_payable"} <= rejected
    assert _v(p, "invoice_number") != "INV-99999" and _v(p, "tin") != "C99999999090"
    assert _v(p, "total_payable") == "30.00"


def test_a_date_in_another_format_is_recognised_as_printed():
    assert _v(extract_all(odd_receipt()), "issue_date") is None     # "On 3rd January 2025": rules miss it
    llm.set_llm(FakeLLM({"issue_date": "2025-01-03"}))
    p = extract_all(odd_receipt())
    assert "issue_date" not in {r["field"] for r in p["llm"]["rejected"]}
    assert _v(p, "issue_date") == "2025-01-03"


def test_never_overwrites_what_the_rules_read():
    llm.set_llm(FakeLLM({"supplier_name": "12 Jalan Contoh"}))       # printed, but wrong
    p = extract_all(odd_receipt())
    assert _v(p, "supplier_name") == "KEDAI RUNCIT MAJU SDN BHD"
    assert p["llm"]["disagree"][0]["field"] == "supplier_name"


def test_a_different_printed_total_is_a_failed_check_not_a_new_total():
    llm.set_llm(FakeLLM({"total_payable": 25.0}))                    # 25.00 is printed (an item)
    p = extract_all(odd_receipt())
    assert _v(p, "total_payable") == "30.00"
    assert any(c["name"] == "llm_agrees_total_payable" and not c["ok"] for c in p["checks"])


def test_a_confident_receipt_does_not_wait_for_the_llm(monkeypatch):
    fake = FakeLLM({})
    llm.set_llm(fake)
    r = build([
        "KEDAI RUNCIT MAJU SDN BHD", "Reg No: 201901000001", "Invoice No: INV-1001", "Date: 03/01/2025",
        "Time: 10:15", "Bill To: SYARIKAT PELANGGAN SDN BHD",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO 1KG", 40), ("1", 430), right("25.00", 620), right("25.00", 760)],
        [("TOTAL", 40), right("25.00", 760)],
    ], page_width=800)
    p = extract_all(r)
    assert p["llm"]["skipped"] and fake.calls == 0
    monkeypatch.setenv("LLM_MODE", "always")
    extract_all(r)
    assert fake.calls >= 1


def test_ollama_down_or_a_bad_reply_never_breaks_extraction():
    import urllib.error
    for err in (urllib.error.URLError("connection refused"), ValueError("not json")):
        llm.set_llm(FakeLLM(err))
        p = extract_all(odd_receipt())
        assert p["llm"]["used"] is False and "error" in p["llm"]
        assert _v(p, "total_payable") == "30.00"


# ── the real HTTP client, against a fake Ollama ─────────────────────────────
class _FakeOllama(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.seen.append((self.path, body))
        out = {"model": body["model"], "done": True,
               "message": {"role": "assistant", "content": json.dumps({"invoice_number": "QX-50021"})}}
        self._send(out)

    def do_GET(self):
        self._send({"models": [{"name": "llama3.2:latest"}]})

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_ollama():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _FakeOllama.seen = []
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_the_ollama_request_asks_for_json_at_temperature_zero(fake_ollama):
    c = llm.OllamaClient(url=fake_ollama, model="llama3.2", timeout=5)
    assert c.extract(["KEDAI RUNCIT MAJU SDN BHD", "Ref Code QX-50021"]) == {"invoice_number": "QX-50021"}
    path, body = _FakeOllama.seen[0]
    assert path == "/api/chat" and body["stream"] is False
    assert body["options"]["temperature"] == 0
    assert body["format"]["type"] == "object" and "total_payable" in body["format"]["properties"]
    assert "2: Ref Code QX-50021" in body["messages"][1]["content"]
    assert c.status() == {"reachable": True, "model": "llama3.2", "model_downloaded": True}


def test_enabled_from_the_environment(fake_ollama, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("OLLAMA_URL", fake_ollama)
    monkeypatch.setenv("LLM_MODE", "always")
    p = extract_all(odd_receipt())
    assert p["llm"]["used"] is True and p["llm"]["model"] == "llama3.2"


def test_health_reports_the_llm(fake_ollama, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    assert client.get("/health").json()["llm"] == {"enabled": False}
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("OLLAMA_URL", fake_ollama)
    assert client.get("/health").json()["llm"]["reachable"] is True


# ── evidence-based confidence ───────────────────────────────────────────────
def _merge(answer, field_map):
    from app.extract import FieldResult, _model_value
    from app.items import Check
    llm.set_llm(FakeLLM(answer))
    checks = []
    rep = llm.apply(odd_receipt(), field_map, checks, FieldResult, Check, _model_value)
    return rep, field_map


def _fm(**vals):
    from app.extract import FieldResult
    fm = {k: FieldResult(k, None, 0, "anchor", []) for k in llm.TEXT_FIELDS}
    fm.update({k: FieldResult(k, None, 0, "none", []) for k in llm.MONEY_FIELDS})
    for k, (v, c) in vals.items():
        fm[k] = FieldResult(k, v, c, "position", [v])
    return fm


def test_an_unsure_rules_value_is_replaced_when_the_llm_value_is_printed_with_its_label():
    rep, fm = _merge({"invoice_number": "50021"}, _fm(invoice_number=("47300", 60)))
    f = fm["invoice_number"]
    assert (f.value, f.source, f.confidence) == ("50021", "llm", 78.0)
    assert "47300" in f.candidates and rep["replaced"][0]["rules"] == "47300"


def test_a_labelled_llm_value_beats_a_sure_but_unlabelled_rules_value_and_is_checked():
    # The rules took the postcode "47300" as the invoice number (sure, 90, no label);
    # the LLM read "50021" after "Ref Code". Evidence wins, but below the review line.
    rep, fm = _merge({"invoice_number": "50021"}, _fm(invoice_number=("47300", 90)))
    f = fm["invoice_number"]
    assert f.value == "50021" and f.confidence == llm.CONTESTED_CONF < llm.UNSURE_BELOW
    assert "47300" in f.candidates                       # still a choice in the review
    assert rep["replaced"][0]["why"].startswith("printed beside its label")


def test_a_value_you_taught_is_never_replaced():
    from app.extract import FieldResult
    fm = _fm()
    fm["invoice_number"] = FieldResult("invoice_number", "47300", 90, "template", ["47300"])
    rep, fm = _merge({"invoice_number": "50021"}, fm)
    assert fm["invoice_number"].value == "47300" and fm["invoice_number"].confidence == 90
    assert rep["disagree"][0]["why"] == "learned from your corrections" and not rep["replaced"]


def test_two_unlabelled_readings_keep_the_rules_but_ask_you_to_check():
    # "MILO 1KG" and "GARDENIA BREAD" are both printed, neither beside a buyer label.
    rep, fm = _merge({"buyer_name": "GARDENIA BREAD"}, _fm(buyer_name=("MILO 1KG", 88)))
    f = fm["buyer_name"]
    assert f.value == "MILO 1KG" and f.confidence < llm.UNSURE_BELOW
    assert "GARDENIA BREAD" in f.candidates and rep["disagree"][0]["kept"] == "rules"


def test_a_printed_value_without_a_label_is_filled_lower():
    # "MILO 1KG" is printed, but nothing on the page labels it a buyer name
    rep, fm = _merge({"buyer_name": "MILO 1KG"}, _fm())
    assert fm["buyer_name"].confidence == 70.0
    assert rep["filled"][0]["label_evidence"] is False


# ── a model that can see gets the page picture ─────────────────────────────
def test_page_image_goes_to_a_vision_model_only():
    import numpy as np
    from app import llm
    from app.extract import extract_all
    from tests.helpers import build, right

    class Seeing:
        model = "vision-test"
        got = "never called"

        def __init__(self, sees): self.sees = sees
        def vision(self): return self.sees

        def extract(self, lines, image_b64=None, timeout=None):
            self.got = image_b64
            return {"invoice_number": "INV-9"}

    def page():
        r = build(["KEDAI LAIN SDN BHD", "Ref INV-9",
                   [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
                   [("TOTAL", 40), right("5.00", 760)]], page_width=800)
        r.image = np.full((300, 800, 3), 255, np.uint8)
        return r

    for sees in (True, False):
        c = Seeing(sees)
        llm.set_llm(c)
        try:
            p = extract_all(page())
        finally:
            llm.set_llm(None)
        assert p["llm"]["used"] and p["llm"]["image_sent"] is sees
        assert bool(c.got) is sees                           # base64 JPEG for the seeing model, nothing otherwise
    # the picture changes what the model may notice, not what is accepted:
    # a value must still be printed on the page
    assert llm.on_page("invoice_number", "INV-9", ["Ref INV-9"]) and not llm.on_page("invoice_number", "INV-77", ["Ref INV-9"])


def test_each_pdf_page_is_its_own_picture(monkeypatch):
    """A three-page digital PDF: the vision model gets three readable pictures,
    not one tall strip squeezed to 1280 px (about 300 px wide)."""
    import base64
    import cv2
    import fitz
    import numpy as np
    from fastapi.testclient import TestClient
    from app import llm
    from app.main import app

    doc = fitz.open()
    for n, text in enumerate(["KEDAI LAIN SDN BHD\nInvoice No: INV-9\nMILO 1 5.00 5.00",
                              "MILO 1 5.00 5.00", "TOTAL 15.00"]):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 80), text, fontsize=12)
    pdf = doc.tobytes()

    class Seeing:
        model = "vision-test"
        got = None
        def vision(self): return True
        def extract(self, lines, image_b64=None, timeout=None):
            self.got = image_b64
            return {}

    c = Seeing()
    llm.set_llm(c)
    monkeypatch.setenv("LLM_MODE", "always")
    try:
        r = TestClient(app).post("/extract", files={"file": ("i.pdf", pdf, "application/pdf")}).json()
    finally:
        llm.set_llm(None)
    assert r["llm"]["images_sent"] == 3 and isinstance(c.got, list) and len(c.got) == 3
    for b in c.got:                                       # each one a whole, readable A4 page
        img = cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        assert 1.3 < h / w < 1.5 and w >= 800


def test_long_documents_send_the_first_pages_and_the_last():
    from app import llm
    pages = [f"p{i}" for i in range(1, 8)]
    assert llm.pick_pages(pages, 3) == ["p1", "p2", "p7"]   # header pages + the totals page
    assert llm.pick_pages(pages[:2], 3) == ["p1", "p2"]
    assert llm.pick_pages("one", 3) == ["one"]


# ── "null" as text, and one value per field ────────────────────────────────
def test_null_written_as_text_is_no_answer():
    from app import llm
    from app.extract import extract_all
    from tests.helpers import build, right

    class Wordy:
        model = "wordy"
        def extract(self, lines, image_b64=None, timeout=None):
            return {"supplier_name": "null", "tin": "None", "issue_time": "", "invoice_number": "INV-9",
                    "total_payable": "null"}

    llm.set_llm(Wordy())
    try:
        p = extract_all(build(["KEDAI LAIN SDN BHD", "Ref INV-9",
                               [("MILO", 40), ("1", 430), right("5.00", 620), right("5.00", 760)],
                               [("TOTAL", 40), right("5.00", 760)]], page_width=800))
    finally:
        llm.set_llm(None)
    assert p["llm"]["rejected"] == []                     # nothing reported as an invented value


def test_the_buyers_phone_is_never_given_to_the_supplier():
    from app import llm
    from app.extract import extract_all
    from tests.helpers import build, right

    class Confused:                                       # what a model trained on shop receipts did
        model = "confused"
        def extract(self, lines, image_b64=None, timeout=None):
            return {"supplier_phone": "+123-456-7891", "buyer_name": "Marcus Lee"}

    r = build([[("Billed to:", 93), ("Invoice No. 12378", 700)], [("Marcus Lee", 93)], [("+123-456-7891", 93)],
               [("Item", 90), ("Quantity", 460), ("Unit Price", 600), ("Total", 805)],
               [("Linen Shirt", 90), ("2", 465), ("$95", 598), right("$190", 860)],
               [("Total", 600), right("$190", 860)]], page_width=990)
    llm.set_llm(Confused())
    try:
        p = extract_all(r)
    finally:
        llm.set_llm(None)
    assert p["fields"]["buyer_phone"]["value"] == "+123-456-7891"
    assert p["fields"]["supplier_phone"]["value"] is None
    assert any(x["field"] == "supplier_phone" and "buyer_phone" in x["why"] for x in p["llm"]["rejected"])


def test_an_address_is_printed_when_every_part_is():
    from app import llm
    page = ["Bill To:", "8 Jalan Lain", "50450 Kuala Lumpur"]
    assert llm.on_page("buyer_address", "8 Jalan Lain, 50450 Kuala Lumpur", page)
    assert not llm.on_page("buyer_address", "8 Jalan Lain, 50450 Shah Alam", page)


# ── Time budget (/extract never outlasts the backend's wait) ─────────────────
def test_llm_is_skipped_when_the_read_has_used_up_its_time(monkeypatch):
    import time as _t
    calls = []

    class Fake:
        model = "fake"; timeout = 90
        def vision(self): return False
        def extract(self, lines, image_b64=None, timeout=None):
            calls.append(timeout); return {}

    monkeypatch.setattr(llm, "get_llm", lambda: Fake())
    monkeypatch.setattr(llm, "should_run", lambda *a: True)
    result = type("R", (), {"lines": [], "image": None})()
    try:
        llm.set_deadline(_t.perf_counter() + 3)          # less than MIN_LLM_SECONDS left
        report = llm.apply(result, {}, [], None, None, lambda f, v: v)
        assert report["used"] is False and "no time left" in report["skipped"]
        assert calls == []

        llm.set_deadline(_t.perf_counter() + 40)         # time left: the call gets at most that
        llm.apply(result, {}, [], None, None, lambda f, v: v)
        assert calls and calls[0] <= 38
    finally:
        llm.set_deadline(None)


def test_a_model_that_runs_out_of_time_does_not_fail_the_read(monkeypatch):
    class Slow:
        model = "slow"; timeout = 90
        def vision(self): return False
        def extract(self, lines, image_b64=None, timeout=None):
            raise TimeoutError("timed out")

    monkeypatch.setattr(llm, "get_llm", lambda: Slow())
    monkeypatch.setattr(llm, "should_run", lambda *a: True)
    result = type("R", (), {"lines": [], "image": None})()
    try:
        llm.set_deadline(None)
        import time as _t
        llm.set_deadline(_t.perf_counter() + 30)
        report = llm.apply(result, {}, [], None, None, lambda f, v: v)
        assert report["used"] is False and "returned without it" in report["error"]
    finally:
        llm.set_deadline(None)
