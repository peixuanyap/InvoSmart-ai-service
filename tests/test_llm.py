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

    def extract(self, lines):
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
    assert p["llm"] == {"used": False}


def test_fills_a_missing_field_with_a_value_printed_on_the_page():
    before = extract_all(odd_receipt())
    assert _v(before, "invoice_number") is None                 # the rules miss "Ref Code 50021"
    llm.set_llm(FakeLLM({"invoice_number": "50021", "supplier_name": "KEDAI RUNCIT MAJU SDN BHD",
                         "total_payable": 30.0}))
    p = extract_all(odd_receipt())
    f = p["fields"]["invoice_number"]
    assert f["value"] == "50021" and f["source"] == "llm" and f["confidence"] < 75   # always reviewed
    assert "invoice_number" in p["llm"]["filled"]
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
