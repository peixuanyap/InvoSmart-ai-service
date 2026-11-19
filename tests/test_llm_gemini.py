"""
Optional Gemini fallback (app/llm_gemini.py).  Run:  python -m pytest -q tests/test_llm_gemini.py

No Google account, key or quota is used: a small fake Gemini server on
localhost answers as each test tells it to (an answer, a 429 with Google's
error details, a 404, a 401 ...). What is tested: the request Google gets,
the model fallback and the resting of a tired model, that a wrong key stops
at once, that the key is never shown, and that no answer from Gemini never
breaks a receipt. Suppliers and numbers are fictional.
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import llm  # noqa: E402
from app.extract import extract_all  # noqa: E402
from app.llm_gemini import GeminiClient, GeminiError, next_pacific_midnight, rest_after_quota  # noqa: E402
from tests.helpers import build, right  # noqa: E402

KEY = "test-key-not-real-123"


# ── a fake Gemini server ────────────────────────────────────────────────────
def _quota_error(daily: bool, delay: str = "21s") -> tuple[int, dict]:
    qid = "GenerateRequestsPerDayPerProjectPerModel-FreeTier" if daily else "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
    return 429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota.",
                           "details": [
                               {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                                                "quotaId": qid}]},
                               {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}}


def _answer(obj: dict, fenced: bool = False) -> tuple[int, dict]:
    text = json.dumps(obj)
    if fenced:
        text = f"```json\n{text}\n```"
    return 200, {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}


class _Fake(BaseHTTPRequestHandler):
    script: dict = {}          # model -> list of (status, body), used in turn (last one repeats)
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = self.path.split("/models/")[1].split(":")[0]
        _Fake.seen.append({"model": model, "path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
        steps = _Fake.script.get(model) or [(404, {"error": {"code": 404, "message": f"models/{model} is not found"}})]
        status, out = steps.pop(0) if len(steps) > 1 else steps[0]
        data = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def gemini(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.script, _Fake.seen = {}, []
    GeminiClient._resting.clear()
    monkeypatch.setenv("GEMINI_URL", f"http://127.0.0.1:{srv.server_port}/v1beta")
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("GEMINI_MODELS", "model-a,model-b")
    monkeypatch.delenv("LLM_SEND_IMAGE", raising=False)
    monkeypatch.delenv("LLM_VISION", raising=False)
    yield _Fake
    srv.shutdown()
    GeminiClient._resting.clear()


# ── the request and the answer ──────────────────────────────────────────────
def test_the_request_google_receives(gemini):
    gemini.script = {"model-a": [_answer({"invoice_number": "QX-50021"})]}
    out = GeminiClient().extract(["INVOICE No: QX-50021", "TOTAL 30.00"], image_b64=["AAAA", "BBBB"])
    assert out == {"invoice_number": "QX-50021"}
    req = gemini.seen[0]
    assert req["model"] == "model-a" and req["path"].endswith("/models/model-a:generateContent")
    assert req["key"] == KEY                                    # in a header, never in the URL
    assert KEY not in req["path"]
    b = req["body"]
    assert b["generationConfig"]["temperature"] == 0
    assert b["generationConfig"]["responseMimeType"] == "application/json"
    assert "invoice_number" in b["generationConfig"]["responseJsonSchema"]["properties"]
    parts = b["contents"][0]["parts"]
    assert "QX-50021" in parts[0]["text"] and "2 pictures" in parts[0]["text"]
    assert [p["inline_data"]["data"] for p in parts[1:]] == ["AAAA", "BBBB"]
    assert b["systemInstruction"]["parts"][0]["text"] == llm.VISION_PROMPT


def test_text_only_when_pictures_are_not_to_be_sent(gemini, monkeypatch):
    monkeypatch.setenv("LLM_SEND_IMAGE", "0")
    gemini.script = {"model-a": [_answer({})]}
    c = GeminiClient()
    assert c.vision() is False
    c.extract(["TOTAL 30.00"], image_b64="AAAA")
    parts = gemini.seen[0]["body"]["contents"][0]["parts"]
    assert len(parts) == 1 and "inline_data" not in parts[0]
    assert gemini.seen[0]["body"]["systemInstruction"]["parts"][0]["text"] == llm.SYSTEM_PROMPT


def test_a_fenced_answer_is_still_read(gemini):
    gemini.script = {"model-a": [_answer({"buyer_name": "SYARIKAT PELANGGAN SDN BHD"}, fenced=True)]}
    assert GeminiClient().chat_json("sys", "user", {"type": "object"}) == {"buyer_name": "SYARIKAT PELANGGAN SDN BHD"}


def test_a_model_that_rejects_the_schema_is_asked_again_in_plain_json(gemini):
    gemini.script = {"model-a": [(400, {"error": {"code": 400, "message": "Invalid JSON payload: unknown field responseJsonSchema"}}),
                                 _answer({"invoice_number": "QX-1"})]}
    assert GeminiClient().extract(["x"]) == {"invoice_number": "QX-1"}
    assert [("responseJsonSchema" in s["body"]["generationConfig"]) for s in gemini.seen] == [True, False]


# ── falling back to the next model ──────────────────────────────────────────
def test_out_of_quota_falls_back_to_the_next_model_which_then_answers(gemini):
    gemini.script = {"model-a": [_quota_error(daily=False, delay="21s")], "model-b": [_answer({"invoice_number": "QX-2"})]}
    c = GeminiClient()
    assert c.extract(["x"]) == {"invoice_number": "QX-2"}
    assert c.last_model == "model-b"
    assert [s["model"] for s in gemini.seen] == ["model-a", "model-b"]
    # The next receipt goes straight to model-b: model-a is resting.
    GeminiClient().extract(["y"])
    assert [s["model"] for s in gemini.seen] == ["model-a", "model-b", "model-b"]
    st = GeminiClient().status()
    assert st["models"][0]["state"] == "resting" and st["models"][0]["reason"] == "rate limit"
    assert st["models"][1]["state"] == "ready"


def test_a_per_minute_limit_rests_for_googles_delay():
    until, reason = rest_after_quota(_quota_error(daily=False, delay="21s")[1], now=1000.0)
    assert (until, reason) == (1021.0, "rate limit")


def test_a_daily_limit_rests_until_midnight_pacific():
    now = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc).timestamp()        # 8 pm in Malaysia
    until, reason = rest_after_quota(_quota_error(daily=True)[1], now=now)
    assert reason == "daily quota used up"
    # 20 Nov 00:00 in California (PST, UTC-8) = 20 Nov 08:00 UTC = 4 pm in Malaysia
    assert datetime.fromtimestamp(until, timezone.utc) == datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)


def test_next_pacific_midnight_in_summer_time():
    now = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc).timestamp()
    got = datetime.fromtimestamp(next_pacific_midnight(now), timezone.utc)
    assert got in (datetime(2026, 7, 2, 7, 0, tzinfo=timezone.utc),          # PDT, with tz data
                   datetime(2026, 7, 2, 8, 0, tzinfo=timezone.utc))          # no tz data: an hour late, safe


def test_a_wrong_model_name_is_skipped(gemini):
    gemini.script = {"model-b": [_answer({"invoice_number": "QX-3"})]}          # model-a unknown → 404
    assert GeminiClient().extract(["x"]) == {"invoice_number": "QX-3"}
    assert GeminiClient().status()["models"][0]["reason"] == "model not found"


def test_busy_falls_back_too(gemini):
    gemini.script = {"model-a": [(503, {"error": {"code": 503, "message": "The model is overloaded."}})],
                     "model-b": [_answer({"invoice_number": "QX-4"})]}
    assert GeminiClient().extract(["x"]) == {"invoice_number": "QX-4"}


def test_a_wrong_key_stops_at_once(gemini):
    gemini.script = {"model-a": [(401, {"error": {"code": 401, "message": "API key not valid."}})],
                     "model-b": [_answer({"invoice_number": "never"})]}
    with pytest.raises(GeminiError, match="401"):
        GeminiClient().extract(["x"])
    assert [s["model"] for s in gemini.seen] == ["model-a"]                    # model-b not asked


def test_every_model_resting_means_no_request_at_all(gemini):
    gemini.script = {"model-a": [_quota_error(daily=True)], "model-b": [_quota_error(daily=True)]}
    with pytest.raises(GeminiError):
        GeminiClient().extract(["x"])
    n = len(gemini.seen)
    with pytest.raises(GeminiError, match="resting"):
        GeminiClient().extract(["y"])
    assert len(gemini.seen) == n


def test_no_key_or_no_models_is_a_clear_error(monkeypatch, gemini):
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        GeminiClient(api_key="").extract(["x"])
    monkeypatch.setenv("GEMINI_MODELS", "")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(GeminiError, match="GEMINI_MODELS"):
        GeminiClient().extract(["x"])


def test_the_key_is_never_in_the_status(gemini):
    st = GeminiClient().status()
    assert st["key_set"] is True and KEY not in json.dumps(st)


# ── chosen by setting; never breaks a receipt ───────────────────────────────
def test_llm_provider_picks_the_client(monkeypatch, gemini):
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert isinstance(llm.get_llm(), GeminiClient)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert isinstance(llm.get_llm(), llm.OllamaClient)
    monkeypatch.delenv("LLM_PROVIDER")
    assert isinstance(llm.get_llm(), llm.OllamaClient)                         # default unchanged
    monkeypatch.delenv("LLM_ENABLED")
    assert llm.get_llm() is None


def _receipt():
    return build([
        "KEDAI CONTOH ENTERPRISE", "INVOICE No: QX-50021", "Date: 05/03/2025",
        [("Item", 40), ("Qty", 420), ("Price", 560), ("Amount", 700)],
        [("MILO 1KG", 40), ("1", 430), right("30.00", 620), right("30.00", 760)],
        [("TOTAL", 40), right("30.00", 760)],
    ], page_width=800)


def test_gemini_out_of_quota_never_breaks_a_receipt(monkeypatch, gemini):
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODE", "always")
    gemini.script = {"model-a": [_quota_error(daily=True)], "model-b": [_quota_error(daily=False)]}
    p = extract_all(_receipt())
    assert p["llm"]["used"] is False and "error" in p["llm"]
    assert p["fields"]["total_payable"]["value"] in ("30.00", 30.0)


def test_gemini_answer_is_used_under_the_same_rules_as_ollama(monkeypatch, gemini):
    """It may fill a gap only with text printed on the page; an invented value is dropped."""
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODE", "always")
    gemini.script = {"model-a": [_answer({"invoice_number": "QX-50021", "buyer_name": "INVENTED BUYER SDN BHD"})]}
    p = extract_all(_receipt())
    assert p["llm"]["used"] is True
    assert p["fields"]["invoice_number"]["value"] == "QX-50021"
    assert (p["fields"].get("buyer_name") or {}).get("value") != "INVENTED BUYER SDN BHD"
