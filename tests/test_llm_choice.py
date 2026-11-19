"""
The LLM switch on the upload page: each /extract may pick "off", "ollama" or
"gemini" for itself (llm.set_choice), and /llm/options says which the server
can offer.  Run:  python -m pytest -q tests/test_llm_choice.py

No model, key or network is used: Ollama is pointed at a closed port, and
Gemini at the fake server from test_llm_gemini.py.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import llm  # noqa: E402
from app.extract import extract_all  # noqa: E402
from app.llm_gemini import GeminiClient  # noqa: E402
from app.main import app  # noqa: E402
from tests.test_llm_gemini import _answer, _quota_error, _receipt, gemini  # noqa: E402,F401  (fixture)

client = TestClient(app)
CLOSED = "http://127.0.0.1:9"          # nothing listens here: "Ollama is not running"


def test_the_choice_overrides_the_servers_default(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    llm.set_choice("off")
    assert llm.get_llm() is None
    llm.set_choice("gemini")
    assert isinstance(llm.get_llm(), GeminiClient)
    monkeypatch.delenv("LLM_ENABLED")                 # server default off: a choice still switches it on
    llm.set_choice("ollama")
    assert isinstance(llm.get_llm(), llm.OllamaClient)
    llm.set_choice(None)                              # no choice: the server's default again
    assert llm.get_llm() is None
    llm.set_choice("nonsense")                        # anything else counts as no choice
    assert llm.choice() is None


def test_one_requests_choice_stays_on_its_own_thread():
    llm.set_choice("gemini")
    seen = []
    t = threading.Thread(target=lambda: seen.append(llm.choice()))
    t.start(); t.join()
    assert seen == [None] and llm.choice() == "gemini"


def test_extract_rejects_an_unknown_choice():
    r = client.post("/extract?llm=chatgpt", files={"file": ("r.png", b"\x89PNG", "image/png")})
    assert r.status_code == 400 and "off, ollama, gemini" in r.json()["detail"]


def test_the_report_says_which_llm_read_it(monkeypatch, gemini):
    monkeypatch.setenv("LLM_MODE", "always")
    gemini.script = {"model-a": [_answer({"invoice_number": "QX-50021"})]}
    llm.set_choice("gemini")
    rep = extract_all(_receipt())["llm"]
    assert (rep["choice"], rep["used"], rep["provider"], rep["model"]) == ("gemini", True, "gemini", "model-a")
    llm.set_choice("off")
    rep = extract_all(_receipt())["llm"]
    assert (rep["choice"], rep["used"]) == ("off", False)


def test_options_when_nothing_is_set_up(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", CLOSED)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    o = client.get("/llm/options").json()
    by = {x["id"]: x for x in o["options"]}
    assert o["default"] == "off"
    assert by["off"]["available"] is True
    assert by["ollama"]["available"] is False and "not running" in by["ollama"]["reason"]
    assert by["gemini"]["available"] is False and "API key" in by["gemini"]["reason"]


def test_options_with_a_gemini_key(monkeypatch, gemini):
    monkeypatch.setenv("OLLAMA_URL", CLOSED)
    monkeypatch.setenv("LLM_ENABLED", "1")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    o = client.get("/llm/options").json()
    g = next(x for x in o["options"] if x["id"] == "gemini")
    assert o["default"] == "gemini" and g["available"] is True
    assert [m["model"] for m in g["models"]] == ["model-a", "model-b"]
    assert "test-key" not in str(o)                    # never the key


def test_options_when_every_gemini_model_is_out_of_quota(monkeypatch, gemini):
    monkeypatch.setenv("OLLAMA_URL", CLOSED)
    gemini.script = {"model-a": [_quota_error(daily=True)], "model-b": [_quota_error(daily=True)]}
    try:
        GeminiClient().extract(["x"])
    except Exception:
        pass
    g = next(x for x in client.get("/llm/options").json()["options"] if x["id"] == "gemini")
    assert g["available"] is False and "out of quota" in g["reason"]
