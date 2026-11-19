"""
Settings typed with quotes, the per-upload choice not leaking to the next
request, /health showing the server's default, and the LLM_DEBUG trace.
Run:  python -m pytest -q tests/test_llm_settings.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import llm, main  # noqa: E402
from app.extract import extract_all  # noqa: E402
from app.llm_gemini import GeminiClient  # noqa: E402
from tests.test_llm_gemini import _answer, _receipt, gemini  # noqa: E402,F401  (fixture)


def test_quotes_and_spaces_around_settings_are_ignored(monkeypatch):
    # `set GEMINI_MODELS="a,b"` in Command Prompt keeps the quotes.
    monkeypatch.setenv("GEMINI_MODELS", '"gemini-3.8-flash,gemini-3.5-flash-lite"')
    monkeypatch.setenv("GEMINI_API_KEY", ' "AIzaExampleKey12" ')
    monkeypatch.setenv("LLM_PROVIDER", "'gemini'")
    monkeypatch.setenv("LLM_ENABLED", '"1"')
    c = GeminiClient()
    assert c.models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert c._key == "AIzaExampleKey12"
    assert llm.provider() == "gemini" and llm.default_choice() == "gemini"


def test_status_hints_at_the_key_without_showing_it(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaExampleKey12")
    st = GeminiClient().status()
    assert st["key_hint"] == "AIza…12 (16 characters)"
    assert "AIzaExampleKey12" not in str(st)


def test_the_choice_is_forgotten_when_the_read_ends(monkeypatch):
    seen = {}

    def fake_extract(*args):
        llm.set_choice(args[-1])
        seen["during"] = llm.choice()
        raise ValueError("bad picture")                 # even when the read fails

    monkeypatch.setattr(main, "_extract_sync", fake_extract)
    with pytest.raises(ValueError):
        main._extract_then_forget_choice(b"", "image/png", True, None, False, False, "gemini")
    assert seen["during"] == "gemini"
    assert llm.choice() is None                          # the thread is clean for the next request


def test_health_shows_the_servers_default_not_a_leftover_choice(monkeypatch, gemini):
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    llm.set_choice("gemini")                             # as if left behind on this thread
    try:
        assert main.health()["llm"] == {"enabled": False}
        monkeypatch.setenv("LLM_ENABLED", "1")
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        h = main.health()["llm"]
        assert h["provider"] == "gemini" and [m["model"] for m in h["models"]] == ["model-a", "model-b"]
    finally:
        llm.set_choice(None)


def test_llm_debug_prints_each_step_but_never_the_key(monkeypatch, gemini, capfd):
    monkeypatch.setenv("LLM_DEBUG", "1")
    monkeypatch.setenv("LLM_MODE", "always")
    gemini.script = {"model-a": [(429, {"error": {"code": 429, "message": "quota"}})],
                     "model-b": [_answer({"invoice_number": "QX-50021", "buyer_name": "INVENTED BUYER"})]}
    llm.set_choice("gemini")
    try:
        extract_all(_receipt())
    finally:
        llm.set_choice(None)
    err = capfd.readouterr().err
    for expected in ("choice: gemini (from the upload page)", "asked because LLM_MODE=always",
                     "text sent (", "INVOICE No: QX-50021", "gemini model-a: HTTP 429",
                     "gemini model-b: answered", 'raw answer', "INVENTED BUYER", "rejected:", "result: used"):
        assert expected in err, expected
    assert "test-key-not-real-123" not in err


def test_without_llm_debug_nothing_is_printed(monkeypatch, gemini, capfd):
    monkeypatch.delenv("LLM_DEBUG", raising=False)
    monkeypatch.setenv("LLM_MODE", "always")
    gemini.script = {"model-a": [_answer({"invoice_number": "QX-50021"})]}
    llm.set_choice("gemini")
    try:
        extract_all(_receipt())
    finally:
        llm.set_choice(None)
    assert "[LLM]" not in capfd.readouterr().err
