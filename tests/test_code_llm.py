"""LLM tie-breaker for classification codes (app/code_llm.py)."""
import warnings

import pytest

warnings.filterwarnings("ignore")

from app import llm  # noqa: E402
from app.classify import get_model  # noqa: E402
from app.code_llm import classify_batch, needs_llm  # noqa: E402


class FakeLLM:
    model = "fake"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def chat_json(self, system, user, schema, timeout=None):
        self.calls.append(user)
        if self.exc:
            raise self.exc
        return self.answer(user) if callable(self.answer) else self.answer


@pytest.fixture(autouse=True)
def _reset():
    yield
    llm.set_llm(None)


def test_rules_and_memory_are_never_sent_to_the_llm():
    assert not needs_llm({"source": "rule", "code": "003", "confidence": 90})
    assert not needs_llm({"source": "memory", "code": "022", "confidence": 97})
    assert not needs_llm({"source": "context", "code": "020", "confidence": 88})
    assert needs_llm({"source": "gate", "code": "022", "confidence": 60})
    assert needs_llm({"source": "model", "code": "031", "confidence": 82.8})   # a special code from the model
    assert not needs_llm({"source": "model", "code": "022", "confidence": 94})


def test_one_call_for_the_unsure_items_and_the_answer_is_used():
    fake = FakeLLM({"items": [{"id": 0, "code": "022", "reason": "software prototype work, not R&D"}]})
    llm.set_llm(fake)
    out = classify_batch(get_model(), [{"description": "Prototype"}, {"description": "Dell Latitude Laptop"}])
    assert len(fake.calls) == 1
    assert "Dell" not in fake.calls[0]                       # decided by a keyword rule: not asked
    first, second = out["items"]
    assert first["code"] == "022" and first["source"] == "llm" and first["reason"].startswith("LLM:")
    assert first["classifier"]["code"] == "031"              # what the classifier said is kept
    assert any(a["code"] == "031" for a in first["alternatives"])
    assert second["code"] == "003" and second["source"] == "rule"
    assert out["llm"]["used"] and out["llm"]["asked"] == 1 and out["llm"]["changed"] == 1


def test_a_code_not_on_the_items_list_is_ignored():
    llm.set_llm(FakeLLM({"items": [{"id": 0, "code": "044", "reason": "made up"}]}))
    out = classify_batch(get_model(), [{"description": "Prototype"}])
    assert out["items"][0]["source"] == "model" and out["items"][0]["code"] == "031"
    assert out["llm"]["rejected"] == [{"id": 0, "code": "044"}]


def test_overriding_the_model_is_shown_as_check_and_agreeing_raises_confidence():
    llm.set_llm(FakeLLM(lambda user: {"items": [{"id": 0, "code": "003", "reason": "tablet"}]}))
    out = classify_batch(get_model(), [{"description": "Ipad Air case"}])   # gate: 022, model leaned 003
    p = out["items"][0]
    assert p["code"] == "003" and p["confidence"] >= 85                     # agrees with the model's own best
    llm.set_llm(FakeLLM({"items": [{"id": 0, "code": "030", "reason": "?"}]}))
    p = classify_batch(get_model(), [{"description": "Ipad Air case"}])["items"][0]
    assert p["code"] == "030" and p["confidence"] == 75.0


def test_no_llm_or_a_failing_llm_keeps_the_classifiers_codes(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "0")
    out = classify_batch(get_model(), [{"description": "Prototype"}])
    assert out["items"][0]["code"] == "031" and "LLM is off" in out["llm"]["skipped"]
    llm.set_llm(FakeLLM(exc=TimeoutError("slow")))
    out = classify_batch(get_model(), [{"description": "Prototype"}])
    assert out["items"][0]["code"] == "031" and "kept the classifier" in out["llm"]["error"]
    llm.set_llm(FakeLLM({"weird": True}))
    out = classify_batch(get_model(), [{"description": "Prototype"}])
    assert out["items"][0]["source"] == "model" and out["llm"]["changed"] == 0


def test_the_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    llm.set_llm(FakeLLM({"items": [{"id": 0, "code": "022", "reason": "ok"}]}))
    r = TestClient(app).post("/classify/batch", json={"items": [{"description": "Prototype"}], "supplier_name": "Saldo Apps"})
    assert r.status_code == 200 and r.json()["items"][0]["source"] == "llm"
    assert TestClient(app).post("/classify/batch", json={"items": "x"}).status_code == 400
