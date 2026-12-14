"""Plain-language explanations of LHDN rejection reasons (app/explain.py)."""
import urllib.error

import pytest

from app import llm
from app.explain import build_prompt, describe_path, explain_errors


class FakeLLM:
    model = "fake"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def chat_json(self, system, user, schema, timeout=None):
        self.calls.append(user)
        if self.exc:
            raise self.exc
        return self.answer


@pytest.fixture(autouse=True)
def _reset():
    yield
    llm.set_llm(None)


ERR = {"id": 0, "text": "Step04-Code Field Validator: Unit code is invalid",
       "path": "document.Invoice.InvoiceLine.InvoicedQuantity.unitCode"}


def test_path_in_plain_words():
    assert describe_path("document.Invoice.AccountingCustomerParty.Party.PartyIdentification.ID") == \
        "the buyer's details, TIN / ID number"
    assert describe_path(None) == ""


def test_prompt_has_the_error_and_where_it_is_but_nothing_else():
    p = build_prompt([ERR], "02")
    assert "Unit code is invalid" in p and "a line item" in p and "02" in p


def test_one_call_and_the_answer_is_used():
    fake = FakeLLM({"items": [{"id": 0, "title": "Unit not accepted", "what": "A line uses a unit LHDN does not list.",
                               "fix": ["Pick the unit from the list.", "Save and submit again."]}]})
    llm.set_llm(fake)
    out = explain_errors([ERR], "01")
    assert len(fake.calls) == 1
    assert out["items"] == [{"id": 0, "title": "Unit not accepted", "what": "A line uses a unit LHDN does not list.",
                             "fix": ["Pick the unit from the list.", "Save and submit again."]}]
    assert out["llm"]["used"] is True


def test_an_invented_code_or_link_is_dropped():
    llm.set_llm(FakeLLM({"items": [{"id": 0, "title": "Bad", "what": "See CV999 at https://example.com", "fix": []}]}))
    out = explain_errors([ERR])
    assert out["items"] == [] and out["llm"]["dropped"] == [0]


def test_ids_not_asked_about_are_ignored():
    llm.set_llm(FakeLLM({"items": [{"id": 5, "title": "x", "what": "y", "fix": []}]}))
    assert explain_errors([ERR])["items"] == []


def test_llm_off_or_down_gives_an_empty_answer():
    llm.set_choice("off")
    try:
        assert explain_errors([ERR])["llm"]["skipped"].startswith("LLM is off")
    finally:
        llm.set_choice(None)
    llm.set_llm(FakeLLM(exc=urllib.error.URLError("refused")))
    out = explain_errors([ERR])
    assert out["items"] == [] and "not reachable" in out["llm"]["error"]


def test_the_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    llm.set_llm(FakeLLM({"items": [{"id": 0, "title": "Unit not accepted", "what": "A line uses a unit LHDN does not list.", "fix": []}]}))
    c = TestClient(app)
    r = c.post("/explain", json={"errors": [ERR], "document_type": "01"})
    assert r.status_code == 200 and r.json()["items"][0]["title"] == "Unit not accepted"
    assert c.post("/explain", json={"errors": "nope"}).status_code == 400
