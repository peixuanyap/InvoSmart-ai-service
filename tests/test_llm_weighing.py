"""
Weighing the rules against the LLM (llm._arbitrate, fits_field,
demote_misfits), short month names in dates, and an email under "Bill to".
Run:  python -m pytest -q tests/test_llm_weighing.py
Suppliers and numbers are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import llm  # noqa: E402
from app.extract import FieldResult, extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402
from tests.test_llm import FakeLLM  # noqa: E402


# ── dates printed with a short month name ───────────────────────────────────
@pytest.mark.parametrize("printed", ["Invoice date: Jul 13th, 2021", "Date 13 Jul 2021", "13-Jul-2021",
                                     "Tarikh: 13 Jul 2021", "July 13, 2021"])
def test_a_date_with_a_short_month_counts_as_printed(printed):
    assert llm.on_page("issue_date", "2021-07-13", ["something", printed])


@pytest.mark.parametrize("printed, iso", [("13 Okt 2025", "2025-10-13"), ("1 Mac 2024", "2024-03-01"),
                                          ("Sept 3, 2024", "2024-09-03"), ("31 Dis 2025", "2025-12-31")])
def test_malay_and_long_short_months(printed, iso):
    assert llm.on_page("issue_date", iso, [printed])


def test_a_different_date_is_still_not_printed():
    assert not llm.on_page("issue_date", "2021-07-14", ["Invoice date: Jul 13th, 2021"])


# ── does a value look like its field ───────────────────────────────────────
@pytest.mark.parametrize("field, value, ok", [
    ("buyer_name", "wiz@saldoapps.com", False),
    ("buyer_name", "www.saldoapps.com", False),
    ("buyer_name", "+60 12-345 6789", False),
    ("buyer_name", "Shepard corp.", True),
    ("buyer_name", "KEDAI ELEKTRIK SERI MURNI SDN. BHD.", True),
    ("supplier_name", "Saldo Apps", True),
    ("buyer_name", "Invoice No", False),
    ("buyer_name", "Bill To", False),
    ("buyer_name", "Kedai Bill & Co", True),
    ("supplier_phone", "03-8024 1234", True),
    ("supplier_phone", "wiz@saldoapps.com", False),
    ("tin", "C20880050010", True),
    ("tin", "IG51795819080", True),
    ("tin", "SALDO", False),
    ("invoice_number", "INV-2025-0412", True),
    ("invoice_number", "Invoice", False),
])
def test_fits_field(field, value, ok):
    assert llm.fits_field(field, value)[0] is ok


def test_an_email_read_as_a_name_is_flagged_even_without_an_llm():
    fm = {"buyer_name": FieldResult("buyer_name", "wiz@saldoapps.com", 80, "anchor", [])}
    out = llm.demote_misfits(fm)
    assert fm["buyer_name"].confidence == llm.MISFIT_CONF and out[0]["why"].startswith("an email")


def test_a_taught_value_is_never_demoted():
    fm = {"buyer_name": FieldResult("buyer_name", "wiz@saldoapps.com", 90, "template", [])}
    assert llm.demote_misfits(fm) == [] and fm["buyer_name"].confidence == 90


# ── the Saldo Apps invoice from the test run ────────────────────────────────
def saldo():
    return build([
        "Invoice Invoice no.: 001 Invoice date: Jul 13th, 2021",
        "A COMPANY 80296979597",
        "Bill to",
        "wiz@saldoapps.com",
        "Shepard corp.",
        "Nekrasova str. 28-32,",
        "Minsk, Belarus, 220040",
        [("DESCRIPTION", 40), ("QTY", 420), ("RATE", 560), ("AMOUNT", 700)],
        [("Prototype", 40), ("1", 430), right("20.00", 620), right("20.00", 760)],
        [("Total:", 40), right("20.00", 760)],
    ], page_width=800)


def test_the_rules_no_longer_take_the_email_under_bill_to():
    p = extract_all(saldo())
    assert (p["fields"]["buyer_name"]["value"] or "").find("@") == -1


def test_with_the_llm_the_saldo_invoice_gets_the_right_buyer_and_date(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "always")
    llm.set_llm(FakeLLM({"buyer_name": "Shepard corp.", "issue_date": "2021-07-13", "invoice_number": "001"}))
    p = extract_all(saldo())
    assert p["fields"]["buyer_name"]["value"].startswith("Shepard corp")
    assert p["fields"]["issue_date"]["value"] == "2021-07-13"
    rep = p["llm"]
    assert not any(r["field"] == "issue_date" for r in rep["rejected"])


def test_an_llm_value_that_cannot_be_the_field_is_rejected():
    from app.extract import _model_value
    from app.items import Check
    from tests.test_llm import _fm
    fm = _fm()
    llm.set_llm(FakeLLM({"buyer_name": "wiz@saldoapps.com"}))
    rep = llm.apply(saldo(), fm, [Check("x", False, "")], FieldResult, Check, _model_value)
    assert fm["buyer_name"].value is None
    assert rep["rejected"][0]["why"].startswith("an email")
