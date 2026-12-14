"""
Plain-language explanations of LHDN MyInvois rejection reasons (POST /explain).

The Node backend explains the error codes it knows from its own table
(lhdnErrorGuide.js) and sends here only the reasons it does not know. One
text-only call to the LLM (Ollama or Gemini, whichever is on) explains them
all, at temperature 0, as JSON in a fixed schema.

What is sent: LHDN's error text and the field path, nothing else from the
invoice. What comes back is checked before it is used:
  - only ids that were asked about are kept;
  - an explanation that names an e-Invoice code, TIN or URL that is not in
    LHDN's own message is dropped, so the model cannot invent a rule;
  - lengths are capped.
If the LLM is off, slow or wrong, the answer is an empty list and the backend
falls back to explaining the validator step.
"""
from __future__ import annotations

import logging
import os
import re
import time
import urllib.error

from . import llm as _llm

log = logging.getLogger("invosmart.explain")

TIMEOUT = float(os.getenv("EXPLAIN_LLM_TIMEOUT", "45"))
MAX_ERRORS = 10

SYSTEM_PROMPT = (
    "You explain LHDN MyInvois (Malaysia e-Invoice) validation errors to small-business users "
    "who are not accountants or programmers. For each error: a short title (under 8 words), "
    "'what' in one or two plain sentences saying what is wrong and where on the invoice "
    "(buyer, supplier, line items, totals, tax, reference to the original invoice), and 1 to 3 "
    "short fix steps the user can do in an invoicing app. Use only what the error says. "
    "Do not invent error codes, TINs, website links, laws or deadlines. "
    "Do not mention XML, JSON or programming. If the error is unclear, say what part of the "
    "document it is about and suggest checking that part."
)

# Parts of a field path, in the user's words.
PATH_WORDS = [
    ("AccountingCustomerParty", "the buyer's details"),
    ("AccountingSupplierParty", "the supplier's details"),
    ("InvoiceLine", "a line item"),
    ("TaxTotal", "the tax totals"),
    ("LegalMonetaryTotal", "the invoice totals"),
    ("BillingReference", "the reference to the original invoice"),
    ("PaymentMeans", "the payment details"),
    ("Delivery", "the shipping details"),
    ("PostalAddress", "address"),
    ("PartyIdentification", "TIN / ID number"),
]


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "title": {"type": "string"},
                        "what": {"type": "string"},
                        "fix": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "title", "what", "fix"],
                },
            }
        },
        "required": ["items"],
    }


def describe_path(path: str | None) -> str:
    """'document.Invoice.AccountingCustomerParty.Party.PartyIdentification.ID' -> words."""
    if not path:
        return ""
    words = [w for key, w in PATH_WORDS if key in path]
    return ", ".join(dict.fromkeys(words))


def build_prompt(errors: list[dict], document_type: str | None) -> str:
    lines = [f"Document type code: {document_type or '01'} "
             "(01 invoice, 02 credit note, 03 debit note, 04 refund note, 11-14 self-billed versions).",
             "Errors:"]
    for e in errors:
        where = describe_path(e.get("path"))
        lines.append(f"- id {e['id']}: {e['text']}" + (f"  [about: {where}]" if where else ""))
    return "\n".join(lines)


_TOKEN = re.compile(r"\b(?:[A-Z]{2,3}\d{3}|EI\d{11}|C\d{9,11}|IG\d{9,11})\b|https?://\S+", re.I)


def _invented(text: str, source: str) -> bool:
    """Does `text` name a code, TIN or link that LHDN's message did not?"""
    src = source.lower()
    return any(tok.lower() not in src for tok in _TOKEN.findall(text or ""))


def _clean(s, limit: int) -> str:
    return " ".join(str(s or "").split())[:limit]


def explain_errors(errors: list[dict], document_type: str | None = None) -> dict:
    """
    errors: [{"id": int, "text": str, "path": str | None}]
    Returns {"items": [{"id", "title", "what", "fix": [...]}], "llm": report}.
    """
    asks = []
    for i, e in enumerate(list(errors or [])[:MAX_ERRORS]):
        text = _clean((e or {}).get("text"), 600)
        if text:
            asks.append({"id": int((e or {}).get("id", i)), "text": text, "path": (e or {}).get("path")})
    report: dict = {"used": False, "asked": len(asks)}
    if not asks:
        report["skipped"] = "nothing to explain"
        return {"items": [], "llm": report}
    client = _llm.get_llm()
    if client is None:
        report["skipped"] = "LLM is off (LLM_ENABLED=0)"
        return {"items": [], "llm": report}

    t0 = time.perf_counter()
    try:
        answer = client.chat_json(SYSTEM_PROMPT, build_prompt(asks, document_type), _schema(), timeout=TIMEOUT)
    except TimeoutError:
        report["error"] = f"the LLM took longer than {round(TIMEOUT)} s"
        return {"items": [], "llm": report}
    except urllib.error.URLError as e:
        report["error"] = f"LLM not reachable: {str(e)[:150]}"
        return {"items": [], "llm": report}
    except Exception as e:  # a bad answer must never break the page
        log.warning("explain LLM failed: %s", e)
        report["error"] = f"LLM failed: {str(e)[:150]}"
        return {"items": [], "llm": report}

    report["used"] = True
    report["model"] = getattr(client, "model", None) or getattr(client, "last_model", None)
    report["ms"] = round((time.perf_counter() - t0) * 1000)
    by_id = {a["id"]: a for a in asks}
    items, dropped = [], []
    for row in (answer or {}).get("items") or []:
        try:
            i = int(row.get("id"))
        except (TypeError, ValueError, AttributeError):
            continue
        a = by_id.pop(i, None)
        if a is None:
            continue
        title = _clean(row.get("title"), 80)
        what = _clean(row.get("what"), 500)
        fix = [_clean(f, 200) for f in (row.get("fix") or []) if _clean(f, 200)][:3]
        if not what or _invented(" ".join([title, what, *fix]), a["text"]):
            dropped.append(i)
            continue
        items.append({"id": i, "title": title or "What LHDN means", "what": what, "fix": fix})
    if dropped:
        report["dropped"] = dropped
    return {"items": items, "llm": report}
