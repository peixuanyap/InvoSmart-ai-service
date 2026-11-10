"""
Local LLM fallback — Llama 3.2 through Ollama, on the same machine/server.

Why local: invoice data never goes to an outside AI company, and there is no
per-request fee. Ollama (MIT) is the program that runs the model; Llama 3.2
(Llama 3.2 Community License, free for commercial use — show "Built with
Llama") is the model.

Where it sits: LAST, after the rules, supplier memory, learned templates and
the layout model. It is the fallback for a layout none of those could read,
and it is OFF unless LLM_ENABLED=1.

Why it can never put an invented value on an invoice:
  1. Ollama is asked for JSON in a fixed schema (`format`), temperature 0.
  2. Every value it returns must be FOUND ON THE PAGE (the OCR text): a name
     or number the receipt does not print is rejected and reported, not used.
  3. It only FILLS a field the rules left empty (confidence 70, source "llm",
     below the 75 review line, so the review screen always flags it), or
     CONFIRMS one (+5 confidence). It never overwrites a value the rules read.
  4. Money is decided by the arithmetic checks, never by the LLM. If it reads
     a different total that IS printed on the page, that becomes a failed
     check ("llm_agrees_total_payable") and the receipt goes to review.

Settings (environment variables):
    LLM_ENABLED   1 to switch on (default off)
    LLM_MODEL     Ollama model name (default "llama3.2" = the 3B model)
    OLLAMA_URL    default http://127.0.0.1:11434
    LLM_TIMEOUT   seconds per receipt (default 90; a 3B model on CPU takes 5-30 s)
    LLM_MODE      "fallback" (default): only when a field is missing, unsure or
                  a check failed;  "always": every receipt (slower; for testing)
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request

log = logging.getLogger("invosmart.llm")

# Field -> what the model is told it is. Only fields that are COPIED from the
# page; codes (payment mode, tax type, classification) stay with the rules.
TEXT_FIELDS = {
    "supplier_name": "registered name of the seller/supplier company, exactly as printed",
    "registration_no": "seller's company registration number (SSM / ROC / BRN)",
    "tin": "seller's Tax Identification Number (TIN), e.g. C12345678090",
    "sst": "seller's SST registration number, e.g. W10-1808-32000001",
    "supplier_phone": "seller's phone number",
    "invoice_number": "invoice / receipt / bill number",
    "issue_date": "date of the invoice, as YYYY-MM-DD",
    "issue_time": "time of the invoice, as HH:MM (24-hour)",
    "buyer_name": "customer / buyer name, only if printed (null on most shop receipts)",
}
MONEY_FIELDS = {
    "total_payable": "final amount payable / grand total, a number like 45.50",
    "subtotal": "subtotal before tax and discounts, a number",
    "total_tax_amount": "total tax (SST / service tax) charged, a number",
}
FILL_CONF = 70.0          # below readiness' 75 line: an LLM fill is always reviewed
MONEY_FILL_CONF = 60.0
AGREE_BONUS = 5.0
UNSURE_BELOW = 75.0
MAX_LINES = 150           # a long folio is cut; the header and totals are what matter
MAX_CHARS = 7000

SYSTEM_PROMPT = (
    "You read Malaysian receipts and invoices for e-invoicing. You are given the OCR text of one "
    "document, one numbered line per printed line. Copy each requested value EXACTLY as it is "
    "printed in the text. If a value is not printed, return null. Never guess, never compute, "
    "never correct spelling. The seller is the company that issued the document, not a "
    "marketplace or payment platform mentioned in the footer. Amounts are plain numbers without "
    "currency (45.50)."
)


def _schema() -> dict:
    props = {k: {"type": ["string", "null"], "description": d} for k, d in TEXT_FIELDS.items()}
    props.update({k: {"type": ["number", "string", "null"], "description": d} for k, d in MONEY_FIELDS.items()})
    return {"type": "object", "properties": props, "required": list(props)}


def build_prompt(lines: list[str]) -> str:
    body, used = [], 0
    for i, t in enumerate(lines[:MAX_LINES], 1):
        row = f"{i:>3}: {t}"
        if used + len(row) > MAX_CHARS:
            break
        body.append(row)
        used += len(row) + 1
    wanted = "\n".join(f"- {k}: {d}" for k, d in {**TEXT_FIELDS, **MONEY_FIELDS}.items())
    return f"OCR text:\n" + "\n".join(body) + f"\n\nReturn JSON with these keys:\n{wanted}"


# ── Ollama client ───────────────────────────────────────────────────────────
class OllamaClient:
    """Minimal client for Ollama's /api/chat (standard library only, no new dependency)."""

    def __init__(self, url: str | None = None, model: str | None = None, timeout: float | None = None):
        self.url = (url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "llama3.2")
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT", "90"))

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def extract(self, lines: list[str]) -> dict:
        reply = self._post("/api/chat", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": build_prompt(lines)}],
            "stream": False,
            "format": _schema(),                       # Ollama structured output: JSON in this shape
            "options": {"temperature": 0, "num_ctx": 4096},
            "keep_alive": "10m",                       # keep the model loaded between receipts
        }, self.timeout)
        content = (reply.get("message") or {}).get("content") or "{}"
        data = json.loads(content)
        return data if isinstance(data, dict) else {}

    def status(self) -> dict:
        """Is Ollama running, and is the model downloaded?"""
        try:
            req = urllib.request.Request(self.url + "/api/tags")
            with urllib.request.urlopen(req, timeout=2) as r:
                tags = json.loads(r.read().decode())
        except Exception as e:
            return {"reachable": False, "model": self.model, "error": str(e)[:120]}
        names = [m.get("name", "") for m in tags.get("models", [])]
        have = any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names)
        return {"reachable": True, "model": self.model, "model_downloaded": have}


_OVERRIDE = None


def set_llm(client) -> None:
    """Install a client (tests use a fake); None restores the environment setting."""
    global _OVERRIDE
    _OVERRIDE = client


def enabled() -> bool:
    return _OVERRIDE is not None or os.getenv("LLM_ENABLED", "0").lower() in ("1", "true", "yes")


def get_llm():
    if _OVERRIDE is not None:
        return _OVERRIDE
    return OllamaClient() if enabled() else None


# ── Checking an answer against the page ─────────────────────────────────────
def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _forms(field: str, value: str) -> list[str]:
    """The ways a value can be printed: a date as 03/01/2025, 3 Jan 2025 …"""
    if field in ("issue_date", "issue_time"):
        from .annotate import _variants
        forms = _variants(str(value)) + (_spelled_dates(str(value)) if field == "issue_date" else [])
    else:
        forms = [str(value)]
    return [f for f in (_alnum(x) for x in forms) if len(f) >= 3]


_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_MALAY = ("januari", "februari", "mac", "april", "mei", "jun", "julai", "ogos", "september",
          "oktober", "november", "disember")


def _spelled_dates(iso: str) -> list[str]:
    """2025-01-03 -> "3 January 2025", "3rd January 2025", "January 3, 2025", "3 Januari 2025"…"""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso)
    if not m:
        return []
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    if not 1 <= mo <= 12:
        return []
    suffix = "th" if 11 <= d <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    out = []
    for name in (_MONTHS[mo - 1], _MALAY[mo - 1]):
        for day in (str(d), f"{d:02d}", f"{d}{suffix}"):
            out += [f"{day} {name} {y}", f"{name} {day} {y}"]
    return out


def on_page(field: str, value: str, lines: list[str]) -> bool:
    """Is this value printed on the page? Checked line by line, ignoring spaces
    and punctuation (OCR may split "W10-1808-3200 0001")."""
    forms = _forms(field, value)
    if not forms:
        return False
    norm_lines = [_alnum(t) for t in lines]
    return any(f in ln for f in forms for ln in norm_lines)


def money_on_page(amount: float, words) -> bool:
    from .items import money_value
    for w in words:
        mv = money_value(w.text.replace("RM", "").replace("MYR", ""))
        if mv and abs(mv[0] - abs(amount)) < 0.005:
            return True
    return False


def _as_money(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return round(abs(float(str(v).replace(",", "").replace("RM", "").strip())), 2)
    except ValueError:
        return None


def should_run(field_map: dict, checks: list) -> bool:
    if os.getenv("LLM_MODE", "fallback").lower() == "always":
        return True
    if any(not c.ok for c in checks):
        return True
    for k in list(TEXT_FIELDS)[:7] + ["total_payable"]:      # the fields an invoice cannot do without
        f = field_map.get(k)
        if k in ("registration_no", "tin", "sst", "supplier_phone"):
            continue                                        # often legitimately not printed
        if f is None or not f.value or f.confidence < UNSURE_BELOW:
            return True
    return False


def apply(result, field_map: dict, checks: list, field_cls, check_cls, normalise) -> dict:
    """Merge the LLM's answer into field_map. `normalise(field, value)` turns a
    raw value into the field's normal form (the same function the layout model
    uses), so "3 Jan 2025" and "2025-01-03" compare equal."""
    client = get_llm()
    if client is None:
        return {"used": False}
    if not should_run(field_map, checks):
        return {"used": False, "skipped": "every key field was read confidently"}
    lines = [l.text for l in result.lines]
    t0 = time.perf_counter()
    try:
        answer = client.extract(lines)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return {"used": False, "error": f"Ollama not reachable: {str(e)[:150]}"}
    except Exception as e:                                   # a bad reply never breaks extraction
        return {"used": False, "error": str(e)[:200]}
    report = {"used": True, "model": getattr(client, "model", "?"),
              "ms": round((time.perf_counter() - t0) * 1000),
              "filled": [], "agree": [], "disagree": [], "rejected": []}

    for field in TEXT_FIELDS:
        raw = answer.get(field)
        if raw in (None, "") or field not in field_map:
            continue
        raw = str(raw).strip()
        value = normalise(field, raw) or raw
        if not (on_page(field, raw, lines) or on_page(field, value, lines)):
            report["rejected"].append({"field": field, "value": raw, "why": "not printed on the page"})
            continue
        f = field_map[field]
        if f.value and _alnum(f.value) == _alnum(value):
            f.confidence = min(95.0, f.confidence + AGREE_BONUS)
            report["agree"].append(field)
        elif not f.value:
            field_map[field] = field_cls(field, value, FILL_CONF, "llm", [value])
            report["filled"].append(field)
        else:
            if value not in f.candidates:
                f.candidates = f.candidates + [value]
            report["disagree"].append({"field": field, "rules": f.value, "llm": value})

    for field in MONEY_FIELDS:
        amount = _as_money(answer.get(field))
        if amount is None or field not in field_map:
            continue
        if not money_on_page(amount, result.words):
            report["rejected"].append({"field": field, "value": f"{amount:.2f}", "why": "not printed on the page"})
            continue
        f = field_map[field]
        if f.value is None:
            field_map[field] = field_cls(field, f"{amount:.2f}", MONEY_FILL_CONF, "llm", [f"{amount:.2f}"])
            report["filled"].append(field)
        elif abs(float(f.value) - amount) < 0.011:
            f.confidence = min(99.0, f.confidence + 3)
            report["agree"].append(field)
        else:
            report["disagree"].append({"field": field, "rules": f.value, "llm": f"{amount:.2f}"})
            if field == "total_payable":
                checks.append(check_cls("llm_agrees_total_payable", False,
                                        f"rules read {f.value}, the local LLM reads {amount:.2f}"))
    return report
