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
  3. Its confidence comes from EVIDENCE ON THE PAGE, not from the LLM (Ollama
     reports no reliable probability). Evidence = the value is printed next to
     a label for that field ("PO No:", "Date:", a SUPPLIER heading, a legal
     suffix such as SDN BHD):
        agrees with the rules                     rules' confidence + 5 (at least 80 if labelled)
        rules empty, printed WITH a label         filled at 80 (quick check)
        rules empty, printed, no label            filled at 70 (must check)
        they DISAGREE: weighed by evidence (_arbitrate), not by the rules' score:
          rules' value taught by the user         rules kept
          rules' value cannot be the field        LLM (80 labelled / 72)
          only the LLM's value is labelled        LLM (78 if rules unsure, else 72)
          only the rules' value is labelled       rules kept
          both or neither labelled                rules kept, at most 74
        Every disagreement ends below 75 (checked); the other value stays a candidate.
     A value that cannot be its field (fits_field: an email as a name ...) is
     never used, and a rules value like that is flagged first (demote_misfits).
  4. Money is decided by the arithmetic checks, never by the LLM. If it reads
     a different total that IS printed on the page, that becomes a failed
     check ("llm_agrees_total_payable") and the receipt goes to review.

Settings (environment variables):
    LLM_ENABLED   1 to switch on (default off)
    LLM_PROVIDER  "ollama" (default): this local model;  "gemini": Google's
                  Gemini API, for a server that cannot run a model (see
                  llm_gemini.py for its settings and the privacy note)

    LLM_ENABLED and LLM_PROVIDER are the DEFAULT. Each /extract may choose for
    itself (?llm=off|ollama|gemini, the switch on the upload page); a choice
    is honoured when that provider is available (options()).
    LLM_MODEL     Ollama model name (default "llama3.2" = the 3B model)
    OLLAMA_URL    default http://127.0.0.1:11434
    LLM_TIMEOUT   seconds per receipt (default 90; a 3B model on CPU takes 5-30 s)
    LLM_MODE      "fallback" (default): only when a field is missing, unsure or
                  a check failed;  "always": every receipt (slower; for testing)
    LLM_MAX_PAGES how many page pictures a vision model gets (default 3: the
                  first pages and the last, where the totals are)
    LLM_DEBUG     1 prints every step of the LLM part to this terminal: why it
                  was (not) asked, the model, the exact text sent, the picture
                  sizes, the raw answer, and what was accepted or rejected.
                  It prints invoice text: for testing on your own machine only.
    LLM_VISION    "auto" (default): send the PAGE IMAGE as well as the OCR text
                  when the model can see (Ollama reports the "vision"
                  capability: llama3.2-vision, gemma3, qwen2.5vl, llava …);
                  "1" always send it; "0" text only.

Text or image?  "llama3.2" is a TEXT model: it cannot receive a picture, so it
is given the OCR lines. A VISION model also gets the picture, which lets it use
what the text loses: where things sit, what is large or bold, which block is
the seller's. The OCR text is still sent, and rule 2 above still holds: a
value the model reads off the picture is used only if the OCR also found it on
the page. The picture improves WHICH printed text is chosen for a field; it
never lets the model put text on the invoice that nothing else can confirm.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger("invosmart.llm")


def env(name: str, default: str = "") -> str:
    """A setting with stray spaces and quotes around it removed: `set X="a,b"`
    in Command Prompt keeps the quotes, and Google refuses a quoted API key."""
    v = (os.getenv(name, default) or "").strip()
    return v.strip("\"'").strip()


# ── LLM_DEBUG=1: a step-by-step trace in the ai-service terminal ─────────────
_trace_log = logging.getLogger("invosmart.llm.trace")


def debugging() -> bool:
    return env("LLM_DEBUG", "0").lower() in ("1", "true", "yes")


def trace(msg: str, *args) -> None:
    """Printed only with LLM_DEBUG=1 (to stderr, which uvicorn shows)."""
    if not debugging():
        return
    if not _trace_log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[LLM] %(message)s"))
        _trace_log.addHandler(h)
        _trace_log.setLevel(logging.INFO)
        _trace_log.propagate = False
    _trace_log.info(msg, *args)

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
    "buyer_phone": "customer / buyer's phone number, only if printed in the buyer's block",
    "supplier_address": "seller's postal address, every line, joined with ', '",
    "buyer_address": "customer / buyer's postal address (the 'Bill to' block), joined with ', '; null if none",
    "shipping_name": "name of the person or company the goods are shipped / delivered to; null if no such block",
    "shipping_address": "shipping / delivery address ('Ship to', 'Deliver to'), joined with ', '; null if none",
}
ADDRESS_FIELDS = ("supplier_address", "buyer_address", "shipping_address")

# One value, one field: a value the rules read as the BUYER's is never filled
# in, by the layout model or the LLM, as the SELLER's (and the reverse). A
# template invoice prints the customer's phone and name near the top, where a
# model trained on shop receipts expects the shop's.
SIBLINGS = {"supplier_phone": ("buyer_phone",), "buyer_phone": ("supplier_phone",),
            "supplier_name": ("buyer_name", "shipping_name"), "buyer_name": ("supplier_name",),
            "shipping_name": ("supplier_name",)}
_BLANK = {"", "null", "none", "n/a", "na", "nil", "-", "--", "unknown", "not printed", "not available"}


def blank(v) -> bool:
    """An answer that means "nothing": None, "", or the WORD "null" (a model
    sometimes writes it as text instead of returning an empty value)."""
    return v is None or (isinstance(v, str) and v.strip().lower() in _BLANK)


def owned_by_other(field: str, value: str, field_map: dict) -> str | None:
    """The sibling field that already holds this value, or None."""
    for other in SIBLINGS.get(field, ()):
        f = field_map.get(other)
        if f is not None and f.value and _alnum(f.value) == _alnum(value):
            return other
    return None
MONEY_FIELDS = {
    "total_payable": "final amount payable / grand total, a number like 45.50",
    "subtotal": "subtotal before tax and discounts, a number",
    "total_tax_amount": "total tax (SST / service tax) charged, a number",
}
FILL_CONF = 70.0          # printed, no supporting label: below the 75 review line, always checked
FILL_LABELLED_CONF = 80.0  # printed beside a label for that field: a quick check
REPLACE_CONF = 78.0        # replaced an unsure rules value, with label evidence
MONEY_FILL_CONF = 60.0
AGREE_BONUS = 5.0
UNSURE_BELOW = 75.0
CONTESTED_CONF = 72.0      # two readers disagree and the LLM had the better evidence: chosen, but checked
MISFIT_CONF = 35.0         # a value that cannot be that field (an email as a name): kept, but flagged
TAUGHT_SOURCES = ("memory", "template")   # what YOU taught (supplier memory, a learned layout): never overruled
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


VISION_PROMPT = (
    "You read Malaysian and international receipts and invoices for e-invoicing. You are given a "
    "PICTURE of one document and, below it, the OCR text of the same document (one numbered line "
    "per printed line; the OCR can misplace or misread words). Use the picture to understand the "
    "layout: which block is the seller, which is the customer, which number is the invoice number, "
    "which amount is the total. Then copy each requested value EXACTLY as printed, spelled as in "
    "the OCR text where the OCR has it. If a value is not printed, return null. Never guess, never "
    "compute. The seller is the company or person that issued the document and is paid, not the "
    "customer under 'Bill to' and not a marketplace or payment platform in the footer. Amounts "
    "are plain numbers without currency (45.50)."
)
IMAGE_MAX_SIDE = 1280     # per page: enough to read a receipt; larger only slows a local model down


def max_pages() -> int:
    try:
        return max(1, int(os.getenv("LLM_MAX_PAGES", "3")))
    except ValueError:
        return 3


def pick_pages(image, limit: int | None = None) -> list:
    """
    The page pictures a vision model is shown, each one page on its own.

    `image` is one picture (a photo, a one-page PDF) or a list of pages (a
    multi-page PDF). Pages are never stacked into one tall picture: shrunk to
    1280 px tall, a stack of three A4 pages is about 300 px wide and nothing
    on it can be read. With more pages than the limit, the first pages (seller,
    invoice number, date) and the LAST page (the totals) are kept.
    """
    if image is None:
        return []
    pages = [p for p in image if p is not None] if isinstance(image, (list, tuple)) else [image]
    limit = limit or max_pages()
    if len(pages) <= limit:
        return pages
    return pages[:limit - 1] + pages[-1:]


def encode_images(image, limit: int | None = None) -> list[str]:
    """Every picked page as base64 JPEG (see pick_pages), in page order."""
    return [b for b in (encode_image(p) for p in pick_pages(image, limit)) if b]


def encode_image(image, max_side: int = IMAGE_MAX_SIDE) -> str | None:
    """ONE page picture (BGR / grey numpy array) as base64 JPEG for Ollama, or None."""
    try:
        import cv2
        h, w = image.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode() if ok else None
    except Exception:
        return None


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
        self._vision: bool | None = None

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def vision(self) -> bool:
        """Can this model be sent the page picture? LLM_VISION=1/0 decides;
        otherwise Ollama is asked once what the model can do (/api/show)."""
        want = os.getenv("LLM_VISION", "auto").lower()
        if want in ("0", "false", "no", "off"):
            return False
        if want in ("1", "true", "yes", "on"):
            return True
        if self._vision is None:
            try:
                info = self._post("/api/show", {"model": self.model}, 5)
                self._vision = "vision" in (info.get("capabilities") or [])
            except Exception:
                self._vision = False
        return self._vision

    def extract(self, lines: list[str], image_b64: str | list[str] | None = None,
                timeout: float | None = None) -> dict:
        """`image_b64`: one base64 page picture, or a list of them in page order.
        `timeout`: seconds for this call (default LLM_TIMEOUT)."""
        images = [image_b64] if isinstance(image_b64, str) else list(image_b64 or [])
        user = {"role": "user", "content": build_prompt(lines)}
        if images:
            user["images"] = images                    # Ollama: base64 pictures ride on the message
            if len(images) > 1:
                user["content"] = (f"The {len(images)} pictures are pages of ONE document, in order.\n\n"
                                   + user["content"])
        reply = self._post("/api/chat", {
            "model": self.model,
            "messages": [{"role": "system", "content": VISION_PROMPT if images else SYSTEM_PROMPT}, user],
            "stream": False,
            "format": _schema(),                       # Ollama structured output: JSON in this shape
            "options": {"temperature": 0, "num_ctx": 4096 + 4096 * len(images) if images else 4096},
            "keep_alive": "10m",                       # keep the model loaded between receipts
        }, timeout or self.timeout)
        content = (reply.get("message") or {}).get("content") or "{}"
        data = json.loads(content)
        return data if isinstance(data, dict) else {}

    def chat_json(self, system: str, user: str, schema: dict, timeout: float | None = None) -> dict:
        """One text-only chat call answered as JSON in `schema` (temperature 0)."""
        reply = self._post("/api/chat", {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_ctx": 4096},
            "keep_alive": "10m",
        }, timeout or self.timeout)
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


CHOICES = ("off", "ollama", "gemini")


def set_choice(choice: str | None) -> None:
    """This request's LLM: "off", "ollama", "gemini", or None for the default
    (LLM_ENABLED / LLM_PROVIDER). Per worker thread, like the time budget;
    /extract sets it on every request, so one request's choice never leaks
    into the next one served by the same thread."""
    _budget.choice = choice if choice in CHOICES else None


def choice() -> str | None:
    return getattr(_budget, "choice", None)


def _env_enabled() -> bool:
    return env("LLM_ENABLED", "0").lower() in ("1", "true", "yes")


def default_client():
    """The server's own LLM (LLM_ENABLED / LLM_PROVIDER), whatever any request chose: for /health."""
    if not _env_enabled():
        return None
    if provider() == "gemini":
        from .llm_gemini import GeminiClient
        return GeminiClient()
    return OllamaClient()


def enabled() -> bool:
    if _OVERRIDE is not None:
        return True
    c = choice()
    if c is not None:
        return c != "off"
    return _env_enabled()


def default_choice() -> str:
    """What the upload page starts on: the server's own setting."""
    return provider() if _env_enabled() else "off"


def options() -> dict:
    """
    Which LLMs this server can use now, for the switch on the upload page.
    Ollama: running and its model downloaded. Gemini: a key and model names set.
    The reason says why one cannot be picked; nothing secret is returned.
    """
    ollama = OllamaClient()
    st = ollama.status()
    if not st.get("reachable"):
        o = {"id": "ollama", "available": False, "model": ollama.model,
             "reason": "Ollama is not running on this server"}
    elif not st.get("model_downloaded"):
        o = {"id": "ollama", "available": False, "model": ollama.model,
             "reason": f"The model {ollama.model} is not downloaded (ollama pull {ollama.model})"}
    else:
        o = {"id": "ollama", "available": True, "model": ollama.model, "reason": None}

    from .llm_gemini import GeminiClient
    g = GeminiClient().status()
    if not g["key_set"]:
        gm = {"id": "gemini", "available": False, "reason": "No Gemini API key is set on this server"}
    elif not g["models"]:
        gm = {"id": "gemini", "available": False, "reason": "No Gemini model is named (GEMINI_MODELS)"}
    elif all(m["state"] == "resting" for m in g["models"]):
        gm = {"id": "gemini", "available": False,
              "reason": "Every Gemini model is out of quota for now (until " +
                        min(m.get("until", "") for m in g["models"]) + ")"}
    else:
        gm = {"id": "gemini", "available": True, "reason": None}
    gm["models"] = g["models"]
    gm["sends_image"] = g["sends_image"]

    return {"default": default_choice(),
            "options": [{"id": "off", "available": True, "reason": None}, o, gm]}


def wants_image() -> bool:
    """Is an LLM on that would be sent the page picture? (main.py renders a PDF page only then.)"""
    client = get_llm()
    try:
        return bool(client is not None and getattr(client, "vision", None) and client.vision())
    except Exception:
        return False


# ── Time budget ──────────────────────────────────────────────────────────────
# /extract sets a deadline for the whole read (main.EXTRACT_BUDGET_S). The LLM
# runs last and gets only the time left, so a slow model (or one still
# loading) never makes the backend give up on an otherwise finished read.
# Per thread: each request is read on its own worker thread.
_budget = threading.local()
MIN_LLM_SECONDS = 8          # less than this left: not worth starting the model


def set_deadline(deadline: float | None) -> None:
    """time.perf_counter() value by which the LLM must have answered (None: no limit)."""
    _budget.deadline = deadline


def time_left() -> float | None:
    d = getattr(_budget, "deadline", None)
    return None if d is None else d - time.perf_counter()


def provider() -> str:
    """Which LLM: "ollama" (default, local) or "gemini" (Google's API)."""
    p = env("LLM_PROVIDER", "ollama").lower()
    return p if p in ("ollama", "gemini") else "ollama"


def get_llm():
    if _OVERRIDE is not None:
        return _OVERRIDE
    if not enabled():
        return None
    if (choice() or provider()) == "gemini":
        from .llm_gemini import GeminiClient
        return GeminiClient()
    return OllamaClient()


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
# Printed short: "Jul 13th, 2021", "13 Okt 2025", "Sept 3 2024".
_SHORT = (("jan",), ("feb",), ("mar", "mac"), ("apr",), ("may", "mei"), ("jun",), ("jul",),
          ("aug", "ogo"), ("sep", "sept"), ("oct", "okt"), ("nov",), ("dec", "dis"))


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
    for name in (_MONTHS[mo - 1], _MALAY[mo - 1], *_SHORT[mo - 1]):
        for day in (str(d), f"{d:02d}", f"{d}{suffix}"):
            out += [f"{day} {name} {y}", f"{name} {day} {y}"]
    return out


def on_page(field: str, value: str, lines: list[str]) -> bool:
    """Is this value printed on the page? Checked line by line, ignoring spaces
    and punctuation (OCR may split "W10-1808-3200 0001"). An address spans
    lines: each of its parts must be printed somewhere."""
    if field in ADDRESS_FIELDS:
        parts = [_alnum(p) for p in re.split(r"[,\n]", str(value))]
        parts = [p for p in parts if len(p) >= 3]
        page = [_alnum(t) for t in lines]
        return bool(parts) and all(any(p in ln for ln in page) for p in parts)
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
        return round(abs(float(re.sub(r"[^\d.\-]", "", str(v)))), 2)     # "$957", "RM 12.50", "€87"
    except ValueError:
        return None


# ── Does a value look like the field it is in? ─────────────────────────────
_RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_RE_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|my|io|co)(?:\.[a-z]{2})?\b")
_RE_PHONEISH = re.compile(r"^[\s+()\-./\d]{7,}$")
NAME_FIELDS = ("supplier_name", "buyer_name", "shipping_name")
# Words that only ever LABEL something: a "name" made of nothing else is a label.
_LABEL_WORDS = {"invoice", "inv", "invois", "no", "num", "number", "date", "tarikh", "bill", "billed", "to",
                "ship", "sold", "customer", "buyer", "seller", "supplier", "name", "nama", "tel", "phone",
                "address", "alamat", "total", "subtotal", "tax", "receipt", "resit", "ref", "due", "page",
                "kepada", "pelanggan", "description", "qty", "amount", "terms", "of", "the", "and"}


def fits_field(field: str, value) -> tuple[bool, str]:
    """
    (True, "") when `value` could be this field; else (False, why). Shape only,
    never meaning: it stops an email being taken as a name, not a wrong name.
    """
    v = str(value or "").strip()
    if not v:
        return False, "empty"
    letters = len(re.findall(r"[A-Za-z]", v))
    digits = len(re.findall(r"\d", v))
    if field in NAME_FIELDS:
        if _RE_EMAIL.search(v):
            return False, "an email address, not a name"
        if _RE_URL.fullmatch(v.strip()) or (_RE_URL.search(v) and letters < 12):
            return False, "a web address, not a name"
        if _RE_PHONEISH.match(v):
            return False, "a phone number, not a name"
        if letters < 2:
            return False, "no letters"
        words = re.findall(r"[a-z]+", v.lower())
        if words and all(w in _LABEL_WORDS for w in words):
            return False, "a label, not a name"
    elif field in ("supplier_phone", "buyer_phone"):
        if _RE_EMAIL.search(v) or not (7 <= digits <= 16) or letters > 3:
            return False, "not a phone number"
    elif field == "tin":
        if not re.fullmatch(r"(?:[A-Z]{1,2}\d{8,12}|EI\d{11}|\d{12})", re.sub(r"[\s-]", "", v.upper())):
            return False, "not a TIN"
    elif field == "invoice_number":
        if digits == 0 or _RE_EMAIL.search(v) or len(v) > 40:
            return False, "not a document number"
    elif field in ("supplier_address", "buyer_address", "shipping_address"):
        if _RE_EMAIL.fullmatch(v) or letters < 4:
            return False, "not an address"
    return True, ""


def demote_misfits(field_map: dict) -> list[dict]:
    """
    Before the LLM step (and with no LLM at all): a value the rules read that
    cannot be its field keeps its place but drops to MISFIT_CONF, so the review
    flags it and a labelled LLM value may replace it. Returns what was demoted.
    """
    out = []
    for key in NAME_FIELDS + ("supplier_phone", "buyer_phone", "tin", "invoice_number"):
        f = field_map.get(key)
        if f is None or not f.value or f.source in TAUGHT_SOURCES:
            continue
        ok, why = fits_field(key, f.value)
        if not ok and f.confidence > MISFIT_CONF:
            f.confidence = MISFIT_CONF
            out.append({"field": key, "value": f.value, "why": why})
    return out


# Words that label each field on a document. Evidence that a printed value IS
# that field: one of these sits before it on its line or on the line above.
FIELD_LABELS = {
    "supplier_name": ["supplier", "vendor", "seller", "sold by", "from", "pembekal", "penjual", "merchant"],
    "registration_no": ["reg", "registration", "co no", "company no", "roc", "ssm", "brn", "no syarikat"],
    "tin": ["tin", "tax id", "no cukai"],
    "sst": ["sst", "service tax no", "sales tax no"],
    "supplier_phone": ["tel", "phone", "telefon", "fax", "hp", "contact"],
    "buyer_phone": ["tel", "phone", "telefon", "hp", "contact", "mobile", "bill to", "billed to", "customer"],
    "supplier_address": ["address", "alamat", "from"],
    "buyer_address": ["bill to", "billed to", "sold to", "customer", "address", "alamat", "kepada"],
    "shipping_name": ["ship to", "deliver to", "delivery", "shipping", "consignee"],
    "shipping_address": ["ship to", "deliver to", "delivery address", "shipping address", "alamat penghantaran"],
    "invoice_number": ["invoice", "inv", "receipt", "resit", "bill", "doc", "ref", "order", "po", "slip", "no",
                       "number", "invois", "docket"],
    "issue_date": ["date", "tarikh", "dated", "issued"],
    "issue_time": ["time", "masa"],
    "buyer_name": ["bill to", "sold to", "customer", "buyer", "kepada", "invoice to", "ship to", "pelanggan",
                   "name", "nama"],
}
_RE_LEGAL = re.compile(r"\b(sdn\.?\s*bhd|bhd|berhad|plt|enterprise|trading|ltd|llc|inc|pbc)\b", re.I)


def has_label(field: str, value: str, lines: list[str]) -> bool:
    """Is `value` printed beside a label that names `field`? Looks at the words
    in front of it on its own line, then at the line above (a heading)."""
    if field == "supplier_name" and _RE_LEGAL.search(value or ""):
        return True                                   # a registered name carries its own evidence
    forms = _forms(field, value)
    if not forms:
        return False
    keys = FIELD_LABELS.get(field, [])
    for i, t in enumerate(lines):
        if not any(f in _alnum(t) for f in forms):
            continue
        before = re.sub(r"[^a-z ]", " ", _prefix_before(t, forms).lower()).split()[-4:]
        above = re.sub(r"[^a-z ]", " ", lines[i - 1].lower()).split()[-6:] if i > 0 else []
        for words in (before, above):
            phrase = " " + " ".join(words) + " "
            if any(f" {k} " in phrase for k in keys):
                return True
    return False


def _prefix_before(line: str, forms: list[str]) -> str:
    """The text of `line` before the first character of the value."""
    for k in range(len(line)):
        if any(_alnum(line[k:]).startswith(f) for f in forms):
            return line[:k]
    return ""


def should_run(field_map: dict, checks: list) -> bool:
    return bool(why_run(field_map, checks))


def why_run(field_map: dict, checks: list) -> str:
    """Why the LLM is asked on this receipt ("" = it is not needed)."""
    if os.getenv("LLM_MODE", "fallback").lower() == "always":
        return "LLM_MODE=always"
    failed = [c.name for c in checks if not c.ok]
    if failed:
        return "a check failed: " + ", ".join(failed)
    for k in list(TEXT_FIELDS)[:7] + ["total_payable"]:      # the fields an invoice cannot do without
        f = field_map.get(k)
        if k in ("registration_no", "tin", "sst", "supplier_phone", "buyer_phone"):
            continue                                        # often legitimately not printed
        if f is None or not f.value:
            return f"{k} is missing"
        if f.confidence < UNSURE_BELOW:
            return f"{k} is unsure ({round(f.confidence)} < {UNSURE_BELOW})"
    return ""


def _arbitrate(field: str, f, value: str, llm_labelled: bool, lines: list[str]) -> tuple[str, float, str]:
    """
    The rules read f.value, the LLM read `value` (printed on the page), and
    they differ. Returns (winner, confidence, why). In order:

      1. A value YOU taught (supplier memory, a learned layout) is kept.
      2. A value that cannot be the field loses to one that can
         (an email address read as a buyer name).
      3. A value printed beside a label for the field beats one that is not.
      4. Both labelled, or neither: the rules' value stays.
    Every real disagreement ends below the review line (< 75), so you are
    asked to check it instead of one reader winning silently. The other value
    stays a choice in the review either way.
    """
    if f.source in TAUGHT_SOURCES:
        return "rules", f.confidence, "learned from your corrections"
    rules_fits, rules_why = fits_field(field, f.value)
    if not rules_fits:
        return "llm", FILL_LABELLED_CONF if llm_labelled else CONTESTED_CONF, f"the rules' value is {rules_why}"
    rules_labelled = has_label(field, f.value, lines)
    if llm_labelled and not rules_labelled:
        if f.confidence < UNSURE_BELOW:
            return "llm", REPLACE_CONF, "printed beside its label; the rules were unsure"
        return "llm", CONTESTED_CONF, "printed beside its label; the rules' value is not"
    if rules_labelled and not llm_labelled:
        return "rules", min(f.confidence, 95.0), "the rules' value is printed beside its label"
    return "rules", min(f.confidence, UNSURE_BELOW - 1), "both are printed; please check"


def apply(result, field_map: dict, checks: list, field_cls, check_cls, normalise) -> dict:
    """_apply, with which LLM this read was set to use ("off", "ollama", "gemini")."""
    c = choice() or (default_choice() if _OVERRIDE is None else "test")
    trace("── choice: %s (%s)", c, "from the upload page" if choice() else "server default")
    report = _apply(result, field_map, checks, field_cls, check_cls, normalise)
    report["choice"] = c
    if debugging():
        for k in ("filled", "replaced", "agree", "disagree", "rejected"):
            if report.get(k):
                trace("%-9s %s", k + ":", report[k])
        trace("── result: %s", "used" if report.get("used") else
              (report.get("skipped") or report.get("error") or "not used"))
    return report


def _apply(result, field_map: dict, checks: list, field_cls, check_cls, normalise) -> dict:
    """Merge the LLM's answer into field_map. `normalise(field, value)` turns a
    raw value into the field's normal form (the same function the layout model
    uses), so "3 Jan 2025" and "2025-01-03" compare equal."""
    client = get_llm()
    if client is None:
        trace("LLM is off for this read")
        return {"used": False}
    reason = why_run(field_map, checks)
    if not reason:
        trace("not asked: every key field was read confidently")
        return {"used": False, "skipped": "every key field was read confidently"}
    trace("asked because %s; client: %s", reason, type(client).__name__)
    lines = [l.text for l in result.lines]
    # A model that can see also gets the page picture (see the note at the top).
    images: list[str] = []
    image = getattr(result, "image", None)
    if image is not None and getattr(client, "vision", None) and client.vision():
        images = encode_images(image)
    left = time_left()
    if left is not None and left < MIN_LLM_SECONDS:
        return {"used": False, "skipped": f"no time left ({max(0, round(left))} s) — returned without the LLM"}
    timeout = getattr(client, "timeout", None)
    if left is not None:
        timeout = max(1.0, min(timeout or left, left - 2))
    t0 = time.perf_counter()
    # Only a budgeted call (from /extract) passes a timeout; other callers keep
    # the client's own LLM_TIMEOUT.
    kw = {"timeout": timeout} if left is not None else {}
    if debugging():
        trace("system prompt: %s", "VISION_PROMPT" if images else "SYSTEM_PROMPT")
        trace("text sent (%d OCR lines):\n%s", len(lines), build_prompt(lines))
        trace("pictures sent: %s", ", ".join(f"{len(b) * 3 // 4 // 1024} KB" for b in images) or "none")
    try:
        if images:
            answer = client.extract(lines, image_b64=images, **kw)
        else:
            answer = client.extract(lines, **kw)
        trace("raw answer (%d ms): %s", round((time.perf_counter() - t0) * 1000), json.dumps(answer, ensure_ascii=False))
    except TimeoutError:
        return {"used": False, "error": f"the LLM took longer than {round(timeout or 0)} s — returned without it"}
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            return {"used": False, "error": f"the LLM took longer than {round(timeout or 0)} s — returned without it"}
        return {"used": False, "error": f"Ollama not reachable: {str(e)[:150]}"}
    except ConnectionError as e:
        return {"used": False, "error": f"Ollama not reachable: {str(e)[:150]}"}
    except Exception as e:                                   # a bad reply never breaks extraction
        trace("failed: %s", e)
        return {"used": False, "error": str(e)[:200]}
    report = {"used": True, "provider": "gemini" if hasattr(client, "last_model") else "ollama",
              "model": getattr(client, "last_model", None) or getattr(client, "model", "?"),
              "image_sent": bool(images),
              "images_sent": len(images),
              "ms": round((time.perf_counter() - t0) * 1000),
              "filled": [], "agree": [], "replaced": [], "disagree": [], "rejected": []}

    for field in TEXT_FIELDS:
        raw = answer.get(field)
        if blank(raw) or field not in field_map:
            continue                                         # "null" as text is no answer, not a rejection
        raw = str(raw).strip()
        value = normalise(field, raw) or raw
        if not (on_page(field, raw, lines) or on_page(field, value, lines)):
            report["rejected"].append({"field": field, "value": raw, "why": "not printed on the page"})
            continue
        f = field_map[field]
        owner = owned_by_other(field, value, field_map)
        if owner and not (f.value and _alnum(f.value) == _alnum(value)):
            report["rejected"].append({"field": field, "value": raw, "why": f"already read as {owner}"})
            continue
        labelled = has_label(field, raw, lines) or has_label(field, value, lines)
        llm_fits, llm_why = fits_field(field, value)
        if not llm_fits:
            report["rejected"].append({"field": field, "value": raw, "why": llm_why})
            continue
        if f.value and _alnum(f.value) == _alnum(value):
            # Two readers agree. With a label behind it that is strong evidence.
            f.confidence = min(95.0, max(f.confidence + AGREE_BONUS, FILL_LABELLED_CONF if labelled else 0.0))
            report["agree"].append(field)
            continue
        if not f.value:
            conf = FILL_LABELLED_CONF if labelled else FILL_CONF
            field_map[field] = field_cls(field, value, conf, "llm", [value])
            report["filled"].append({"field": field, "value": value, "label_evidence": labelled})
            continue

        # They disagree. Weigh the EVIDENCE, not the rules' own score: the
        # LLM's value is already proven printed on the page (above).
        winner, conf, why = _arbitrate(field, f, value, labelled, lines)
        if winner == "llm":
            old = [f.value] + [c for c in f.candidates if c and c != f.value]
            field_map[field] = field_cls(field, value, conf, "llm",
                                         [value] + [c for c in old if c != value][:2])
            report["replaced"].append({"field": field, "rules": f.value, "llm": value, "why": why})
        else:
            if value not in f.candidates:
                f.candidates = f.candidates + [value]
            f.confidence = min(f.confidence, conf)
            report["disagree"].append({"field": field, "rules": f.value, "llm": value,
                                       "label_evidence": labelled, "kept": "rules", "why": why})

    for field in MONEY_FIELDS:
        amount = None if blank(answer.get(field)) else _as_money(answer.get(field))
        if amount is None or field not in field_map:
            continue
        if not money_on_page(amount, result.words):
            report["rejected"].append({"field": field, "value": f"{amount:.2f}", "why": "not printed on the page"})
            continue
        f = field_map[field]
        if f.value is None:
            field_map[field] = field_cls(field, f"{amount:.2f}", MONEY_FILL_CONF, "llm", [f"{amount:.2f}"])
            report["filled"].append({"field": field, "value": f"{amount:.2f}", "label_evidence": False})
        elif abs(float(f.value) - amount) < 0.011:
            f.confidence = min(99.0, f.confidence + 3)
            report["agree"].append(field)
        else:
            report["disagree"].append({"field": field, "rules": f.value, "llm": f"{amount:.2f}"})
            if field == "total_payable":
                checks.append(check_cls("llm_agrees_total_payable", False,
                                        f"rules read {f.value}, the local LLM reads {amount:.2f}"))
    return report
