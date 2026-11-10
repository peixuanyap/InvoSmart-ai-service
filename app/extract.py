"""
Stage 4a — header / footer field mapping (rule layer) + orchestration.

Three techniques, in order of reliability:
  1. PATTERN   — the value has a shape only it can have (TIN, SST no, dates).
  2. ANCHOR    — the value sits next to a known label ("TOTAL", "JUMLAH").
  3. POSITION  — layout fallback (supplier name = tallest text at the top).

Line items, bill totals and the arithmetic reconciliation now live in
items.py; this module extracts the document-level fields and assembles the
final payload.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from datetime import datetime

from .ocr import Line, OcrResult, Word, regroup_columns
from . import items as _items
from . import emphasis as _emph
from . import learning as _learning
from . import llm as _llm
from .kie_model import get_kie
from .memory import get_store

# ── Patterns ─────────────────────────────────────────────────────────────────
RE_TIN = re.compile(r"(?<![A-Z0-9])(?:IG|OG|SG|C|D|E|F|J|K|L|N|P|PT|TA|TC|TN|TR|TP|TJ)\s?\d{9,12}(?!\d)", re.I)
RE_SST = re.compile(r"\b[A-Z]\d{2}-\d{4}-\d{8}\b", re.I)
RE_BRN = re.compile(r"\b(?:\d{12}|\d{6,7}-[A-Z])\b")
RE_BRN_SUFFIXED = re.compile(r"\b(\d{9,12})\s*\(\s*(\d{5,9}-?[A-Z])\s*\)")
# "Company Reg No. :289892V", "Co. Reg. No: 123456-X", "SSM: 202001012345"
RE_BRN_ANCHORED = re.compile(r"(?:reg(?:istration)?\.?\s*no\.?|roc\s*no\.?|co\.?\s*no\.?|ssm(?:\s*no\.?)?|"
                             r"business\s*reg)\s*[:.]?\s*([0-9]{6,12}-?[A-Z]?)\b", re.I)
RE_NRIC = re.compile(r"\b\d{6}-\d{2}-\d{4}\b")
RE_PERCENT = re.compile(r"(\d{1,2}(?:\.\d{1,2})?)\s*%")
RE_TIME_COLON = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*(AM|PM)?\b", re.I)
RE_TIME_DOT = re.compile(r"(?<![$.\d,])\b([01]?\d|2[0-3])\.([0-5]\d)\b(?!\d|\.\d|\s*(?:AM|PM)?\s*(?:RM|USD|MYR|%))", re.I)
RE_INVOICE_NO = re.compile(r"\b[A-Z]{1,6}[-/]?\d{2,6}[-/]?\d{0,6}\b")
RE_RECEIPT_NO = re.compile(r"\b\d{3,4}-\d{1,4}-\d{4,10}\b")
RE_MY_PHONE = re.compile(r"(?:tel|phone|fax|whatsapp|hp|h/p)?\s*[:.]?\s*(?<![\d-])(\+?6?0\d{1,2}[-\s]?\d{3,4}[-\s]?\d{3,4})", re.I)
# North American "800-123-4567" / "(800) 123-4567": used only on a document that says it is from the US.
RE_US_PHONE = re.compile(r"(?<![\d-])(?:\+?1[-\s.]?)?\(?(\d{3})\)?[-\s.]?(\d{3})[-\s.](\d{4})(?![\d-])")

DATE_PATTERNS: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"), ["%Y-%m-%d"]),
    (re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{4})\b"), ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"]),
    (re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{2})\b"), ["%d/%m/%y", "%d-%m-%y", "%d.%m.%y"]),
    (re.compile(r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b"), ["%d %b %Y", "%d %B %Y"]),
    (re.compile(r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2})(?!\d)"), ["%d %b %y", "%d %B %y"]),
    (re.compile(r"\b(\d{1,2}[-/][A-Za-z]{3}[-/]\d{2,4})\b"), ["%d-%b-%Y", "%d-%b-%y", "%d/%b/%Y", "%d/%b/%y"]),
    (re.compile(r"\b([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b"), ["%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y"]),
]

ANCHORS = {
    "invoice_number": ["invoice no", "invoice number", "inv no", "inv.no", "inv #", "no invois", "no. invois",
                       "resit no", "no resit", "receipt no", "receipt #", "bill no", "doc no", "tax invoice no",
                       "ref no", "trans no", "order no", "slip no", "chk no", "check no",
                       "po no", "po number", "p o no", "purchase order no", "purchase order number"],
    "issue_date":     ["date", "tarikh", "invoice date", "tarikh invois", "dated", "issued on"],
    "issue_time":     ["time", "masa"],
    "buyer_name":     ["customer name", "buyer name", "nama pelanggan", "bill to", "sold to", "customer", "pelanggan",
                       "buyer", "kepada", "invoice to", "ship to"],
    "total_tax_amount": ["sst", "gst", "service tax", "sales tax", "cukai", "tax", "total tax"],
}

TAX_TYPE_HINTS = {
    "01": ["sales tax", "cukai jualan"],
    "02": ["service tax", "cukai perkhidmatan", "svc tax", "service charge"],
    "03": ["tourism tax", "cukai pelancongan"],
    "06": ["not applicable", "zero rated", "tax exempt", "no tax"],
}

PAYMENT_MODE_HINTS = {
    "01": ["cash", "tunai"],
    "02": ["cheque", "cek"],
    "03": ["bank transfer", "online transfer", "pindahan bank", "fpx", "duitnow", "ibg", "transfer",
           "online banking", "internet banking", "jompay", "bank in", "instant transfer", "maybank2u", "m2u",
           "cimb clicks", "perbankan internet"],
    "04": ["credit card", "visa", "mastercard", "master card", "amex", "kad kredit", "credit"],
    "05": ["debit card", "kad debit", "debit", "mydebit"],
    "06": ["e-wallet", "ewallet", "touch n go", "touch 'n go", "tng", "grabpay", "boost", "shopeepay",
           "setel", "bigpay", "qr pay", "qrpay", "wallet"],
    "07": ["digital bank"],
}

GENERIC_TITLES = {
    "invoice", "tax invoice", "receipt", "official receipt", "cash bill", "cash sales", "cash sale",
    "quotation", "statement", "credit note", "debit note", "simplified invoice", "e-invoice",
    "resit", "invois", "invois cukai", "sebut harga", "penyata", "bill", "sales receipt", "customer copy",
    "duplicate copy", "copy", "welcome", "thank you",
    "order receipt", "payment receipt", "e-receipt", "tax receipt", "purchase receipt", "delivery order",
    "purchase order", "sales order", "proforma invoice", "pro forma invoice", "packing list", "pesanan belian",
}
COMPANY_SUFFIXES = ("SDN BHD", "SDN. BHD", "BHD", "BERHAD", "ENTERPRISE", "TRADING", "RESTORAN",
                    "RESTAURANT", "CAFE", "KEDAI", "PLT", "PBC", "LLC", "LTD", "INC", "CORP", "LLP",
                    "PHARMACY", "FARMASI", "KLINIK", "CLINIC", "MART", "STORE", "SUPERMARKET", "BISTRO")


@dataclass
class FieldResult:
    key: str
    value: str | None
    confidence: float
    source: str
    candidates: list[str]
    bbox: tuple[int, int, int, int] | None = None

    def dict(self) -> dict:
        return asdict(self)


# ── Helpers ──────────────────────────────────────────────────────────────────
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _find_anchor_lines(result: OcrResult, keys: list[str]) -> list[tuple[Line, str]]:
    hits = []
    for line in result.lines:
        t = _norm(line.text)
        for k in keys:
            if k in t:
                hits.append((line, k))
                break
    return hits


def _value_after_anchor(line: Line, anchor: str) -> str | None:
    t = line.text
    idx = _norm(t).find(anchor)
    if idx < 0:
        return None
    # map the normalised index back approximately: search the raw text case-insensitively
    m = re.search(re.escape(anchor).replace(r"\ ", r"\s*"), t, re.I)
    tail = t[m.end():] if m else t[idx + len(anchor):]
    tail = re.sub(r"^[\s:.\-#=]+", "", tail).strip()
    return tail or None


# ── OCR confusion repair (for pattern fields) ────────────────────────────────
TO_DIGIT = {"O": "0", "o": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "l": "1", "|": "1", "!": "1",
            "]": "1", ")": "1", "}": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "G": "6",
            "b": "6", "g": "9", "q": "9", "T": "7", "A": "4"}
TO_ALPHA = {"€": "C", "(": "C", "[": "C", "0": "O", "1": "I", "5": "S", "8": "B", "6": "G"}
TIN_PREFIXES = ("IG", "OG", "SG", "C", "D", "E", "F", "J", "K", "L", "N", "P", "PT", "TA", "TC", "TN", "TR", "TP", "TJ")


def _digits(s: str) -> str:
    return "".join(TO_DIGIT.get(ch, ch) for ch in s)


def _repair_tin(token: str) -> str | None:
    t = re.sub(r"[^A-Za-z0-9€(\[\])|!}]", "", token)
    if not (9 <= len(t) <= 14):
        return None
    for plen in (2, 1):
        if len(t) <= plen:
            continue
        head = "".join(TO_ALPHA.get(ch, ch) for ch in t[:plen]).upper()
        tail = _digits(t[plen:])
        if head in TIN_PREFIXES and tail.isdigit() and 9 <= len(tail) <= 12:
            return head + tail
    return None


def _repair_sst(token: str) -> str | None:
    t = re.sub(r"[^A-Za-z0-9€(\[\])|!}-]", "", token)
    parts = t.split("-")
    if len(parts) != 3:
        return None
    a, b, c = parts
    if len(a) != 3 or len(b) != 4 or len(c) != 8:
        return None
    head = "".join(TO_ALPHA.get(ch, ch) for ch in a[:1]).upper() + _digits(a[1:])
    cand = f"{head}-{_digits(b)}-{_digits(c)}"
    return cand if RE_SST.fullmatch(cand) else None


def _tokens_near(result: OcrResult, labels: list[str]) -> list[str]:
    near: list[str] = []
    for line in result.lines:
        t = _norm(line.text)
        if any(lb in t for lb in labels):
            near.extend(line.text.replace(":", " ").split())
    return near


# ── Field extractors ─────────────────────────────────────────────────────────
def extract_tin(result: OcrResult, supplier: str | None = None) -> FieldResult:
    exact = list(dict.fromkeys(m.replace(" ", "").upper() for m in RE_TIN.findall(result.raw_text)))
    exact = [v for v in exact if not _belongs_to_other_entity(result, v, supplier)]
    # Matches "TIN: C 2345678901" and "TIN:C2345678901" but not a TIN glued
    # to the next token ("…8901SST") or an SST number.
    if exact:
        return FieldResult("tin", exact[0], 95 if len(exact) == 1 else 78, "pattern", exact)
    for scope, conf in ((_tokens_near(result, ["tin", "no cukai", "tax id", "tax identification"]), 82),
                        (result.raw_text.split(), 68)):
        repaired = list(dict.fromkeys(r for r in (_repair_tin(tok) for tok in scope) if r))
        if repaired:
            return FieldResult("tin", repaired[0], conf, "pattern+repair", repaired)
    return FieldResult("tin", None, 0, "pattern", [])


_RE_ENTITY = re.compile(r"((?:[A-Z][\w&.'-]*\s+){1,6}(?:Sdn\.?\s*Bhd\.?|Berhad|Bhd\.?))", re.I)


def _belongs_to_other_entity(result: OcrResult, value: str, supplier: str | None) -> bool:
    """
    A tax number printed in a sentence about ANOTHER company is that
    company's number. A marketplace receipt carries the platform's own:
        "This document is issued by Shopee Mobile Malaysia Sdn Bhd ... SST
         Registration No. W10-1808-32001158 ..."
    which is Shopee's SST, not the seller's.
    """
    if not supplier:
        return False
    sup = _norm(supplier)[:12]
    lines = result.lines
    for i, ln in enumerate(lines):
        if value not in ln.text.upper().replace(" ", "") and value not in ln.text.upper():
            continue
        window = " ".join(l.text for l in lines[max(0, i - 3):i + 1])
        names = [_norm(m.group(1)) for m in _RE_ENTITY.finditer(window)]
        if names and not any(sup and sup in n_ for n_ in names):
            return True
    return False


def extract_sst(result: OcrResult, supplier: str | None = None) -> FieldResult:
    exact = [v.upper() for v in dict.fromkeys(RE_SST.findall(result.raw_text))]
    exact = [v for v in exact if not _belongs_to_other_entity(result, v, supplier)]
    if exact:
        return FieldResult("sst", exact[0].upper(), 92, "pattern", exact)
    if RE_SST.search(result.raw_text):
        return FieldResult("sst", None, 0, "pattern", [])      # only another company's number is printed
    for scope, conf in ((_tokens_near(result, ["sst", "sales tax", "service tax"]), 80),
                        (result.raw_text.split(), 62)):
        repaired = list(dict.fromkeys(r for r in (_repair_sst(tok) for tok in scope) if r))
        if repaired:
            return FieldResult("sst", repaired[0], conf, "pattern+repair", repaired)
    return FieldResult("sst", None, 0, "pattern", [])


def extract_registration_no(result: OcrResult, item_start: int) -> FieldResult:
    suffixed = RE_BRN_SUFFIXED.search(result.raw_text)
    if suffixed:
        return FieldResult("registration_no", suffixed.group(1), 92, "pattern",
                           [suffixed.group(1), suffixed.group(2)])
    header_text = "\n".join(l.text for l in result.lines[:item_start])
    anchored = RE_BRN_ANCHORED.search(header_text)
    if anchored and not RE_SST.search(anchored.group(0)):
        val = anchored.group(1).upper()
        if not re.fullmatch(r"[A-Z]\d{2}-\d{4}", val[:8]):
            return FieldResult("registration_no", val, 88, "anchor", [val])
    brns = list(dict.fromkeys(RE_BRN.findall(header_text)))
    # Exclude anything that is a phone number or a TIN-adjacent number.
    brns = [b for b in brns if not re.search(r"\b0\d{9,10}\b", b)]
    if not brns:
        return FieldResult("registration_no", None, 0, "pattern", [])
    return FieldResult("registration_no", brns[0], 78, "pattern", brns)


_RE_NUMERIC_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{2}|\d{4})")


def _parse_date(raw: str, fmts: list[str]) -> str | None:
    for f in fmts:
        try:
            dt = datetime.strptime(raw.strip(), f)
        except ValueError:
            continue
        if 2000 <= dt.year <= datetime.now().year + 1:
            return dt.strftime("%Y-%m-%d")
    # Malaysian documents print day first, so DD/MM is always tried first. Only
    # when that is IMPOSSIBLE — "04/26/2017" has no month 26 — is the date read
    # month first (US style). An ambiguous "04/05/2017" stays 4 May.
    m = _RE_NUMERIC_DATE.fullmatch(raw.strip())
    if m and int(m.group(1)) <= 12 < int(m.group(3)) <= 31:
        sep = m.group(2)
        for f in (f"%m{sep}%d{sep}%Y", f"%m{sep}%d{sep}%y"):
            try:
                dt = datetime.strptime(raw.strip(), f)
            except ValueError:
                continue
            if 2000 <= dt.year <= datetime.now().year + 1:
                return dt.strftime("%Y-%m-%d")
    return None


# Dates that are NOT the issue date: a delivery, due, expiry or payment date.
_RE_OTHER_DATE = re.compile(r"\b(delivery|due|expiry|expiration|ship(?:ping)?|payment|valid(?:ity)?|"
                            r"start|end|check[- ]?(?:in|out)|arrival|departure)\s+date\b|\bdate\s+due\b|"
                            r"\b(?:tarikh\s+(?:hantar|akhir|tamat))\b", re.I)


_RE_GLUED_YEAR_TIME = re.compile(r"(\d{4})(\d{1,2}:\d{2})")


def _unglue_datetime(text: str) -> str:
    """OCR sometimes glues date and time: "25/08/20261:57:05PM". Re-insert the
    one missing space so the boundary-anchored date/time patterns still work."""
    return _RE_GLUED_YEAR_TIME.sub(r"\1 \2", text)


def extract_date(result: OcrResult) -> FieldResult:
    candidates: list[tuple[str, float]] = []
    # A "Delivery Date" / "Due Date" row, and the row printed under such a
    # header, carry another date: never the date of issue.
    other = set()
    spans = []                      # (x0, x1, bottom, height) of each "Delivery Date"-style heading
    for i, ln in enumerate(result.lines):
        m = _RE_OTHER_DATE.search(ln.text)
        if not m or re.search(r"(?i)\b(invoice|issue|tarikh invois)\b", ln.text):
            continue
        other.add(i)
        label = set(m.group(0).lower().split())
        ws = [w for w in ln.words if w.text.lower().strip(":") in label]
        if ws:
            spans.append((min(w.x for w in ws), max(w.right for w in ws), ln.bottom, ln.height))
    # …and the value printed UNDER such a heading in a table-like header row
    # ("DELIVERY DATE | REQUESTED BY" over "04/28/2017 | Patrick Smith"). Found
    # by position, because column regrouping can move it away from the heading.
    for i, ln in enumerate(result.lines):
        for x0, x1, bottom, h in spans:
            if bottom - 2 <= ln.top <= bottom + 3 * h:
                ws = [w for w in ln.words if re.search(r"\d", w.text) and w.right > x0 - h and w.x < x1 + h]
                if ws:
                    other.add(i)
    for line, _ in _find_anchor_lines(result, ANCHORS["issue_date"]):
        if result.lines.index(line) in other:
            continue
        text = _unglue_datetime(line.text)
        for pat, fmts in DATE_PATTERNS:
            for raw in pat.findall(text):
                iso = _parse_date(raw, fmts)
                if iso:
                    candidates.append((iso, 93.0))
    if not candidates:
        for i, ln in enumerate(result.lines):
            if i in other:
                continue
            text = _unglue_datetime(ln.text)
            for pat, fmts in DATE_PATTERNS:
                for raw in pat.findall(text):
                    iso = _parse_date(raw, fmts)
                    if iso:
                        candidates.append((iso, 65.0))
    if not candidates:
        return FieldResult("issue_date", None, 0, "pattern", [])
    seen: dict[str, float] = {}
    for iso, c in candidates:
        seen[iso] = max(seen.get(iso, 0), c)
    best = max(seen.items(), key=lambda kv: kv[1])
    conf = best[1] - (10 if len(seen) > 1 else 0)
    return FieldResult("issue_date", best[0], conf, "anchor", list(seen.keys()))


def _norm_time(m: re.Match) -> str:
    # RE_TIME_DOT ("8.17") captures only hour and minute, RE_TIME_COLON also
    # seconds and an AM/PM marker.
    g = list(m.groups()) + [None, None]
    hh, mm, ss, ampm = int(g[0]), g[1], g[2] or "00", (g[3] or "").upper()
    if ampm == "PM" and hh < 12:
        hh += 12
    if ampm == "AM" and hh == 12:
        hh = 0
    return f"{hh:02d}:{mm}:{ss}"


_RE_OPENING_HOURS = re.compile(
    r"\b(hrs|hours|waktu|jam)\b|\b(mon|tue|wed|thu|fri|sat|sun|isnin|selasa|rabu|khamis|jumaat|sabtu|ahad)\b\s*[-–]|"
    r"\b(opening|business|shopping|trading|operating)\s+(hours?|time)", re.I)


def extract_time(result: OcrResult) -> FieldResult:
    search_lines = (_find_anchor_lines(result, ANCHORS["issue_time"]) +
                    _find_anchor_lines(result, ANCHORS["issue_date"]))
    for line, _ in search_lines:
        text = _unglue_datetime(line.text)
        m = RE_TIME_COLON.search(text)
        if m:
            return FieldResult("issue_time", _norm_time(m), 90, "anchor", [])
        m = RE_TIME_DOT.search(text)
        if m:
            return FieldResult("issue_time", _norm_time(m), 82, "anchor", [])
    # Fallback: scan line by line rather than the whole page at once.  A shop's
    # trading hours print a dozen times before the transaction time does
    # ("SUN-THU: 10:00 HRS - 22:00 HRS"), and the first match on the page used
    # to win.  A line that also carries a date is the stronger candidate.
    best: tuple[int, str] | None = None
    for ln in result.lines:
        text = _unglue_datetime(ln.text)
        if _RE_OPENING_HOURS.search(text):
            continue
        # Colon form only here: "0.00" on a totals line is money, not 00:00.
        m = RE_TIME_COLON.search(text)
        if not m:
            continue
        dated = any(p.search(text) for p, _ in DATE_PATTERNS)
        rank = 2 if dated else 1
        if best is None or rank > best[0]:
            best = (rank, _norm_time(m))
    if best:
        return FieldResult("issue_time", best[1], 75 if best[0] == 2 else 55, "pattern", [])
    return FieldResult("issue_time", None, 0, "pattern", [])


RE_INV_LABELLED = re.compile(r"\b(?:tax\s+invoice|invoice|inv|receipt|resit|bill|doc|order|ref)\s*(?:no|number|#)?\.?\s*[:#]\s*"
                             r"([A-Z0-9][A-Z0-9\-/]{2,})", re.I)


def extract_invoice_number(result: OcrResult, item_start: int) -> FieldResult:
    for line in result.lines:
        m = RE_INV_LABELLED.search(line.text)
        if m and any(ch.isdigit() for ch in m.group(1)) and not RE_SST.search(m.group(1)) \
                and not re.fullmatch(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}", m.group(1)):
            return FieldResult("invoice_number", m.group(1), 88, "anchor", [m.group(1)])
    for line, anchor in _find_anchor_lines(result, ANCHORS["invoice_number"]):
        tail = _value_after_anchor(line, anchor)
        if tail:
            token = tail.split()[0].strip(":#").strip()
            if len(token) >= 3 and any(ch.isdigit() for ch in token):
                return FieldResult("invoice_number", token, 90, "anchor", [token])
    head = result.lines[:max(item_start, 1)]
    for line in head:
        m = RE_RECEIPT_NO.search(line.text)
        if m:
            return FieldResult("invoice_number", m.group(0), 60, "position", [m.group(0)])
    for line in head:
        if RE_SST.search(line.text) or RE_TIN.search(line.text):
            continue
        m = RE_INVOICE_NO.search(line.text)
        if m and any(ch.isdigit() for ch in m.group(0)) and not re.fullmatch(r"[A-Z]{1,2}\d{2}", m.group(0)):
            return FieldResult("invoice_number", m.group(0), 55, "position", [m.group(0)])
    return FieldResult("invoice_number", None, 0, "anchor", [])


def clean_name(text: str) -> str:
    """
    Drop "(202501213322(821012025-K))"-style registration suffixes, but only
    those: a registration number always carries digits, while "AEON CO. (M)
    BHD" and "GENTING (MALAYSIA) BERHAD" put part of the registered name in
    brackets and must keep it.  Collapse the gap the removal leaves, or the
    name comes back with a double space in it.
    """
    out = re.sub(r"\((?=[^)]*\d)[^()]*(?:\([^()]*\)[^()]*)*\)|\[[^\]]*\d[^\]]*\]", " ", text)
    out = re.sub(r"\s*(?:™|®|\(TM\)|\(R\)|\bTM)\s*$", "", out)      # "PLANERGY™", "PLANERGY TM"
    return re.sub(r"\s{2,}", " ", out).strip(" ,.-|")


# The legal-entity endings that close a registered name. Whatever follows one on
# the same line — a registration number, a document title ("ORDER RECEIPT") —
# is not part of the name.
_RE_LEGAL_END = re.compile(
    r"\b(?:SDN\.?\s*BHD\.?|BHD\.?|BERHAD|PLT|PBC|LLC|LLP|PTE\.?\s*LTD\.?|LTD\.?|LIMITED|INC\.?|CORP\.?)"
    r"(?=\s|$|[,(])", re.I)
# "Customer Name: Alicia", "Order SN: 2501…" — a labelled value, never a letterhead.
_RE_LABELLED = re.compile(r"^\s*[A-Za-z][A-Za-z .'/]{1,30}\s*:\s*\S")
_RE_SELLER_LABEL = re.compile(r"^\s*(?:sold\s+by|seller|merchant|vendor|supplier|penjual|pembekal|shop\s+name|"
                              r"store\s+name|nama\s+kedai)\s*[:.]\s*(.+)$", re.I)


def name_part(text: str) -> str:
    """
    The registered name inside a letterhead line.

        "THUNDER MATCH TECHNOLOGY SDN BHD 200101005756 ORDER RECEIPT"
            -> "THUNDER MATCH TECHNOLOGY SDN BHD"

    A digital receipt prints the name, its registration number and the
    document title on one baseline. Judged whole, that line failed every
    test a name must pass (it holds a 12-digit number and the word
    "receipt"), so the actual name was never even a candidate.
    """
    body = clean_name(text)
    ends = [m.end() for m in _RE_LEGAL_END.finditer(body)]
    if ends:
        return body[:ends[-1]].strip(" ,.-|:")
    # No legal suffix: peel a trailing registration number and document title.
    changed = True
    while changed:
        changed = False
        m = re.search(r"\s+\d[\d-]{5,}[A-Z]?$", body)
        if m:
            body, changed = body[:m.start()], True
        low = body.lower()
        for title in sorted(GENERIC_TITLES, key=len, reverse=True):
            if low.endswith(" " + title):
                body, changed = body[:-len(title)].rstrip(), True
                break
    return body.strip(" ,.-|:")


SUPPLIER_BOLD_BONUS = 1.25
_RE_BILL_TO = re.compile(r"\bbill\s*to\b|\bkepada\b", re.I)


def _emphasis_report(result: OcrResult, field_map: dict, summary, item_start: int) -> dict:
    """What the page emphasised, for the review screen and the report:
    how it was measured, whether the supplier name was bold, and how loudly
    the amount payable was printed (1.0 = like any other amount)."""
    source = getattr(result, "weight_source", "none")
    sup = field_map.get("supplier_name")
    sup_line = None
    if sup is not None and sup.value:
        sup_line = next((l for l in result.lines[:max(item_start, 1)] if sup.value in l.text), None)
    return {
        "measured_by": source,      # "pdf_font" | "image_stroke" | "none" (photo: size only)
        "supplier_name_bold": (_emph.is_emphasised(sup_line) if sup_line is not None and source != "none"
                               else None),
        "total_payable_emphasis": summary.payable_emphasis,
    }


_SUPPLIER_HEADINGS = {"supplier", "vendor", "seller", "pembekal", "penjual"}


def _supplier_from_block(head: list[Line]) -> FieldResult | None:
    """
    A purchase order or self-billed invoice names the seller in a block of its
    own, under a SUPPLIER / VENDOR heading, often beside a DELIVERY ADDRESS
    block. The letterhead at the top is then the BUYER's, so the heading is
    better evidence than size or position.
    """
    for li, line in enumerate(head):
        words = sorted(line.words, key=lambda w: w.x)
        for k, w in enumerate(words):
            if w.text.strip(" :").lower() not in _SUPPLIER_HEADINGS or w.text.rstrip().endswith(":"):
                continue
            if re.search(r"\d", line.text):
                continue                                     # "Supplier TIN 123…" is a label, not a heading
            gap = 3 * max(w.h, 1)
            right = next((v.x for v in words[k + 1:] if v.x - w.right > gap), None)
            hi = right if right is not None else float("inf")
            for below in head[li + 1:li + 4]:
                if below.top < w.bottom - 2:
                    continue
                part = [v for v in sorted(below.words, key=lambda v: v.x) if w.x - gap <= v.x < hi]
                text = " ".join(v.text for v in part).strip()
                if not re.search(r"[A-Za-z]{3}", text) or _RE_LABELLED.match(text):
                    continue
                value = name_part(text)
                if value:
                    return FieldResult("supplier_name", value, 88, "anchor", [value])
                break
    return None


def extract_supplier_name(result: OcrResult, item_start: int, use_block: bool = True) -> FieldResult:
    if not result.lines:
        return FieldResult("supplier_name", None, 0, "position", [])
    head = result.lines[:max(item_start, 1)]
    # "Sold by: XYZ SDN BHD" names the seller outright.
    for line in head:
        m = _RE_SELLER_LABEL.match(line.text)
        if m and re.search(r"[A-Za-z]{3}", m.group(1)):
            value = name_part(m.group(1))
            if value:
                return FieldResult("supplier_name", value, 90, "anchor", [value])
    if use_block:
        block = _supplier_from_block(head)
        if block is not None:
            return block
    bill_to_idx = next((i for i, l in enumerate(head)
                        if "bill to" in _norm(l.text) or "kepada" in _norm(l.text)), None)
    cand_lines = head[:bill_to_idx] if bill_to_idx else head[:max(1, min(len(head), 8))]
    # A two-column header can put the supplier and "Bill to" on ONE row:
    # "Anthropic, PBC @anthropic Bill to". The part before the label is the
    # supplier's column, so that row stays a candidate, cut at the label.
    if bill_to_idx is not None and _RE_BILL_TO.search(head[bill_to_idx].text) \
            and _RE_BILL_TO.search(head[bill_to_idx].text).start() > 0:
        cand_lines = head[:bill_to_idx + 1]
    elif bill_to_idx is not None:
        # Once the columns are regrouped, a right-hand "Bill to" block can come
        # BEFORE the supplier's own left-hand block in reading order. Only the
        # lines under the label — the same column — are the buyer's; a line
        # starting well away from it is the other column.
        bt = head[bill_to_idx]
        tol = max(3 * bt.height, 30)
        cand_lines = head[:bill_to_idx] + [l for l in head[bill_to_idx + 1:bill_to_idx + 9]
                                           if abs(l.left - bt.left) > tol and l.right < bt.left]

    def clean(text: str) -> str:
        m = _RE_BILL_TO.search(text)
        return name_part(text[:m.start()] if m and m.start() > 0 else text)

    def usable(l: Line) -> bool:
        if _RE_LABELLED.match(l.text):
            return False
        i = head.index(l)
        # A town on its own line ("CHERAS") ends the address above it.
        if i > 0 and _items.ADDRESS_LIKE.search(head[i - 1].text) and len(l.text.split()) <= 3 \
                and not _RE_LEGAL_END.search(l.text):
            return False
        body = clean(l.text)
        t = _norm(body)
        if not t or t in GENERIC_TITLES:
            return False
        if not re.search(r"[A-Za-z]{3}", body):
            return False
        if re.search(r"\d{5,}", body) or _items.ADDRESS_LIKE.search(body):
            return False
        if any(p.search(body) for p in _items.NON_ITEM):
            return False
        if re.search(r"\b(tin|sst|gst|tel|fax|email|reg|roc|co\.? no|terms|your ref|our ref|d/o|attn|page|"
                     r"date|tarikh|time|cashier|invoice|invois|resit|receipt|bill to|sold to|ship to)\b", t):
            return False
        return True

    top_lines = [l for l in cand_lines if usable(l)]
    if not top_lines:
        return FieldResult("supplier_name", None, 0, "position", [])

    median_h = sorted(l.height for l in head)[len(head) // 2] if head else 1.0
    any_suffix = any(any(x in clean(l.text).upper() for x in COMPANY_SUFFIXES) for l in top_lines)

    def letterhead(line: Line) -> float:
        """
        How strongly the next few lines read as this line's own contact block.

        This is how a person finds the supplier on a letterhead: the trading
        name is the line that an address, a phone number, a fax, an email and
        a tax number hang off.  It is the signal that separates a hotel's
        "HYATT REGENCY KUANTAN RESORT" — followed by its street, phone, fax,
        email and SST number — from the stylised logo above it and from the
        guest's name and address printed alongside in the opposite column.
        """
        i = head.index(line)
        score = 0.0
        for nxt in head[i + 1:i + 6]:
            t = _norm(nxt.text)
            if re.search(r"\b(tel|phone|telefon|fax|faks|email|e-mail|sst|gst|tin|no\.? ?sst)\b", t):
                score += 1.0
            elif _items.ADDRESS_LIKE.search(nxt.text) or re.search(r"\b\d{5}\b", t):
                score += 0.5
        return min(score, 3.0)

    def score(line: Line) -> float:
        # Height is capped at 2x the page's typical line: a logo rendered as
        # text ("watsons") is huge but rarely the legal name.
        h = min(line.height, 2.0 * median_h)
        avg_conf = line.conf
        has_suffix = any(s in clean(line.text).upper() for s in COMPANY_SUFFIXES)
        n_alpha = len(re.findall(r"[A-Za-z]", clean(line.text)))
        n_words = len(clean(line.text).split())
        pos = 1.0 - 0.06 * min(cand_lines.index(line), 8)       # earlier lines win ties
        # Bold is a small bonus, never the decider: titles, labels, logos and
        # the buyer's name are bold too. It backs a line that has a legal
        # suffix, or any line when no candidate has one — a bold "watsons"
        # logo must not beat "Watson's Personal Care Stores Sdn Bhd". Only
        # known where it was measured (a PDF font, a screenshot); on a photo
        # every line gets 1.0.
        bold = SUPPLIER_BOLD_BONUS if _emph.is_emphasised(line) and (has_suffix or not any_suffix) else 1.0
        return h * (2.2 if has_suffix else 1.0) * (avg_conf / 100) * (1.0 if n_alpha >= 6 else 0.6) \
            * (1.0 if 2 <= n_words <= 8 else 0.8) * pos * (1.0 + 0.45 * letterhead(line)) * bold

    ranked = sorted(top_lines, key=score, reverse=True)
    best = ranked[0]
    value = clean(best.text)
    m = re.search(r"\bbill\s*to\b|\bkepada\b", value, re.I)
    if m:
        value = value[:m.start()].strip(" ,.-|")
    has_suffix = any(s in value.upper() for s in COMPANY_SUFFIXES)
    conf = min(92.0, best.conf) if has_suffix else min(70.0, best.conf)
    return FieldResult("supplier_name", value, conf, "position", [clean(l.text) for l in ranked[:3]])


_RE_NEXT_LABEL = re.compile(
    r"\s+(?:receipt|invoice|invois|order|date|tarikh|tel|phone|e-?mail|address|alamat|no\.?|number|id|ic|"
    r"account|payment|member|ref|resit)\b[\w .#/]{0,15}:", re.I)


def _person_value(tail: str) -> str:
    """
    "Name: Alicia Tan Receipt Number: 250101AB0C123D" -> "Alicia Tan".
    Drops a leading "Name:" left by a shorter anchor, and cuts at the next
    label when a two-column layout glued the opposite column on.
    """
    v = re.sub(r"^(?:name|nama)\s*[:.]?\s*", "", tail.strip(" :"), flags=re.I)
    m = _RE_NEXT_LABEL.search(v)
    if m:
        v = v[:m.start()]
    return v.strip(" :,.-")


def _buyer_or_letterhead(result: OcrResult, item_start: int, supplier: FieldResult) -> FieldResult:
    """When the seller was named in a SUPPLIER block (a purchase order), the
    letterhead at the top belongs to the company that issued the document:
    the buyer."""
    buyer = extract_buyer_name(result, item_start, supplier)
    head = result.lines[:max(item_start, 1)]
    if buyer.value or supplier.source != "anchor" or _supplier_from_block(head) is None:
        return buyer
    top = extract_supplier_name(result, item_start, use_block=False)
    if top.value and _norm(top.value) != _norm(supplier.value or ""):
        return FieldResult("buyer_name", top.value, 75, "position", [top.value])
    return buyer


def extract_buyer_name(result: OcrResult, item_start: int,
                       supplier: FieldResult | None = None) -> FieldResult:
    for line, anchor in _find_anchor_lines(result, ANCHORS["buyer_name"]):
        tail = _value_after_anchor(line, anchor)
        if not tail or re.match(r"(?i)(id|no|code|copy|address|addr|alamat|type|tel|phone|e-?mail|service|care|"
                                r"support|signature|sign)\b", tail):
            continue
        value = _person_value(tail)
        if re.search(r"[A-Za-z]{2}", value):
            return FieldResult("buyer_name", value, 80, "anchor", [value])
    member = _buyer_from_member_block(result)
    if member.value:
        return member
    return _buyer_by_position(result, item_start, supplier)


_RE_NAME_LINE = re.compile(r"^\s*(?:name|nama)\s*[:.]\s*(.+)$", re.I)
_RE_MEMBER_CTX = re.compile(r"customer|member|pelanggan|ahli|loyalty|card\s*no", re.I)


def _buyer_from_member_block(result: OcrResult) -> FieldResult:
    """
    Pharmacy and retail receipts identify a registered customer in a member
    block, not under "Bill To":

        Customer ID : (XXX) XXX - 1234
        Name        : TAN AH KOW

    "Name :" alone is too common to trust (it can label a cashier), so it is
    taken only when a customer / member line sits just above it.
    """
    lines = result.lines
    for i, line in enumerate(lines):
        m = _RE_NAME_LINE.match(line.text)
        if not m:
            continue
        name = m.group(1).strip(" :")
        if len(re.findall(r"[A-Za-z]{2,}", name)) < 2 or re.search(r"\d", name):
            continue
        if any(_RE_MEMBER_CTX.search(lines[j].text) for j in range(max(0, i - 3), i)):
            return FieldResult("buyer_name", name, 75, "anchor", [name])
    return FieldResult("buyer_name", None, 0, "anchor", [])


def _buyer_by_position(result: OcrResult, item_start: int,
                       supplier: FieldResult | None) -> FieldResult:
    """
    No "Bill To" anywhere — so read the page the way a person does.

    A formal invoice addresses the customer in a block of its own: a name, then
    their address, set in the column OPPOSITE the supplier's letterhead.  A
    hotel folio is the clearest case — it prints the guest top left and the
    hotel top right, and the words "bill to" appear nowhere on it, which is why
    an anchor-only rule returns null on a document where the buyer's name is
    one of the largest things on the page.

    Two conditions, both required, so this stays silent on a thermal receipt
    (which has no buyer block at all): the candidate must sit on the other side
    of the page from the supplier, and it must be followed by its own address.
    """
    head = result.lines[:max(item_start, 1)]
    if len(head) < 4 or not supplier or not supplier.value:
        return FieldResult("buyer_name", None, 0, "anchor", [])

    sup_line = next((l for l in head if _norm(supplier.value)[:18] in _norm(l.text)), None)
    if sup_line is None:
        return FieldResult("buyer_name", None, 0, "anchor", [])
    page_w = result.page_width or max((l.right for l in head), default=1)
    sup_mid = (sup_line.left + sup_line.right) / 2.0

    candidates: list[tuple[float, Line]] = []
    for i, line in enumerate(head):
        if line is sup_line:
            continue
        text = clean_name(line.text)
        t = _norm(text)
        if not t or t in GENERIC_TITLES or len(text) > 60:
            continue
        words = [w for w in text.split() if re.search(r"[A-Za-z]", w)]
        if not (2 <= len(words) <= 6):
            continue
        if re.search(r"\d", text) or _items.ADDRESS_LIKE.search(text):
            continue
        if re.search(r"\b(tel|phone|fax|email|sst|gst|tin|reg|no|page|date|tarikh|invoice|"
                     r"invois|cashier|room|bilik|total|company)\b", t):
            continue
        # Its own address underneath: that is what makes it a BLOCK and not a
        # stray line of prose.
        following = head[i + 1:i + 4]
        if not any(_items.ADDRESS_LIKE.search(n.text) for n in following):
            continue
        # Opposite side of the page from the letterhead.
        mid = (line.left + line.right) / 2.0
        if abs(mid - sup_mid) < 0.22 * page_w:
            continue
        candidates.append((abs(mid - sup_mid), line))

    if not candidates:
        return FieldResult("buyer_name", None, 0, "anchor", [])
    candidates.sort(key=lambda c: -c[0])
    best = candidates[0][1]
    return FieldResult("buyer_name", clean_name(best.text), 65, "position",
                       [clean_name(l.text) for _, l in candidates[:3]])


def extract_tax_type(result: OcrResult, summary: _items.Summary) -> FieldResult:
    text = _norm(result.raw_text)
    if summary.tax_lines:
        codes = [tl.type_code for tl in summary.tax_lines]
        if all(c == "SST" for c in codes):
            return FieldResult("tax_type_code", "02", 55, "anchor", ["02", "01"])
        code = next((c for c in codes if c != "SST"), codes[0])
        return FieldResult("tax_type_code", code, 85, "anchor", list(dict.fromkeys(codes)))
    for code, hints in TAX_TYPE_HINTS.items():
        if any(h in text for h in hints):
            return FieldResult("tax_type_code", code, 75, "anchor", [code])
    if "sst" in text or "gst" in text:
        return FieldResult("tax_type_code", "02", 50, "anchor", ["02", "01"])
    if summary.total_tax_amount and summary.total_tax_amount > 0:
        return FieldResult("tax_type_code", "02", 35, "default", ["02", "01", "06"])
    return FieldResult("tax_type_code", "06", 60, "default", ["06"])


_RE_PAYMENT_LABEL = re.compile(r"\b(?:payment\s*(?:method|mode|type)|paid\s*(?:by|via|with)|pay\s*by|"
                               r"cara\s*bayaran|kaedah\s*bayaran|tender\s*type)\s*[:.]?\s*(.+)$", re.I)


def _payment_code(text: str) -> str | None:
    t = _norm(text)
    for code, hints in PAYMENT_MODE_HINTS.items():
        if any(re.search(r"(?<![a-z])" + re.escape(h) + r"(?![a-z])", t) for h in hints):
            return code
    return None


def extract_payment_mode(result: OcrResult) -> FieldResult:
    # "Payment Method: Online Banking" says it outright.
    for line in result.lines:
        m = _RE_PAYMENT_LABEL.search(line.text)
        if m:
            code = _payment_code(m.group(1))
            if code:
                return FieldResult("payment_mode", code, 88, "anchor", [code])
            return FieldResult("payment_mode", "08", 55, "anchor", ["08"])       # named, but not a listed mode
    for line in reversed(result.lines):
        t = _norm(line.text)
        if "cash sales" in t or "cash bill" in t or "cash sale" in t:
            continue        # document-type header, not a tender line
        if re.search(r"\b(change|baki|balance)\b", t):
            continue        # "CHANGE CASH 0.00" says nothing about how it was paid
        for code, hints in PAYMENT_MODE_HINTS.items():
            if any(re.search(r"(?<![a-z])" + re.escape(h) + r"(?![a-z])", t) for h in hints):
                return FieldResult("payment_mode", code, 80, "anchor", [code])
    return FieldResult("payment_mode", None, 0, "pattern", [])


def extract_supplier_phone(result: OcrResult) -> FieldResult:
    for line in result.lines:
        if not any(k in _norm(line.text) for k in ("tel", "phone", "fax", "whatsapp", "hp", "h p")):
            continue
        m = RE_MY_PHONE.search(line.text)
        if m:
            digits = re.sub(r"[-\s]", "", m.group(1))
            return FieldResult("supplier_phone", digits, 85, "anchor", [digits])
    if re.search(r"\b(USA|U\.S\.A\.?|United States)\b", result.raw_text):
        for line in result.lines:
            if not any(k in _norm(line.text) for k in ("tel", "phone", "fax")):
                continue
            m = RE_US_PHONE.search(line.text)
            if m:
                value = "+1" + "".join(m.groups())
                return FieldResult("supplier_phone", value, 80, "anchor", [value])
    return FieldResult("supplier_phone", None, 0, "anchor", [])


_CURRENCY_SYMBOLS = (                      # most specific first: "S$" before "$"
    (re.compile(r"US\$"), "USD", 85), (re.compile(r"(?<![A-Z])S\$"), "SGD", 85),
    (re.compile(r"(?<![A-Z])A\$"), "AUD", 85), (re.compile(r"HK\$"), "HKD", 85),
    (re.compile(r"€"), "EUR", 85), (re.compile(r"£"), "GBP", 85), (re.compile(r"[¥￥]"), "JPY", 70),
    (re.compile(r"\$\s*\d"), "USD", 65),     # a bare $ is usually US dollars, but could be S$/A$: review
)


def extract_currency(result: OcrResult) -> FieldResult:
    """
    The currency the amounts are in. RM / MYR wins whenever it is printed;
    otherwise an ISO code (USD, SGD …), then a symbol ($, S$, €, £).  A bare
    "$" is read as USD below the review line, since S$ and A$ also exist.
    """
    t = result.raw_text.upper()
    if "MYR" in t or re.search(r"(?<![A-Z])RM\s*\d|\bRM\b", t):
        return FieldResult("currency", "MYR", 90, "pattern", ["MYR"])
    for cur in ("USD", "SGD", "EUR", "GBP", "AUD", "JPY", "CNY", "THB", "IDR", "HKD"):
        if re.search(r"\b" + cur + r"\b", t):
            return FieldResult("currency", cur, 85, "pattern", [cur])
    for pat, cur, conf in _CURRENCY_SYMBOLS:
        if pat.search(result.raw_text):
            return FieldResult("currency", cur, conf, "pattern", [cur])
    return FieldResult("currency", "MYR", 60, "default", ["MYR"])


def document_context(result: OcrResult) -> dict:
    """Signals for the classifier and the UBL builder (document scenario)."""
    t = _norm(result.raw_text)
    return {
        "is_self_billed": "self-billed" in result.raw_text.lower() or "self billed" in t,
        "is_credit_note": "credit note" in t or "nota kredit" in t,
        "is_debit_note": "debit note" in t or "nota debit" in t,
        "is_refund_note": "refund note" in t,
        "is_tax_invoice": "tax invoice" in t or "invois cukai" in t,
        "mentions_ecommerce": any(k in t for k in ("shopee", "lazada", "tiktok shop", "marketplace", "order id")),
    }


def _apply_supplier_memory(field_map: dict[str, FieldResult]) -> None:
    """
    Most receipts print no TIN and no SST number.  If this supplier has been
    confirmed before, fill the gaps from the remembered profile (source
    "memory") and correct a slightly mis-OCR'd supplier name to the confirmed
    spelling.  Printed values are never overwritten by memory.
    """
    try:
        store = get_store()
    except Exception:                                    # pragma: no cover
        return
    name = field_map["supplier_name"].value if field_map.get("supplier_name") else None
    tin = field_map["tin"].value if field_map.get("tin") else None
    prof = store.supplier_profile(name, tin)
    if not prof:
        return
    for key in ("tin", "registration_no", "sst", "supplier_phone"):
        val = prof.get(key)
        f = field_map.get(key)
        if val and f is not None and not f.value:
            field_map[key] = FieldResult(key, val, 85.0, "memory", [val])
    if prof.get("supplier_name") and field_map.get("supplier_name"):
        f = field_map["supplier_name"]
        if f.value != prof["supplier_name"]:
            f.candidates = [prof["supplier_name"]] + [c for c in f.candidates if c != prof["supplier_name"]]
            f.value = prof["supplier_name"]
            f.confidence = max(f.confidence, 90.0)
            f.source = "memory"


# ── Layout model (hybrid) ────────────────────────────────────────────────────
#
# The layout model reads the page as a whole and labels each word; the rules
# read it field by field. Where they agree the value is surer. Where they do
# not, which one wins depends on what kind of value it is:
#
#   text fields  (supplier, buyer, invoice no., date, IDs, payment mode)
#       rules found nothing        -> the model's value, if it is >= 80 % sure
#       rules unsure (< 75 %)      -> the model's value, if it is >= 90 % sure
#       otherwise                  -> keep the rules' value, show the model's as
#                                     a candidate, and cap confidence at 70 so
#                                     the field goes to review
#   money (payable, subtotal, tax)
#       the arithmetic checks stay in charge: a model never replaces a total.
#       A disagreeing payable becomes a failed check the reviewer sees.
#
# With no trained model installed this does nothing at all.

MODEL_TEXT_FIELDS = {
    "SUPPLIER_NAME": "supplier_name", "BUYER_NAME": "buyer_name", "INVOICE_NO": "invoice_number",
    "ISSUE_DATE": "issue_date", "ISSUE_TIME": "issue_time", "SUPPLIER_REG": "registration_no",
    "SUPPLIER_SST": "sst", "SUPPLIER_TIN": "tin", "SUPPLIER_PHONE": "supplier_phone",
    "PAYMENT_MODE": "payment_mode",
}
MODEL_MONEY_FIELDS = {"TOTAL_PAYABLE": "total_payable", "SUBTOTAL": "subtotal", "TAX": "total_tax_amount"}
FILL_AT, OVERRIDE_AT, UNSURE_BELOW = 0.80, 0.90, 75.0


def _model_value(field: str, text: str) -> str | None:
    """The model hands back words; turn them into the field's normal form."""
    t = text.strip()
    if field == "supplier_name":
        return name_part(t) or None
    if field == "buyer_name":
        return _person_value(t) or None
    if field == "invoice_number":
        return t.strip(" :#") or None
    if field == "issue_date":
        for pat, fmts in DATE_PATTERNS:
            for raw in pat.findall(_unglue_datetime(t)):
                iso = _parse_date(raw, fmts)
                if iso:
                    return iso
        return None
    if field == "issue_time":
        m = RE_TIME_COLON.search(t)
        return _norm_time(m) if m else None
    if field == "sst":
        m = RE_SST.search(t)
        return m.group(0).upper() if m else None
    if field == "tin":
        m = RE_TIN.search(t)
        return m.group(0).replace(" ", "").upper() if m else None
    if field == "registration_no":
        m = RE_BRN_SUFFIXED.search(t) or RE_BRN.search(t)
        return m.group(1) if m and m.groups() else (m.group(0) if m else None)
    if field == "supplier_phone":
        d = re.sub(r"\D", "", t)
        return d if len(d) >= 9 else None
    if field == "payment_mode":
        return _payment_code(t)
    return t or None


def _same(field: str, a: str, b: str) -> bool:
    if field in ("supplier_name", "buyer_name"):
        return _norm(a) == _norm(b)
    return re.sub(r"[^a-z0-9]", "", str(a).lower()) == re.sub(r"[^a-z0-9]", "", str(b).lower())


def _money_of(text: str) -> float | None:
    for tok in reversed(text.split()):
        mv = _items.money_value(tok)
        if mv:
            return -mv[0] if mv[1] else mv[0]
    return None


def _apply_kie(result: OcrResult, field_map: dict[str, FieldResult], checks: list) -> dict:
    model = get_kie()
    if model is None:
        return {"used": False}
    try:
        predicted = model.predict_result(result)
    except Exception as e:                               # never let the model break extraction
        return {"used": False, "error": str(e)[:200]}

    best: dict[str, tuple[str, float]] = {}
    for entity, text, prob, _words in predicted:
        if entity not in best or prob > best[entity][1]:
            best[entity] = (text, prob)

    report = {"used": True, "version": getattr(model, "version", "?"), "agree": [], "filled": [],
              "replaced": [], "disagree": []}
    for entity, field in MODEL_TEXT_FIELDS.items():
        if entity not in best or field not in field_map:
            continue
        text, prob = best[entity]
        mv = _model_value(field, text)
        if not mv:
            continue
        f = field_map[field]
        if f.value and _same(field, f.value, mv):
            f.confidence = min(99.0, f.confidence + 5)
            report["agree"].append(field)
        elif not f.value and prob >= FILL_AT:
            field_map[field] = FieldResult(field, mv, round(prob * 90, 1), "model", [mv])
            report["filled"].append(field)
        elif f.value and prob >= OVERRIDE_AT and f.confidence < UNSURE_BELOW:
            field_map[field] = FieldResult(field, mv, round(prob * 85, 1), "model",
                                           [mv] + [c for c in [f.value] + f.candidates if c and c != mv][:2])
            report["replaced"].append({"field": field, "rules": f.value, "model": mv, "p": round(prob, 3)})
        elif f.value:
            if mv not in f.candidates:
                f.candidates = f.candidates + [mv]
            f.confidence = min(f.confidence, 70.0)
            report["disagree"].append({"field": field, "rules": f.value, "model": mv, "p": round(prob, 3)})

    for entity, field in MODEL_MONEY_FIELDS.items():
        if entity not in best or field not in field_map or field_map[field].value is None:
            continue
        mv = _money_of(best[entity][0])
        if mv is None:
            continue
        f = field_map[field]
        if abs(float(f.value) - abs(mv)) < 0.011:
            f.confidence = min(99.0, f.confidence + 3)
            report["agree"].append(field)
        else:
            report["disagree"].append({"field": field, "rules": f.value, "model": f"{abs(mv):.2f}",
                                       "p": round(best[entity][1], 3)})
            if field == "total_payable":
                checks.append(_items.Check("model_agrees_total_payable", False,
                                           f"rules read {f.value}, the layout model reads {abs(mv):.2f}"))
            else:
                f.confidence = min(f.confidence, 70.0)
    return report


# ── Orchestrator ─────────────────────────────────────────────────────────────
def prepare_result(result: OcrResult) -> OcrResult:
    """
    Pass 1 locates the line-item table; pass 2 un-shuffles the two-column
    blocks above and below it (an A4 letterhead prints the buyer on the left
    and the supplier on the right, and plain y-overlap grouping interleaves
    them into one unreadable row).  The table itself is never re-grouped.

    Separate from extract_all so a caller that needs the line indices in
    `regions` to line up with a set of lines — the overlay renderer — can hold
    the same OcrResult the extraction ran on.
    """
    probe_start, probe_end = _items.find_regions(result)
    return regroup_columns(result, protect=(probe_start, probe_end))


def extract_all(result: OcrResult, already_prepared: bool = False, keep_snapshot: bool = False) -> dict:
    """
    keep_snapshot: save the lines read (learning.save_snapshot) and return an
    `extraction_id`, so the user's corrections can later teach the layout.
    """
    if not already_prepared:
        result = prepare_result(result)

    items, unparsed, item_start, summary_start, unparsed_lines = _items.extract_items(result)

    # Who the supplier is comes first: what was learned from this supplier's
    # earlier receipts (learning.py) shapes how the bill is read.
    supplier = extract_supplier_name(result, item_start)
    tin_f = extract_tin(result, supplier.value)
    reg_f = extract_registration_no(result, item_start)
    sst_f = extract_sst(result, supplier.value)
    keys = _learning.identity_keys(supplier.value, reg_f.value, sst_f.value, tin_f.value)
    try:
        learned = _learning.learned_labels(keys)
    except Exception:                                   # learning must never break extraction
        learned = {}
    summary = _items.extract_summary(result, summary_start, learned)

    text = _norm(result.raw_text)
    # "Tax Invoice" in the title is NOT evidence that tax was charged.
    tax_evidence = bool(summary.tax_lines) or bool(
        re.search(r"(?<![a-z])(sst|gst|cukai|service tax|sales tax)(?![a-z])", text))
    checks = _items.reconcile(items, summary, tax_evidence=tax_evidence)

    fields = [
        supplier,
        tin_f,
        reg_f,
        sst_f,
        extract_invoice_number(result, item_start),
        extract_date(result),
        extract_time(result),
        _buyer_or_letterhead(result, item_start, supplier),
        extract_currency(result),
        extract_payment_mode(result),
        extract_supplier_phone(result),
        extract_tax_type(result, summary),
    ]
    field_map = {f.key: f for f in fields}

    def money_field(key: str, value: float | None, conf_key: str | None = None) -> FieldResult:
        src = summary.sources.get(conf_key or key, "derived" if value is not None else "none")
        # Fields the reconciler never scores (a printed charge or discount) used
        # to fall through to 0 % — read off the page, they deserve the same
        # footing as the other printed amounts.
        default = 85.0 if src in ("printed", "summed") else 70.0
        conf = summary.confidence.get(conf_key or key, default) if value is not None else 0.0
        return FieldResult(key, f"{value:.2f}" if value is not None else None, conf, src, [])

    field_map["subtotal"] = money_field("subtotal", summary.subtotal)
    field_map["discount_amount"] = money_field("discount_amount", summary.discount_amount if summary.discount_amount else None)
    field_map["charge_amount"] = money_field("charge_amount", summary.charge_amount if summary.charge_amount else None)
    field_map["total_excluding_tax"] = money_field("total_excluding_tax", summary.total_excluding_tax)
    field_map["total_tax_amount"] = money_field("total_tax_amount", summary.total_tax_amount)
    field_map["total_including_tax"] = money_field("total_including_tax", summary.total_including_tax, "total_payable")
    # Excl + tax is a computation. It inherits "printed" from the amount payable
    # only when the two are the same number; otherwise (a rounding line sits
    # between them, 4344.94 vs 4345.00) it was never on the page.
    incl, pay = summary.total_including_tax, summary.total_payable
    if incl is not None and (pay is None or abs(incl - pay) > 0.005):
        field_map["total_including_tax"].source = "derived"
    field_map["rounding_amount"] = money_field("rounding_amount", summary.rounding_amount)
    field_map["total_payable"] = money_field("total_payable", summary.total_payable)
    # Prefer the rate that was actually charged: a hotel folio prints a 6 %
    # line at 0.00 above the 8 % line that carries the money.
    rate = next((tl.rate for tl in summary.tax_lines if tl.rate is not None and tl.amount),
                next((tl.rate for tl in summary.tax_lines if tl.rate is not None), None))
    field_map["tax_rate"] = FieldResult("tax_rate", f"{rate:g}" if rate is not None else None,
                                        85 if rate is not None else 0, "anchor", [])

    _apply_supplier_memory(field_map)
    try:
        templated = _learning.apply_template(result, keys, field_map)
    except Exception:
        templated = []
    kie_report = _apply_kie(result, field_map, checks)
    # Last resort: a local LLM (Ollama), off unless LLM_ENABLED=1. It only fills
    # gaps with values printed on the page; see llm.py.
    llm_report = _llm.apply(result, field_map, checks, FieldResult, _items.Check, _model_value)

    for f in field_map.values():
        f.confidence = max(0.0, min(99.0, round(f.confidence, 1)))

    payload = {
        "fields": {k: v.dict() for k, v in field_map.items()},
        "items": [i.dict() for i in items],
        "summary": summary.dict(),
        "checks": [c.dict() for c in checks],
        "unparsed_items": unparsed,
        "context": document_context(result),
        "kie": kie_report,
        "llm": llm_report,
        "emphasis": _emphasis_report(result, field_map, summary, item_start),
        "regions": {"item_start_line": item_start, "summary_start_line": summary_start,
                    # internal geometry for the overlay; main.py does not return it
                    "item_lines": [it.source_lines for it in items],
                    "unparsed_lines": unparsed_lines},
        "learning": {"supplier_keys": keys, "labels_applied": sorted({lbl for lbl in learned
                                                                       if any(_items.line_label(l.text) == lbl
                                                                              for l in result.lines)}),
                     "template_fields": templated},
    }
    if keep_snapshot:
        try:
            payload["extraction_id"] = _learning.save_snapshot(result, payload)
        except Exception:
            payload["extraction_id"] = None
    return payload
