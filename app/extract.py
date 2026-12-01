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

import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime

from .ocr import Line, OcrResult, Word, regroup_columns
from . import items as _items
from . import emphasis as _emph
from . import address as _address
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
    "buyer_name":     ["customer name", "buyer name", "nama pelanggan", "bill to", "billed to", "sold to", "customer",
                       "pelanggan", "buyer", "kepada", "invoice to", "invoiced to", "issued to", "ship to"],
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
# A label glued to the date that follows it: "Bil19/04/2025", "Date:05.04.25".
_RE_GLUED_LABEL_DATE = re.compile(r"([A-Za-z:])(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})\b")


def _unglue_datetime(text: str) -> str:
    """OCR sometimes glues a date to what is printed beside it, dropping the
    space: to the time ("25/08/20261:57:05PM") or to its label
    ("Tarikh Bil19/04/2025"). Re-insert the missing space so the
    boundary-anchored date/time patterns still work."""
    return _RE_GLUED_LABEL_DATE.sub(r"\1 \2", _RE_GLUED_YEAR_TIME.sub(r"\1 \2", text))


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
# The heading of the BUYER's block: "Bill To", "Billed to:", "Invoice To", "Kepada".
_RE_BILL_TO = re.compile(r"\bbill(?:ed)?\s*to\b|\binvoiced?\s*to\b|\bissued\s*to\b|\bkepada\b", re.I)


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
    bill_to_idx = next((i for i, l in enumerate(head) if _RE_BILL_TO.search(l.text)), None)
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
        if _RE_LABELLED.match(l.text) or l.text.rstrip().endswith(":"):
            return False                                     # a label or a heading ("Billed to:"), never a name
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
    m = _RE_BILL_TO.search(value)
    if m:
        value = value[:m.start()].strip(" ,.-|")
    has_suffix = any(s in value.upper() for s in COMPANY_SUFFIXES)
    conf = min(92.0, best.conf) if has_suffix else min(70.0, best.conf)
    return FieldResult("supplier_name", value, conf, "position", [clean(l.text) for l in ranked[:3]])


_RE_ACCOUNT_NAME = re.compile(r"\b(?:account\s*name|acc(?:ount)?\s*holder|beneficiary(?:\s*name)?|"
                              r"nama\s*akaun|payable\s*to)\s*[:.]\s*(.+)$", re.I)


def _supplier_from_account(result: OcrResult) -> FieldResult | None:
    """
    No name at the top (only a logo): the seller is the one the invoice asks to
    be paid, the holder of the printed bank account ("Account Name: Samira
    Hadid"). Shown for review.
    """
    for line in result.lines:
        m = _RE_ACCOUNT_NAME.search(line.text)
        if not m:
            continue
        value = name_part(_person_value(m.group(1)))
        if re.search(r"[A-Za-z]{3}", value) and not re.search(r"\d{3,}", value):
            return FieldResult("supplier_name", value, 72, "anchor", [value])
    return None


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
        if not tail and anchor in _BLOCK_HEADINGS:
            under = _name_under_heading(result, line)        # "Billed to:" on its own, the name below it
            if under:
                return FieldResult("buyer_name", under, 80, "anchor", [under])
            continue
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


_BLOCK_HEADINGS = {"bill to", "billed to", "sold to", "customer", "buyer", "kepada", "invoice to", "invoiced to",
                   "issued to", "ship to", "pelanggan"}


def _name_under_heading(result: OcrResult, heading: Line) -> str | None:
    """
    A buyer block printed as a heading with the name UNDER it:

        Billed to:                         Invoice No. 12345
        Estelle Darcy                      30 July 2025
        +123-456-7890

    The name is the first line below the heading in the heading's own column
    (the other column holds the invoice number and date).
    """
    lines = result.lines
    i = next((k for k, l in enumerate(lines) if l is heading), None)
    if i is None:
        return None
    tol = max(3 * heading.height, 30)
    for below in lines[i + 1:i + 6]:
        if below.top < heading.bottom - 2 or abs(below.left - heading.left) > tol:
            continue                                         # the other column
        text = clean_name(below.text)
        if "@" in below.text or re.search(r"(?i)\bwww\.|https?://", below.text):
            continue                                         # an email / website line: the name may be next
        if _RE_LABELLED.match(below.text) or not re.search(r"[A-Za-z]{2}", text) \
                or re.search(r"\d{3,}", text) or _items.ADDRESS_LIKE.search(text):
            return None                                      # an address or a phone: no name printed
        value = _person_value(text)
        return value or None
    return None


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
        if m and re.match(r"\s*\d", m.group(1)) and any(p.search(m.group(1)) for p, _ in DATE_PATTERNS):
            continue        # "Pay by: 5 July 2025" is a due date, not a way of paying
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
    # An invoice that prints the seller's bank account to pay into ("Account No.:
    # 123-456-7890" under a bank name) asks for a bank transfer. Not certain, so
    # it is shown for review.
    text = _norm(result.raw_text)
    if re.search(r"\b(?:account|acc|a c)\s*(?:no|number)\b", text) and re.search(r"\bbank\b", text):
        return FieldResult("payment_mode", "03", 70, "anchor", ["03"])
    return FieldResult("payment_mode", None, 0, "pattern", [])


_RE_ANY_PHONE = re.compile(r"\+?\(?\d[\d\-\s().]{6,}\d")
_PHONE_WORDS = ("tel", "phone", "fax", "whatsapp", "hp", "h p", "mobile", "contact")


def _phone_value(text: str) -> str | None:
    """A phone number in `text`: a Malaysian one as digits ("0123456789"),
    any other as printed ("+123-456-7891"), never assuming a country."""
    m = RE_MY_PHONE.search(text)
    if m:
        return re.sub(r"[-\s]", "", m.group(1))
    for m in _RE_ANY_PHONE.finditer(text):
        v = re.sub(r"\s+", " ", m.group(0)).strip()
        digits = re.sub(r"\D", "", v)
        if 9 <= len(digits) <= 15 and not any(p.search(v) for p, _ in DATE_PATTERNS):
            return v
    return None


# ── Blocks under a heading: the buyer's, the shipping recipient's ──────────
_RE_BUYER_HEAD = re.compile(r"\b(bill(?:ed)?\s*to|invoiced?\s*to|issued\s*to|sold\s*to|kepada|"
                            r"customer|buyer|pelanggan|pembeli)\b\s*:?", re.I)
_RE_SHIP_HEAD = re.compile(r"\b(ship(?:ped)?\s*to|deliver(?:ed|y)?\s*to|delivery\s*address|shipping\s*address|"
                           r"deliver\s*address|alamat\s*penghantaran|hantar\s*ke|consignee)\b\s*:?", re.I)
# Words after "Customer" that make it a label of something else, not a heading.
_NOT_A_BLOCK = re.compile(r"\s*(id|no|code|copy|service|care|support|signature|sign|tin|ref|number|#)\b", re.I)
_RE_OTHER_HEAD = re.compile(r"\s*(payment\s*information|payment\s*details|bank\s*details|remarks?|notes?|terms|"
                            r"supplier|vendor|seller|from)\b\s*:?", re.I)


def _runs(words: list[Word], gap: float) -> list[list[Word]]:
    """A line's words cut into column runs at gaps wider than `gap`."""
    ws = sorted(words, key=lambda w: w.x)
    runs: list[list[Word]] = []
    for w in ws:
        if runs and w.x - runs[-1][-1].right <= gap:
            runs[-1].append(w)
        else:
            runs.append([w])
    return runs


def _headings(result: OcrResult, rx: re.Pattern) -> list[tuple[int, list[Word], list[Word]]]:
    """Every place `rx` is printed as a heading, at WORD level, so two headings
    side by side ("Bill To:      Ship To:") are told apart. Each hit:
    (line index, the heading's words, the words after it in the same run)."""
    hits = []
    for i, line in enumerate(result.lines):
        h = max((w.h for w in line.words), default=10)
        for run in _runs(line.words, max(2.5 * h, 20)):
            text, starts = "", []
            for w in run:
                starts.append(len(text) + (1 if text else 0))
                text = (text + " " + w.text) if text else w.text
            m = rx.match(text) or rx.search(text)
            if not m or m.start() > 0 and not re.search(r"[:]\s*$", text[:m.start()]) and m.start() > 2:
                continue
            if rx is _RE_BUYER_HEAD and _NOT_A_BLOCK.match(text[m.end():]):
                continue                                     # "Customer ID 123", "Customer Service"
            first = max(k for k, st in enumerate(starts) if st <= m.start())
            last = max(k for k, st in enumerate(starts) if st < m.end())
            hits.append((i, run[first:last + 1], run[last + 1:]))
    return hits


def _block_under(result: OcrResult, li: int, head: list[Word], tail: list[Word],
                 max_lines: int = 8) -> list[tuple[int, str, list[Word]]]:
    """
    The block a heading introduces: what follows it on its own line, then the
    lines below it IN ITS COLUMN, until a gap, another heading, or the item
    table. Each entry: (line index, text, words).
    """
    x0, x1 = head[0].x, head[-1].right
    h = max(w.h for w in head)
    out: list[tuple[int, str, list[Word]]] = []
    if tail:
        out.append((li, " ".join(w.text for w in tail), tail))
    last_bottom = max(w.bottom for w in head + tail)
    for j in range(li + 1, min(li + 1 + max_lines, len(result.lines))):
        ln = result.lines[j]
        if _items._is_header_row(ln):
            break
        hj = max((w.h for w in ln.words), default=h)
        cands = [r for r in _runs(ln.words, max(2.5 * hj, 20))
                 if abs(r[0].x - x0) <= 3 * h or (r[0].x <= x1 and r[-1].right >= x0)]
        if not cands:
            if ln.top - last_bottom > 1.5 * h:
                break
            continue
        run = min(cands, key=lambda r: abs(r[0].x - x0))
        if min(w.y for w in run) - last_bottom > 2.5 * max(h, hj):
            break                                            # a gap: the block has ended
        text = " ".join(w.text for w in run)
        if _RE_BUYER_HEAD.match(text) or _RE_SHIP_HEAD.match(text) or _RE_OTHER_HEAD.match(text):
            break                                            # the next block's heading
        out.append((j, text, run))
        last_bottom = max(w.bottom for w in run)
    return out


def _block_entries(result: OcrResult, kind: str) -> list[tuple[int, str, list[Word]]]:
    """The buyer's ("buyer") or the shipping recipient's ("ship") block.
    The buyer block falls back to a "Ship to" one when no "Bill to" is printed."""
    rx = _RE_SHIP_HEAD if kind == "ship" else _RE_BUYER_HEAD
    for li, head, tail in _headings(result, rx):
        if kind == "buyer" and _RE_SHIP_HEAD.search(" ".join(w.text for w in head)):
            continue
        block = _block_under(result, li, head, tail)
        if block:
            return block
    if kind == "buyer":
        return _block_entries(result, "ship")
    return []


def _buyer_block(result: OcrResult) -> list[Line]:
    """The LINES the buyer's block runs over (used to keep the customer's phone
    out of the supplier's). See _block_entries."""
    idx = {j for j, _, _ in _block_entries(result, "buyer")}
    return [result.lines[j] for j in sorted(idx)]


def _is_phone_line(text: str) -> bool:
    return bool(_phone_value(text)) and len(re.sub(r"[^A-Za-z]", "", re.sub(
        r"(?i)\b(tel|phone|fax|hp|h/p|mobile|contact|no)\b", "", text))) <= 2


def _address_from(entries: list[tuple[int, str, list[Word]]], skip_first_name: bool = True) -> tuple[str | None, list]:
    """The address lines of a block: the first address-looking line and the
    lines that continue it. A name, a phone, an e-mail or "Attn:" are not
    address; a label prefix ("Address: ") is cut off."""
    from .address import continues_address, looks_like_address
    got: list[tuple[str, list[Word]]] = []
    for k, (_, text, words) in enumerate(entries):
        t = re.sub(r"(?i)^\s*(address|addr|alamat)\s*[:.]?\s*", "", text).strip()
        if _is_phone_line(t) or re.search(r"@|\bemail\b|\battn\b|\battention\b", t, re.I):
            if got:
                break
            continue
        if not got:
            if looks_like_address(t):
                got.append((t, words))
            continue
        if continues_address(t, [g for g, _ in got]) and len(got) < 6:
            got.append((t, words))
        else:
            break
    if not got:
        return None, []
    return ", ".join(t.strip(" ,") for t, _ in got), [w for _, ws in got for w in ws]


def extract_buyer_address(result: OcrResult) -> FieldResult:
    value, _ = _address_from(_block_entries(result, "buyer"))
    if not value:
        return FieldResult("buyer_address", None, 0, "anchor", [])
    from .address import parse
    p = parse(value)
    return FieldResult("buyer_address", value, 82 if (p["postcode"] or p["state"]) else 74, "anchor", [value])


def extract_shipping(result: OcrResult) -> tuple[FieldResult, FieldResult]:
    """The shipping recipient's name and address, under "Ship to / Deliver to /
    Delivery address". Both empty when the document prints no such block."""
    from .address import looks_like_address, parse
    entries = []
    for li, head, tail in _headings(result, _RE_SHIP_HEAD):
        entries = _block_under(result, li, head, tail)
        if entries:
            break
    name = None
    if entries:
        t = entries[0][1].strip()
        if (re.search(r"[A-Za-z]{2}", t) and not looks_like_address(t) and not _is_phone_line(t)
                and ":" not in t and not re.search(r"@|\d{3,}", t)):
            name = _person_value(t) or None
    value, _ = _address_from(entries)
    nf = FieldResult("shipping_name", name, 80 if name else 0, "anchor", [name] if name else [])
    if not value:
        return nf, FieldResult("shipping_address", None, 0, "anchor", [])
    p = parse(value)
    return nf, FieldResult("shipping_address", value, 82 if (p["postcode"] or p["state"]) else 74, "anchor", [value])


def extract_supplier_address(result: OcrResult, supplier: FieldResult) -> FieldResult:
    """
    The seller's address, outside the buyer and shipping blocks:
      1. after an "Address:" / "Alamat:" label;
      2. under the seller's NAME, in its column: the letterhead on a receipt,
         or the name printed again at the foot of a template invoice
         ("Juliana Silva / 123 Anywhere St., Any City") — skipping a
         registration or tax-ID line in between.
    """
    from .address import continues_address, looks_like_address, parse
    blocked = {j for j, _, _ in _block_entries(result, "buyer")} | \
              {j for li, hd, tl in _headings(result, _RE_SHIP_HEAD) for j, _, _ in _block_under(result, li, hd, tl)}

    def done(value: str, base: float) -> FieldResult:
        p = parse(value)
        return FieldResult("supplier_address", value, base if (p["postcode"] or p["state"]) else base - 8,
                           "anchor", [value])

    for j, line in enumerate(result.lines):
        if j in blocked:
            continue
        m = re.search(r"(?i)(?<![a-z])(address|alamat)\s*[:.]\s*(.+)$", line.text)
        if m and not re.search(r"(?i)(customer|buyer|delivery|shipping|billing|e-?mail)\s*$",
                               line.text[:m.start()]):
            parts = [m.group(2).strip()]
            for nxt in result.lines[j + 1:j + 4]:
                if continues_address(nxt.text, parts) and ":" not in nxt.text:
                    parts.append(nxt.text.strip())
                else:
                    break
            return done(", ".join(p.strip(" ,") for p in parts), 82)

    name = _norm(supplier.value or "")
    if not name:
        return FieldResult("supplier_address", None, 0, "anchor", [])
    toks = name.split()
    for j, line in enumerate(result.lines):
        if j in blocked:
            continue
        h = max((w.h for w in line.words), default=10)
        for run in _runs(line.words, max(2.5 * h, 20)):
            norm = [_norm(w.text) for w in run]
            at = next((k for k in range(len(norm) - len(toks) + 1) if norm[k:k + len(toks)] == toks), None)
            if at is None:
                continue
            span = run[at:at + len(toks)]
            if at > 0 and run[at - 1].text.rstrip().endswith(":"):
                continue                                     # "Account Name: Juliana Silva": a label's value
            got, skipped = [], 0
            x0, x1 = span[0].x, span[-1].right
            last_bottom = max(w.bottom for w in span)
            for k in range(j + 1, min(j + 8, len(result.lines))):
                if k in blocked or _items._is_header_row(result.lines[k]):
                    break
                ln = result.lines[k]
                hk = max((w.h for w in ln.words), default=h)
                cands = [r for r in _runs(ln.words, max(2.5 * hk, 20)) if r[0].x <= x1 + h and r[-1].right >= x0 - h]
                if not cands:
                    if ln.top - last_bottom > 3 * h:
                        break
                    continue                                 # a line of the other column, between
                if min(w.y for r in cands for w in r) - last_bottom > 3 * h:
                    break                                    # too far below: not this name's block
                last_bottom = max(w.bottom for r in cands for w in r)
                text = " ".join(w.text for w in max(cands, key=lambda r: min(r[-1].right, x1) - max(r[0].x, x0)))
                text = re.sub(r"(?i)^\s*(address|alamat)\s*[:.]?\s*", "", text)
                if not got:
                    if looks_like_address(text):
                        got.append(text)
                    elif skipped < 2 and re.search(r"(?i)\b(reg|co\.?\s*no|company|roc|brn|sst|gst|tin|\(\d)",
                                                   text) or (skipped < 1 and _norm(text) in name):
                        skipped += 1                         # "(Co. Reg 1234-X)" between the name and the address
                    else:
                        break
                elif continues_address(text, got) and not _is_phone_line(text) and len(got) < 6:
                    got.append(text)
                else:
                    break
            if got:
                return done(", ".join(t.strip(" ,") for t in got), 80)
    return FieldResult("supplier_address", None, 0, "anchor", [])


def extract_buyer_phone(result: OcrResult) -> FieldResult:
    """The customer's phone: inside the buyer block, labelled or not. (LHDN asks
    for the buyer's contact number; a shop receipt usually has none.)"""
    for _, text, _ in _block_entries(result, "buyer"):
        v = _phone_value(text)
        if v and (_is_phone_line(text) or any(k in _norm(text) for k in _PHONE_WORDS)):
            labelled = any(k in _norm(text) for k in _PHONE_WORDS)
            return FieldResult("buyer_phone", v, 82 if labelled else 78, "anchor", [v])
    return FieldResult("buyer_phone", None, 0, "anchor", [])


def extract_supplier_phone(result: OcrResult) -> FieldResult:
    buyer = {id(l) for l in _buyer_block(result)}
    for line in result.lines:
        if id(line) in buyer:
            continue                                         # the customer's phone, not the seller's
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


def extract_currency(result: OcrResult) -> FieldResult:
    """
    The currency the amounts are in. RM / MYR wins whenever it is printed;
    otherwise an ISO code (USD, SGD …), then a symbol ($, S$, €, £).  A bare
    "$" is read as USD below the review line, since S$ and A$ also exist.
    """
    from .currency import detect                          # every currency, one table (currency.py)
    found = detect(result.raw_text)
    if found:
        return FieldResult("currency", found[0], found[1], "pattern", [found[0]])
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
    OFF unless SUPPLIER_MEMORY=1.

    Fills a supplier's TIN / registration / SST / phone from values confirmed
    on an EARLIER document (source "memory"). That is remembering values, not
    reading this document: a number that changes from one invoice to the next
    (a customer's phone on a "Billed to" block) comes back stale. The AI
    service reads what is printed and learns LAYOUTS; a supplier's master
    data belongs in the application's database, which Node owns.
    """
    if os.getenv("SUPPLIER_MEMORY", "0").lower() not in ("1", "true", "yes"):
        return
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
        if m:
            return m.group(1) if m.groups() else m.group(0)
        # An old-style number printed without its hyphen ("289892V"), as the
        # labelled reader (RE_BRN_ANCHORED) accepts it.
        m = re.fullmatch(r"\s*(\d{6,7}-?[A-Z])\s*", t)
        return m.group(1) if m else None
    if field in ("supplier_phone", "buyer_phone"):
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
              "replaced": [], "disagree": [], "rejected": []}
    page_lines = [l.text for l in result.lines]
    for entity, field in MODEL_TEXT_FIELDS.items():
        if entity not in best or field not in field_map:
            continue
        text, prob = best[entity]
        mv = _model_value(field, text)
        if not mv:
            continue
        f = field_map[field]
        # The same guard as the LLM: a value the model assembles must be printed
        # as it is on the page. Words it skipped ("HYATT REGENCY RESORT" from
        # "HYATT REGENCY KUANTAN RESORT") make a value that is printed nowhere.
        printed = _llm.on_page(field, text, page_lines) or _llm.on_page(field, mv, page_lines)
        part_of = set(_norm(mv).split()) <= set(_norm(f.value or "").split())
        if f.value and not _same(field, f.value, mv) and part_of:
            report["disagree"].append({"field": field, "rules": f.value, "model": mv, "p": round(prob, 3),
                                       "why": "part of the rules' value"})
            continue                       # the model's words are all in the rules' value: keep the whole
        if not printed and not (f.value and _same(field, f.value, mv)):
            report["rejected"].append({"field": field, "model": mv, "why": "not printed like this on the page"})
            continue
        owner = _llm.owned_by_other(field, mv, field_map)
        if owner and not (f.value and _same(field, f.value, mv)):
            report["rejected"].append({"field": field, "model": mv, "why": f"already read as {owner}"})
            continue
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


# ── Word ids for the review screen ───────────────────────────────────────────
_PART_NAME = {"desc": "description", "qty": "quantity", "price": "unit_price", "amount": "total_excluding_tax",
              "discount": "discount_amount"}


def _attach_word_ids(result: OcrResult, payload: dict) -> None:
    """
    payload["page"]: every word with its box, in the order the snapshot and
    /corrections use (learning.page_words). payload["field_words"] and
    ["item_words"]: which of those words each value was read from — the same
    placement the overlay draws — so a review screen can highlight them and
    send them back unchanged when the user confirms a value.
    """
    words = _learning.page_words(result)
    payload["page"] = {"width": result.page_width, "height": result.page_height,
                       "words": [[w.text, int(w.x), int(w.y), int(w.right), int(w.bottom)] for w, _ in words]}

    def inside(box) -> list[int]:
        x0, y0, x1, y1 = box
        return [i for i, (w, _) in enumerate(words) if x0 - 1 <= (w.x + w.right) / 2 <= x1 + 1
                and y0 - 1 <= (w.y + w.bottom) / 2 <= y1 + 1]

    field_words, item_words = {}, []
    try:
        from .annotate import plan
        pl = plan(result, payload)
        for key, box in pl["fields"].items():
            ids = inside(box)
            for extra in pl.get("extra", {}).get(key, []):
                ids += inside(extra)
            if ids:
                field_words[key] = sorted(set(ids))
        position = {id(d): k for k, d in enumerate(payload["items"])}
        item_lines = (payload.get("regions") or {}).get("item_lines") or []
        item_words = [{} for _ in payload["items"]]
        for it in pl["items"]:
            k = position.get(id(it["item"]))
            if k is None:
                continue
            parts = {}
            for name, boxes in it["parts"].items():
                if name in _PART_NAME and isinstance(boxes, list):
                    ids = sorted({i for b in boxes for i in inside(b)})
                    if ids:
                        parts[_PART_NAME[name]] = ids
            code = (it["item"].get("item_code") or "").split()
            src = set(item_lines[k]) if k < len(item_lines) else set()
            if code and src:
                ids = [i for i, (w, li) in enumerate(words) if li in src and w.text in code]
                if ids:
                    parts["item_code"] = ids
            item_words[k] = parts
    except Exception:                                      # highlighting is a convenience
        pass
    payload["field_words"], payload["item_words"] = field_words, item_words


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
    page_image = getattr(result, "image", None)
    if not already_prepared:
        result = prepare_result(result)
    if page_image is not None and getattr(result, "image", None) is None:
        result.image = page_image                           # regrouping builds a new result

    items, unparsed, item_start, summary_start, unparsed_lines = _items.extract_items(result)

    # Who the supplier is comes first: what was learned from this supplier's
    # earlier receipts (learning.py) shapes how the bill is read.
    supplier = extract_supplier_name(result, item_start)
    if not supplier.value:
        supplier = _supplier_from_account(result) or supplier
    tin_f = extract_tin(result, supplier.value)
    reg_f = extract_registration_no(result, item_start)
    sst_f = extract_sst(result, supplier.value)
    keys = _learning.identity_keys(supplier.value, reg_f.value, sst_f.value, tin_f.value)
    # A layout the user has corrected before: found by printed ID / name, or by
    # its fixed words when the name is misread (learning.find_template).
    try:
        item_line_set = {i for it in items for i in it.source_lines}
        tpl, tpl_how = _learning.find_template(keys, result, item_line_set)
        hints = _learning.column_hints(tpl)
        learned = _learning.learned_labels(keys, tpl)
        if hints or learned:
            # Read the table again knowing its columns and where its bill starts.
            items, unparsed, item_start, summary_start, unparsed_lines = _items.extract_items(
                result, hints, set(learned))
    except Exception:                                   # learning must never break extraction
        tpl, tpl_how, learned = None, "", {}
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
        extract_buyer_phone(result),
        extract_supplier_address(result, supplier),
        extract_buyer_address(result),
        *extract_shipping(result),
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
        templated = _learning.apply_template(result, keys, field_map, tpl, tpl_how) if tpl else []
    except Exception:
        templated = []
    kie_report = _apply_kie(result, field_map, checks)
    # Last resort: a local LLM (Ollama), off unless LLM_ENABLED=1. It only fills
    # gaps with values printed on the page; see llm.py.
    # A rules value that cannot be its field (an email read as the buyer's
    # name) is flagged first, with or without an LLM.
    misfits = _llm.demote_misfits(field_map)
    llm_report = _llm.apply(result, field_map, checks, FieldResult, _items.Check, _model_value)
    if misfits:
        llm_report["misfits"] = misfits
    # The seller's address is found under the seller's name: if a later stage
    # named the seller differently (a learned layout, the LLM), look again.
    if not field_map["supplier_address"].value and field_map["supplier_name"].value \
            and _norm(field_map["supplier_name"].value) != _norm(supplier.value or ""):
        field_map["supplier_address"] = extract_supplier_address(result, field_map["supplier_name"])

    for f in field_map.values():
        f.confidence = max(0.0, min(99.0, round(f.confidence, 1)))

    payload = {
        "fields": {k: v.dict() for k, v in field_map.items()},
        "items": [i.dict() for i in items],
        "summary": summary.dict(),
        "checks": [c.dict() for c in checks],
        "unparsed_items": unparsed,
        # Each address split into the parts LHDN asks for (address.py); every
        # key always present, null when not printed.
        "addresses": {kind: _address.parse(field_map[f"{kind}_address"].value)
                      for kind in ("supplier", "buyer", "shipping")},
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
                     "template_fields": templated,
                     # how a learned layout was recognised: "id" (registration / SST / TIN),
                     # "name", "layout" (its fixed words), or "" when none applies
                     "template": tpl_how,
                     "template_columns": _learning.column_hints(tpl)},
    }
    _attach_word_ids(result, payload)
    if keep_snapshot:
        try:
            payload["extraction_id"] = _learning.save_snapshot(result, payload)
        except Exception:
            payload["extraction_id"] = None
    return payload
