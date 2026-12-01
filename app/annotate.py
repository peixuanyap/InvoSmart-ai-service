"""
Stage 8 — show WHERE each value came from.

`compare_view.py` answers "what did the OCR engine actually see".  This
answers the next question: having read the page, which pixels produced the
supplier name, which produced the total, and which line on the receipt became
item 3.

The point is not decoration.  Every field this service returns carries a
`source` — printed, derived, anchor, memory, position — and a confidence, and
the whole argument for a rules-and-reasoning pipeline over an end-to-end
model is that those are auditable.  An overlay makes them auditable by
looking, which is the fastest review there is: a supplier box drawn around
the wrong line is obvious in a second, where the same error in a JSON
response has to be read and understood.

Boxes are drawn on the PREPROCESSED image, because that is the coordinate
space the OCR words live in.  Seeing the crop and deskew applied is a feature:
if the box is in the wrong place, the geometry is what went wrong, not the
regex.

Colour is by FIELD, not by confidence — confidence is already printed in the
label, and a page of green and amber boxes tells you nothing about which box
is the total.  Low-confidence boxes are drawn dashed instead.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

# BGR.  Chosen to stay distinguishable when the page behind them is grey.
COLOURS = {
    "supplier_name": (0, 140, 255),      # orange
    "tin": (0, 200, 255),                # amber
    "registration_no": (0, 200, 255),
    "sst": (0, 200, 255),
    "invoice_number": (200, 60, 200),    # magenta
    "issue_date": (220, 120, 0),         # blue
    "issue_time": (200, 160, 60),      # lighter blue: often sits right beside the date
    "buyer_name": (160, 90, 40),         # slate
    "supplier_phone": (120, 120, 120),
    "buyer_phone": (160, 90, 40),        # slate, like the buyer name
    "supplier_address": (0, 150, 200),   # darker amber: the seller's block
    "buyer_address": (150, 110, 70),     # slate: the buyer's block
    "shipping_name": (120, 60, 160),     # purple: the shipping block
    "shipping_address": (120, 60, 160),
    "total_payable": (40, 50, 220),      # red — the number that matters most
    "total_excluding_tax": (60, 120, 220),
    "total_tax_amount": (60, 160, 60),   # green
    "subtotal": (90, 170, 90),
    "rounding_amount": (150, 150, 150),
    "total_including_tax": (60, 120, 200),
    "discount_amount": (40, 150, 40),
    "charge_amount": (120, 100, 200),
}
ITEM_COLOUR = (90, 90, 90)
WORD_COLOUR = (215, 215, 215)
DEFAULT_COLOUR = (100, 100, 100)

_NORM = re.compile(r"[^A-Z0-9]")


def _norm(s: str) -> str:
    return _NORM.sub("", (s or "").upper())


_SEP = re.compile(r"[^A-Z0-9]+")


def _marked(text: str) -> str:
    """Upper-case letters and digits, with every run of anything else kept as
    a single '|' — so "(202501213322¢821" stays two numbers, not one."""
    return _SEP.sub("|", (text or "").upper())


def _aligned(joined: str, target: str) -> bool:
    """
    `target` (letters and digits only) occurs in `joined` (a _marked string),
    allowing separators between its characters, and is not glued to further
    digits on either side.

    Separators may sit INSIDE a match — that is what lets "RM1,158.60" match
    1158.60 — but a digit run must start and end where the printed number
    does, or 0.00 ("000") would match inside 10.00, and 4099 inside 40990.
    """
    if not target:
        return False
    rx = re.compile(r"\|?".join(re.escape(c) for c in target))
    for m in rx.finditer(joined):
        a, b = m.start(), m.end()
        before_ok = a == 0 or not (joined[a - 1].isdigit() and target[0].isdigit())
        after_ok = b == len(joined) or not (joined[b].isdigit() and target[-1].isdigit())
        if before_ok and after_ok:
            return True
    return False


def _find_span(line_words, value: str):
    """
    Smallest contiguous run of words in `line_words` whose joined text contains
    `value`.  Returns (x, y, x2, y2) or None.

    Matching ignores punctuation inside a value: the extractor normalises as it
    goes ("RM1,158.60" on the page becomes 1158.6 in the payload, "25/09/2026"
    becomes 2026-09-25), so a literal comparison would miss almost everything.

    A COMPLETE match is always preferred.  Only when none exists on the line is
    a near-complete run accepted (OCR occasionally drops a character) — taking
    the partial one first boxed "27 Sep" of "27 Sep 26" and stopped.
    """
    target = _norm(value)
    if not target or not line_words:
        return None
    n = len(line_words)
    for partial in (False, True):
        best = None
        for i in range(n):
            joined = ""
            for j in range(i, n):
                joined += ("|" if joined else "") + _marked(line_words[j].text)
                # One separator between words, however much punctuation: a word
                # ending in "." or "," ("No." "7,") would otherwise leave "NO||7"
                # and "No. 7" would never match.
                joined = re.sub(r"\|{2,}", "|", joined)
                flat = joined.replace("|", "")
                hit = _aligned(joined, target) if not partial else (
                    flat in target and len(flat) >= max(4, len(target) - 2))
                if hit:
                    span = line_words[i:j + 1]
                    box = (min(w.x for w in span), min(w.y for w in span),
                           max(w.right for w in span), max(w.bottom for w in span))
                    if best is None or (box[2] - box[0]) < (best[2] - best[0]):
                        best = box
                    break
                if len(flat) > len(target) + 12:
                    break
        if best:
            return best
    return None


_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_MONTH_ABBR = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
               "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_MONTH_FULL = ("JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER",
               "OCTOBER", "NOVEMBER", "DECEMBER")
_WHOLE_MONEY = re.compile(r"^(\d+)\.00$")


def _variants(value: str) -> list[str]:
    """
    The payload holds a NORMALISED value; the page holds whatever it printed.
    Dates and times are where those two never coincide:

        issue_date  2026-08-15   printed as  15/08/2026
        issue_time  13:57:05     printed as  1:57:05 PM

    Stripped to digits, 135705 and 15705 share no substring, so a value the
    extractor read perfectly well is simply never found on the page and its
    box goes undrawn. Longest forms are tried first — a bare "157" would
    happily match inside a receipt number.
    """
    out = [value]
    m = _WHOLE_MONEY.match(str(value))
    if m:
        out.append(m.group(1))          # 957.00 printed as "$957" (see locate_field: label required)
    m = _ISO_DATE.match(str(value))
    if m:
        y, mo, d = m.groups()
        mon = _MONTH_ABBR[int(mo) - 1]
        full, d1 = _MONTH_FULL[int(mo) - 1], str(int(d))
        out += [f"{d}{mo}{y}", f"{d}{mo}{y[2:]}", f"{mo}{d}{y}",
                f"{d}{mon}{y}", f"{d}{mon}{y[2:]}", f"{y}{mo}{d}",
                # "30 July 2025", "5 July 2025", "July 30, 2025"
                f"{d}{full}{y}", f"{d1}{full}{y}", f"{d1}{mon}{y}", f"{full}{d1}{y}", f"{mon}{d1}{y}"]
    m = _ISO_TIME.match(str(value))
    if m:
        h, mi, sec = int(m.group(1)), m.group(2), m.group(3)
        h12 = h % 12 or 12
        ap = "PM" if h >= 12 else "AM"
        # 12-hour clocks print the hour both ways: "8:17 PM" and "08:17 PM".
        twelve = [f"{h12}", f"{h12:02d}"]
        if sec:
            out += [f"{hh}:{mi}:{sec} {ap}" for hh in twelve] + [f"{h:02d}:{mi}:{sec}"] + \
                   [f"{hh}:{mi}:{sec}" for hh in twelve]
        out += [f"{hh}:{mi} {ap}" for hh in twelve] + [f"{h:02d}:{mi}"] + [f"{hh}:{mi}" for hh in twelve]
    return out


# The word a receipt puts next to each value. Several fields routinely carry
# the SAME number — on a receipt with no tax, subtotal, total excluding tax and
# total payable are all 495.75 — and without a hint all three box the first
# occurrence, stacking three labels on one line and hiding two of them.
LINE_HINTS = {
    "subtotal": r"sub\s*-?\s*total|gross|jumlah kecil",
    "total_excluding_tax": r"excl|before tax|sebelum cukai",
    "total_including_tax": r"incl|inclusive|termasuk",
    "total_payable": r"total|payable|amount due|jumlah|balance|nett",
    "total_tax_amount": r"sst|gst|tax|cukai",
    "rounding_amount": r"round|adj|pembundaran",
    "discount_amount": r"disc|saving|less|potongan|diskaun|rebate|promo|voucher|coin|redeem|cashback",
    "charge_amount": r"charge|caj|surcharge|service|sustainab|fee|shipping|postage|deliver|courier|freight",
    "issue_date": r"date|tarikh",
    "issue_time": r"time|masa|date|tarikh",
    "invoice_number": r"invoice|inv\b|resit|receipt|bill|no\b",
    "tin": r"\btin\b",
    "sst": r"sst",
    "registration_no": r"reg|roc|co\.? no|company",
    "supplier_phone": r"tel|phone|fax|hp",
    "buyer_phone": r"tel|phone|hp|mobile|contact",
}


def _locate_block(result, value: str, taken: set) -> list | None:
    """Boxes for a multi-line value ("123 Anywhere St., Any City, ST 12345"):
    its first part where it is not taken yet, each next part on the same line
    or one of the next three, in order."""
    segs = [s for s in re.split(r",\s*", str(value)) if s.strip()]
    if not segs:
        return None
    lines = result.lines
    for i, line in enumerate(lines):
        first = _find_span(line.words, segs[0])
        if not first or first in taken:
            continue
        boxes, at, ok = [first], i, True
        for seg in segs[1:]:
            hit = None
            for j in range(at, min(at + 4, len(lines))):
                b = _find_span(lines[j].words, seg)
                if b and b not in boxes and b not in taken:
                    hit = (j, b)
                    break
            if hit is None:
                ok = False
                break
            at = hit[0]
            boxes.append(hit[1])
        if ok:
            return boxes
    return None


def locate_field(result, value: str, prefer_top: bool = False,
                 key: str | None = None, taken: set | None = None,
                 allow_fallback: bool = True, skip: set | None = None):
    """
    Box for `value` on the page, or None.

    `key` names the field, which lets a shared value be disambiguated by the
    label printed beside it. `taken` holds boxes already claimed by other
    fields, so a second field with the same number looks for its own.
    """
    if value in (None, ""):
        return None
    hint = re.compile(LINE_HINTS[key], re.I) if key in LINE_HINTS else None
    if hint is not None and key in NOT_HINTS:
        hint = _Excluding(hint, NOT_HINTS[key])
    fallback = None
    whole = _WHOLE_MONEY.match(str(value))
    for variant in _variants(str(value)):
        is_whole = bool(whole) and variant == whole.group(1)
        if is_whole and hint is None:
            continue                    # a bare "957" is only trusted beside its own label
        for prefer_hint in (True, False) if hint else (False,):
            if not prefer_hint and hint is not None and (not allow_fallback or is_whole):
                continue
            box = _locate_one(result, variant, prefer_top, hint if prefer_hint else None, taken,
                              skip, reverse=key in BOTTOM_UP)
            if box:
                if prefer_hint or hint is None:
                    return box
                fallback = fallback or box
    return fallback


# The amount payable is the LAST total on a receipt ("Total Sales" comes before
# "Total After Adj", "Gross Total" before "Nett Total"), so it is looked for from
# the bottom of the page up.
BOTTOM_UP = {"total_payable", "paid_amount", "change_amount"}


def _locate_one(result, value: str, prefer_top: bool = False,
                hint=None, taken: set | None = None, skip: set | None = None,
                reverse: bool = False):
    """Smallest matching span, searching the top of the page first when asked."""
    scopes = ([result.lines[:max(8, len(result.lines) // 3)], result.lines]
              if prefer_top else [result.lines])
    for lines in scopes:
        order = range(len(lines) - 1, -1, -1) if reverse else range(len(lines))
        for i in order:
            line = lines[i]
            if skip and i in skip:
                continue
            if hint is not None and not _hint_near(lines, i, hint):
                continue
            box = _find_span(line.words, str(value))
            if box and (taken is None or box not in taken):
                return box
    return None


class _Excluding:
    """A label pattern that also refuses lines carrying another field's label."""

    def __init__(self, want, avoid):
        self.want, self.avoid = want, avoid

    def search(self, text: str):
        return None if self.avoid.search(text) else self.want.search(text)


from .currency import PREFIX_RE as _CUR, printed_forms as _printed_forms  # noqa: E402

_MONEYISH = re.compile(r"\d[\d,]*\.\d{2}|" + _CUR + r"\.?\s?\d[\d,]*")


class _NamesTax:
    """Lines whose subject is a tax ("Total Service Tax 8%") — but not totals that
    merely say they include one ("Total After Adj INCL SVC TAX")."""

    def search(self, text: str):
        from .items import _names_a_tax, _norm as norm
        n = norm(text)
        return True if re.search(r"sst|gst|tax|cukai", n) and _names_a_tax(n) else None


class _AnyOf:
    def __init__(self, *patterns):
        self.patterns = patterns

    def search(self, text: str):
        return next((True for p in self.patterns if p.search(text)), None)


NOT_HINTS = {
    "total_payable": _AnyOf(re.compile(r"sub\s*-?\s*total|gross|item|qty|excl|before tax|"
                                       r"round|discount|saving|charge", re.I), _NamesTax()),
    "subtotal": re.compile(r"nett|payable|amount due|round", re.I),
}


def _hint_near(lines, i: int, hint) -> bool:
    """
    Does line i carry the label, or is its label on the neighbouring line?

    Receipts often print a big total on its own line under (or beside, a few
    pixels lower) its label — "Nett Total" then "495.75" — and OCR splits them.
    The neighbour only counts when it carries no amount of its own, so the
    label of one total can never be borrowed by the next.
    """
    if hint.search(lines[i].text):
        return True
    if _MONEYISH.search(lines[i].text) and len(_MONEYISH.sub("", lines[i].text).split()) <= 1:
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines) and hint.search(lines[j].text) \
                    and not _MONEYISH.search(lines[j].text):
                return True
    return False


def _dashed_rect(img, p1, p2, colour, thickness=2, dash=12):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), colour, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), colour, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), colour, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), colour, thickness)


def _label(img, text, x, y, colour, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(th + 4, y)
    x = max(0, min(x, img.shape[1] - tw - 7))       # keep it on the page
    cv2.rectangle(img, (x, y - th - 5), (x + tw + 6, y + 2), colour, -1)
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


# Fields whose VALUE is a code, not text printed on the page — "04" is never
# printed, "Credit Card" is. These are located by the words that justify them.
CODE_FIELD_COLOURS = {
    "currency": (30, 160, 160),
    "payment_mode": (170, 80, 160),
    "tax_type_code": (60, 160, 60),
    "tax_rate": (60, 160, 60),
}
# Summary values that are not in `fields` but are just as much "extracted".
SUMMARY_EXTRAS = {
    "paid_amount": ((170, 80, 160), r"cash|tunai|card|kad|visa|master|amex|debit|credit|tng|"
                    r"touch|grab|boost|shopee|wallet|duitnow|qr|fpx|paid|tender|bayaran"),
    "change_amount": ((150, 110, 150), r"change|baki"),
    "item_count": ((110, 110, 110), r"item|qty|bilangan|count"),
}
ITEM_SHADES = [(120, 80, 30), (30, 110, 120)]    # alternate so neighbours separate
PART_COLOURS = {
    "qty": (170, 60, 170),
    "price": (150, 130, 0),
    "amount": (0, 120, 240),
    "discount": (40, 150, 40),
    "barcode": (140, 140, 140),
}
UNPARSED_COLOUR = (40, 40, 200)
PAYMENT_LABELS = {"01": "cash", "02": "cheque", "03": "bank transfer", "04": "credit card",
                  "05": "debit card", "06": "e-wallet", "07": "digital bank"}
_NOT_READ = ("derived", "default", "none")


_ALNUM = re.compile(r"[A-Za-z0-9]")


def _box_of(words, pad=0):
    return (min(w.x for w in words) - pad, min(w.y for w in words) - pad,
            max(w.right for w in words) + pad, max(w.bottom for w in words) + pad)


_MERIDIEM = re.compile(r"^[AP]\.?M\.?$", re.I)


def _with_meridiem(result, box):
    """
    Grow a time box over the "AM"/"PM" printed after it. The time is matched on
    its digits, so "08:17 PM" was boxed as "08:17" alone — yet the PM is what
    turned it into 20:17, and leaving it outside the box hides half the reading.
    """
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1)
    for w in result.words:
        cy = w.y + w.h / 2
        if y1 <= cy <= y2 and 0 <= w.x - x2 <= 2.5 * h and _MERIDIEM.match(w.text.strip()):
            return (x1, min(y1, w.y), max(x2, w.right), max(y2, w.bottom))
    return box


def _close(a, b, tol=0.006):
    return a is not None and b is not None and abs(abs(a) - abs(b)) <= tol


# ── code-valued fields ──────────────────────────────────────────────────────


def _locate_currency(result, value: str):
    """The RM / MYR the currency was read from. A token like "RM59.00" gets a
    box around its "RM" part only — the number belongs to an amount field."""
    words = _printed_forms(str(value))                   # "USD" -> US$, USD, $ (currency.py)
    alt = "|".join(re.escape(w) for w in words)
    whole = re.compile(rf"^\(?(?:{alt})\)?[:.]?$", re.I)
    prefix = re.compile(rf"^\(?(?:{alt})(?=[\d.,])", re.I)
    for line in result.lines:
        for w in line.words:
            if whole.match(w.text):
                return (w.x, w.y, w.right, w.bottom)
    # "$957": prefer the sign on the total line, the one a reader checks
    lines = sorted(result.lines, key=lambda l: 0 if re.match(r"\s*(?:grand\s+|nett?\s+)?total\b|\s*jumlah\b",
                                                         l.text, re.I) else 1)
    for line in lines:
        for w in line.words:
            m = prefix.match(w.text)
            if m:
                frac = len(m.group(0)) / max(len(w.text), 1)
                return (w.x, w.y, w.x + max(int(w.w * frac), 6), w.bottom)
    return None


def _locate_payment(result, code: str):
    """The tender line that justified the payment-mode code ("Credit Card",
    "Visa", "DUITNOW QR"), searched bottom-up as the extractor does."""
    try:
        from .extract import PAYMENT_MODE_HINTS
    except Exception:                                          # pragma: no cover
        return None
    hints = sorted(PAYMENT_MODE_HINTS.get(str(code), []), key=len, reverse=True)
    for line in reversed(result.lines):
        low = line.text.lower()
        if re.search(r"\b(change|baki|balance)\b", low) or "cash sales" in low:
            continue
        for h in hints:
            if re.search(r"(?<![a-z])" + re.escape(h) + r"(?![a-z])", low):
                box = _find_span(line.words, h)
                if box:
                    return box
    if str(code) == "03":
        # extract_payment_mode: bank details to pay into ("Account No.: 123-456-7890")
        for line in result.lines:
            m = re.search(r"\b(account|acc|a/c)\.?\s*(no|number)\b", line.text, re.I)
            if m:
                box = _find_span(line.words, m.group(0))
                if box:
                    return box
    return None


def _locate_tax_label(result, payload):
    """
    The words that decided tax_type_code.

    With printed tax lines, that is the label on the line carrying the tax —
    "Service Tax 8%", not the "Service Tax 6% 0.00" above it on a hotel folio.
    Without one, it is the keyword extract_tax_type() keyed on ("service tax",
    "SST"); a document title such as "TAX INVOICE" is never evidence of a tax
    type, and is skipped.
    """
    from .extract import TAX_TYPE_HINTS
    code = str((payload.get("fields", {}).get("tax_type_code") or {}).get("value") or "")
    tax_lines = sorted((payload.get("summary") or {}).get("tax_lines", []),
                       key=lambda tl: -(tl.get("amount") or 0))
    labels = [tl.get("label", "") for tl in tax_lines if tl.get("label")]
    if labels and (tax_lines[0].get("amount") or 0) > 0:
        labels = labels[:1]
    words = list(TAX_TYPE_HINTS.get(code, [])) + ["service tax", "sales tax", "tourism tax",
                                                  "svc tax", "sst", "gst", "tax", "cukai"]
    title = re.compile(r"tax\s+invoice|invois\s+cukai|e-?invoice", re.I)
    for restrict in (True, False) if labels else (False,):
        for line in result.lines:
            if restrict and not any(_norm(line.text)[:20] in _norm(l) or _norm(l)[:20] in _norm(line.text)
                                    for l in labels):
                continue
            # "Tax Invoice : IV-00036" names the document, not a tax.
            low = title.sub(" ", line.text.lower())
            for w in words:
                if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low):
                    box = _find_span(line.words, w)
                    if box:
                        return box
    return None


def _locate_rate(result, rate: str):
    """The "6%" a tax rate came from — on a tax line if there is one."""
    pat = re.compile(rf"^\(?{re.escape(str(rate))}(?:\.0+)?%\)?$")
    tax = re.compile(r"sst|gst|tax|cukai", re.I)
    for want_tax in (True, False):
        for line in result.lines:
            if want_tax and not tax.search(line.text):
                continue
            for w in line.words:
                if pat.match(w.text):
                    return (w.x, w.y, w.right, w.bottom)
    return None


def _locate_hinted(result, value: str, hint: str, taken: set, skip: set | None = None,
                   reverse: bool = False):
    rx = re.compile(hint, re.I)
    order = range(len(result.lines) - 1, -1, -1) if reverse else range(len(result.lines))
    for i in order:
        line = result.lines[i]
        if (skip and i in skip) or not rx.search(line.text):
            continue
        box = _find_span(line.words, value)
        if box and box not in taken:
            return box
    return None


# ── line items ──────────────────────────────────────────────────────────────
def _item_parts(result, item: dict, line_ids: list[int]) -> dict:
    """
    Split one item's source lines into the boxes a reviewer checks: the words of
    its description, and the tokens its qty, unit price, amount, discount and
    barcode were read from. Matching is by VALUE within the item's own lines, so
    "189.00 189.00" resolves to price (left) and amount (right).
    """
    from .items import tokenize

    lines = [result.lines[i] for i in line_ids if 0 <= i < len(result.lines)]
    toks_by_line = [(ln, tokenize(ln)) for ln in lines]
    parts: dict[str, list] = {"desc": [], "qty": [], "price": [], "amount": [],
                              "discount": [], "discount_label": [], "barcode": []}

    modifier_lines = {id(ln) for ln, toks in toks_by_line
                      if any(t.kind == "money" and t.negative for t in toks)}
    moneys = [(ln, t) for ln, toks in toks_by_line for t in toks if t.kind == "money"]

    amount_tok = None
    target = item.get("printed_amount")
    if target is None:
        target = item.get("total_excluding_tax")
    cands = [(ln, t) for ln, t in moneys if not t.negative and _close(t.value, target)]
    if cands:
        amount_tok = max(cands, key=lambda c: c[1].right)
        parts["amount"].append(_box_of([amount_tok[1].word]))

    price_tok = None
    cands = [(ln, t) for ln, t in moneys if not t.negative and _close(t.value, item.get("unit_price"))
             and (amount_tok is None or t is not amount_tok[1])]
    if cands:
        price_tok = max(cands, key=lambda c: c[1].right)
        parts["price"].append(_box_of([price_tok[1].word]))

    data_line = (amount_tok or price_tok or (None, None))[0]
    qty = item.get("quantity")
    for ln, toks in toks_by_line:
        if data_line is not None and ln is not data_line:
            continue
        # The quantity sits among the numbers, wherever the Qty column is:
        # "3316202450015  1  189.00  189.00" puts it before the price, Shopee's
        # "1  AirPods…  979.00  1  979.00" between price and amount. Never the
        # row's own index at the left margin, and never a digit inside the name
        # ("SPF50") — so only numbers after the last word of text count.
        last_text = max((k for k, t in enumerate(toks) if t.kind == "text"), default=-1)
        # A Qty column printed with two decimals ("1.00", "15.00") tokenises as
        # money; it counts too, as long as it is not the price or the amount.
        taken = {id(x[1]) for x in (price_tok, amount_tok) if x}
        qty_kinds = lambda t: t.kind in ("int", "qtydec") or (t.kind == "money" and not t.negative
                                                             and id(t) not in taken)
        q = [t for k, t in enumerate(toks) if k > last_text and qty_kinds(t) and _close(t.value, qty, 0.001)]
        if not q:
            q = [t for k, t in enumerate(toks) if qty_kinds(t) and _close(t.value, qty, 0.001)
                 and not (k == 0 and len(toks) > 1 and toks[1].kind == "text")]
        if q:
            anchors = [x[1] for x in (price_tok, amount_tok) if x]
            best = min(q, key=lambda t: min((abs(t.x - a.x) for a in anchors), default=0))
            parts["qty"].append(_box_of([best.word]))
            break

    name_words = {_norm(x) for x in str(item.get("description") or "").split() if _norm(x)}
    for ln, toks in toks_by_line:
        for t in toks:
            if t.kind == "money" and t.negative:
                parts["discount"].append(_box_of([t.word]))
            elif t.kind == "barcode" and item.get("barcode") and \
                    _norm(t.text) == _norm(item["barcode"]):
                parts["barcode"].append(_box_of([t.word]))
        if id(ln) in modifier_lines:
            label = [t.word for t in toks if t.kind in ("text", "percent") and _ALNUM.search(t.text)]
            if label:
                parts["discount_label"].append(_box_of(label))
            continue
        # A leading number that made it into the name ("3 Tier Letter Tray") is
        # part of the description box too.
        desc = [t.word for k, t in enumerate(toks)
                if (t.kind in ("text", "uom", "percent") or
                    (k == 0 and t.kind in ("int", "index") and _norm(t.text) in name_words
                     and str(item.get("description") or "").startswith(t.text + " ")))
                and _ALNUM.search(t.text)]
        # Only the words that made it into the item's name: a ledger prints a
        # reference ("Guest Name #4407") on the same row, and boxing it as
        # the description says it was read as one.
        named = [w for w in desc if _norm(w.text) and _norm(w.text) in name_words]
        if named or not name_words:
            desc = named or desc
        else:
            desc = []
        if desc:
            parts["desc"].append(_box_of(desc))

    # Outer box from the parts that were read, not from every word on the lines:
    # stray marks at the paper's edge would otherwise stretch it across the page.
    dated = [t.word for ln, toks in toks_by_line for t in toks if t.kind == "date"]
    boxes = [b for k in parts for b in parts[k]] + ([_box_of(dated)] if dated else [])
    if boxes:
        outer = (min(b[0] for b in boxes) - 6, min(b[1] for b in boxes) - 6,
                 max(b[2] for b in boxes) + 6, max(b[3] for b in boxes) + 6)
    else:
        outer = _box_of([w for ln in lines for w in ln.words], pad=5) if lines else None
    return {"outer": outer, **parts}


def _covered(r, rects) -> int:
    """Pixels of `rects` that rectangle `r` would cover."""
    x1, y1, x2, y2 = r
    total = 0
    for a, b, c, d in rects:
        w = min(x2, c) - max(x1, a)
        h = min(y2, d) - max(y1, b)
        if w > 0 and h > 0:
            total += w * h
    return total


def _overlaps(r, rects) -> bool:
    x1, y1, x2, y2 = r
    return any(not (x2 <= a or x1 >= c or y2 <= b or y1 >= d) for a, b, c, d in rects)


def _thick(scale: float) -> int:
    """Stroke width for a font scale: a large label drawn 1 px thin is unreadable."""
    return 1 if scale < 0.7 else 2


def _leader(rect, box, cy):
    """The connector from a label to its box, or None when they touch."""
    a, b, c, d = rect
    x1, y1, x2, y2 = box
    gap_x = max(x1 - c, a - x2, 0)
    gap_y = max(y1 - d, b - y2, 0)
    off_row = abs((b + d) // 2 - cy) > (y2 - y1) // 2
    if not (gap_x > 8 or gap_y > 4 or off_row):
        return None
    side = gap_x > 8
    sx = c if c <= x1 else (a if a >= x2 else (a + c) // 2)
    sy = (b + d) // 2 if side else (d if d <= y1 else b)
    tx = x1 if c <= x1 else (x2 if a >= x2 else (x1 + x2) // 2)
    ty = (y1 + y2) // 2 if side else (y1 if d <= y1 else y2)
    return (int(sx), int(sy)), (int(tx), int(ty))


def _crosses(seg, rect) -> bool:
    if seg is None:
        return False
    a, b, c, d = rect
    ok, _, _ = cv2.clipLine((int(a), int(b), int(c - a), int(d - b)), seg[0], seg[1])
    return bool(ok)


def _place_label(img, text, box, colour, scale, occupied: list, first=None,
                 text_colour=(255, 255, 255), drawn: dict | None = None) -> None:
    """
    Put a label in the nearest spot that covers nothing.

    Ranked by, in order: how much it covers (words, boxes, other labels); how
    many other labels its leader line would cut through, or how many existing
    leader lines it would sit on; the caller's preferred spots; and distance
    — vertical distance triple, because a label one row down sits beside the
    NEXT row's value and reads as that value's label. A label away from its
    box gets a leader line, so it can never be read against the wrong box.

    `drawn` collects the labels and leader lines placed so far, so later
    labels steer around them.
    """
    drawn = drawn if drawn is not None else {"labels": [], "leaders": []}
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, _thick(scale))
    pad = max(3, int(round(4 * scale)))
    w, h = tw + 2 * pad, th + 2 * pad + 1
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    cy = (y1 + y2) // 2
    rows = (cy - h // 2, y1 - 4 - h, y2 + 4, y1 - 8 - 2 * h, y2 + 8 + h)
    preferred = [(fx - (w if fx < 0 else 0), fy) for fx, fy in (first or [])] + \
        [(x1 - 6 - w, cy - h // 2)]
    best, best_key = None, None
    for i, (cx, ty) in enumerate(preferred + [(x, ty) for ty in rows
                                              for x in range(0, max(W - w, 1), 8)]):
        cx = max(0, min(cx, W - w))
        ty = max(0, min(ty, H - h))
        rect = (cx, ty, cx + w, ty + h)
        band = [o for o in occupied if not (o[3] <= ty or o[1] >= ty + h)]
        cost = _covered(rect, band)
        if best_key is not None and cost > best_key[0]:
            continue
        seg = _leader(rect, box, cy)
        crossings = sum(_crosses(seg, r) for r in drawn["labels"]) + \
            sum(_crosses(l, rect) for l in drawn["leaders"])
        dist = max(x1 - rect[2], rect[0] - x2, 0) + 3 * max(y1 - rect[3], rect[1] - y2, 0, abs(
            (rect[1] + rect[3]) // 2 - cy) - h)
        key = (cost, crossings, 0 if i < len(preferred) else 1, dist)
        if best_key is None or key < best_key:
            best, best_key = rect, key
        if cost == 0 and crossings == 0 and i < len(preferred):
            break                                  # a preferred spot is free: take it
    a, b, c, d = best
    seg = _leader(best, box, cy)
    if seg is not None:
        cv2.line(img, seg[0], seg[1], colour, _thick(scale), cv2.LINE_AA)
        drawn["leaders"].append(seg)
    cv2.rectangle(img, (a, b), (c, d), colour, -1)
    cv2.putText(img, text, (a + pad, d - pad - 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                text_colour, _thick(scale), cv2.LINE_AA)
    occupied.append(best)
    drawn["labels"].append(best)


def _tag(img, text, x, y, colour, scale):
    """Small tag above a part box."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, _thick(scale))
    y = max(th + 2, y)
    x = max(0, min(x, img.shape[1] - tw - 5))
    cv2.rectangle(img, (x, y - th - 3), (x + tw + 4, y), colour, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), _thick(scale), cv2.LINE_AA)


def plan(result, payload: dict) -> dict:
    """
    Decide where every extracted value sits on the page — without drawing.

    Returns
        items     [{"item": dict, "parts": {...boxes...}}]  one per line item
        unparsed  [line index]                              lines no item claimed
        fields    {key: box}                                header / summary values
        entries   [(key, shown value, field dict)]          everything considered
        same      [(key, owner)]   equal to a value already boxed by `owner`
        not_read  [(key, field)]   calculated or assumed — no printed source
        missing   [key]            read from the page, yet not found on it

    Kept separate from draw() so the placement can be asserted in tests: a
    misplaced box is a wrong claim about where a value came from, and that is
    worth catching without anyone having to look at a picture.
    """
    regions = payload.get("regions") or {}
    item_lines = regions.get("item_lines") or []
    taken: set = set()
    item_used: set = set()

    # ── line items ──────────────────────────────────────────────────────────
    items_out = []
    for item, ids in zip(payload.get("items", []), item_lines):
        if not ids:
            continue
        parts = _item_parts(result, item, ids)
        for name in ("qty", "price", "amount", "discount", "barcode"):
            for b in parts[name]:
                taken.add(b)
                item_used.add(b)
        items_out.append({"item": item, "parts": parts})

    # Photographed pages give word boxes taller than the row pitch, so the
    # frames of neighbouring items overlap. Split them at the midpoint: two
    # frames that cross each other read as one item.
    for a, b in zip(items_out, items_out[1:]):
        oa, ob = a["parts"]["outer"], b["parts"]["outer"]
        if oa and ob and oa[3] > ob[1] and oa[1] < ob[1] and min(oa[2], ob[2]) > max(oa[0], ob[0]):
            # Midway between the TEXT of the two rows (box centres), not
            # between the padded detector boxes, which overlap each other.
            low_a = max(((bx[1] + bx[3]) / 2 for n_, bs in a["parts"].items() if n_ != "outer" for bx in bs),
                        default=(oa[1] + oa[3]) / 2)
            top_b = min(((bx[1] + bx[3]) / 2 for n_, bs in b["parts"].items() if n_ != "outer" for bx in bs),
                        default=(ob[1] + ob[3]) / 2)
            mid = int((low_a + top_b) / 2) if top_b > low_a else (oa[3] + ob[1]) // 2
            a["parts"]["outer"] = (oa[0], oa[1], oa[2], mid - 1)
            b["parts"]["outer"] = (ob[0], mid + 1, ob[2], ob[3])

    # ── header / summary fields ─────────────────────────────────────────────
    # Two passes. In the first, a field may only take a box on a line carrying
    # its own label ("Rounding Adj." for rounding, "SST" for tax); in the second,
    # fields still unplaced may take any occurrence of their value. Without the
    # split, field ORDER decides who wins a shared value: on a receipt that
    # prints no tax line, total_tax_amount (0.00, derived) found no tax label,
    # fell back to the first 0.00 on the page — beside "Rounding Adj." — and
    # took rounding's box away from it.
    #
    # A DERIVED or DEFAULTED value never gets the second pass: it was computed,
    # not read, so it has no pixels of its own.
    fields = payload.get("fields", {})
    summary = payload.get("summary") or {}
    entries: list[tuple[str, str, dict]] = []
    for k, f in fields.items():
        if f.get("value") in (None, ""):
            continue
        if k in COLOURS or k in CODE_FIELD_COLOURS:
            entries.append((k, str(f["value"]), f))
    for k in SUMMARY_EXTRAS:
        v = summary.get(k)
        if v is None or (k == "change_amount" and v == 0 and summary.get("paid_amount") is None):
            continue
        shown = str(int(v)) if k == "item_count" else f"{v:.2f}"
        entries.append((k, shown, {"value": shown, "confidence": 90, "source": "printed"}))

    # Narrow labels claim first: "Gross Total" also contains the word "total",
    # so the subtotal (whose label is specific) takes it before the amount
    # payable (whose label is the generic one) goes looking.
    PRIORITY = ("subtotal", "total_tax_amount", "rounding_amount", "total_payable",
                "total_including_tax", "total_excluding_tax")
    entries.sort(key=lambda e: PRIORITY.index(e[0]) if e[0] in PRIORITY else -1)

    placed: dict[str, tuple] = {}
    placed_values: set = set()
    # A total is never read from inside a line item: "DISC 50% @ 119.50" carries
    # the receipt's total as a discount base, and is not where the total is.
    item_line_ids = {i for ids in item_lines for i in ids}
    extra: dict[str, list] = {}
    # An address runs over several lines: box each of its parts, in order,
    # each on the same line as the part before it or within the next 3.
    for key, value, f in entries:
        if key.endswith("_address"):
            boxes = _locate_block(result, value, taken | item_used)
            if boxes:
                placed[key], extra[key] = boxes[0], boxes[1:]
                placed_values.add(value)
                taken.update(boxes)
    for strict in (True, False):
        for key, value, f in entries:
            if key in placed:
                continue
            if key == "currency":
                box = _locate_currency(result, value)
            elif key == "payment_mode":
                box = _locate_payment(result, value)
            elif key == "tax_type_code":
                box = _locate_tax_label(result, payload) if f.get("source") not in _NOT_READ else None
            elif key == "tax_rate":
                box = _locate_rate(result, value)
            elif key in SUMMARY_EXTRAS:
                box = _locate_hinted(result, value, SUMMARY_EXTRAS[key][1], taken | item_used,
                                     skip=item_line_ids, reverse=key in BOTTOM_UP)
            else:
                if not strict and f.get("source") in _NOT_READ:
                    continue
                # The fallback exists for values shown nowhere else. If another
                # field already boxed this number, saying "same value as" in the
                # footer is honest; boxing a second copy of it is not.
                if not strict and value in placed_values:
                    continue
                box = locate_field(result, value,
                                   prefer_top=key in ("supplier_name", "buyer_name"),
                                   key=key, taken=taken | item_used,
                                   allow_fallback=not strict or key not in LINE_HINTS,
                                   skip=item_line_ids)
            if box:
                if key == "issue_time":
                    box = _with_meridiem(result, box)
                placed[key] = box
                placed_values.add(value)
                if key not in CODE_FIELD_COLOURS:
                    taken.add(box)

    # A discount or charge summed from several printed lines (two vouchers and
    # some coins make 204.19, printed nowhere) is boxed on EVERY line it came
    # from, so the reviewer can check the sum instead of being told "not found".
    entry_keys = {k for k, _, _ in entries}
    for key, parts_key in (("discount_amount", "discount_parts"), ("charge_amount", "charge_parts")):
        parts = summary.get(parts_key) or []
        if key in placed or key not in entry_keys or len(parts) < 2:
            continue
        boxes = []
        for amt in parts:
            b = _locate_hinted(result, f"{amt:.2f}", LINE_HINTS[key], taken | item_used, skip=item_line_ids)
            if b is None:
                b = _locate_hinted(result, f"{amt:.2f}", r".", taken | item_used, skip=item_line_ids,
                                   reverse=True)
            if b is None:
                boxes = []
                break
            boxes.append(b)
            taken.add(b)
        if boxes:
            placed[key], extra[key] = boxes[0], boxes[1:]

    value_owner = {v: k for k, v, f in entries if k in placed}
    same, not_read, missing = [], [], []
    for k, v, f in entries:
        if k in placed:
            continue
        if f.get("source") in _NOT_READ:
            not_read.append((k, f))
        elif v in value_owner:
            same.append((k, value_owner[v]))
        else:
            missing.append(k)
    return {"items": items_out, "unparsed": list(regions.get("unparsed_lines") or []),
            "fields": placed, "extra": extra, "entries": entries,
            "same": same, "not_read": not_read, "missing": missing}


def draw(image: np.ndarray, result, payload: dict, low_confidence: float = 75.0) -> np.ndarray:
    """Return a BGR copy of `image` with every extracted value boxed."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    # Labels grow with the page: a fixed 0.5 font is legible on an 800 px
    # thermal receipt and a speck on a 2,300 px photographed A4 page.
    small = max(0.38, min(1.0, canvas.shape[1] / 2200))
    pl = plan(result, payload)

    # Faint box per OCR word: shows the detector's coverage, so a value that
    # was never read is visibly different from one that was read and ignored.
    for w in result.words:
        cv2.rectangle(canvas, (w.x, w.y), (w.right, w.bottom), WORD_COLOUR, 1)

    # Everything a label must not cover: the words, every field box, every
    # item part.
    occupied = [(w.x - 1, w.y - 1, w.right + 1, w.bottom + 1) for w in result.words]
    occupied += [(b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3) for b in pl["fields"].values()]
    occupied += [(b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3) for bs in pl["extra"].values() for b in bs]
    labels_drawn = {"labels": [], "leaders": []}       # shared, so labels steer around each other
    for it in pl["items"]:
        for name, boxes in it["parts"].items():
            if name != "outer":
                occupied += [(b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3) for b in boxes]
    tags: list[tuple] = []

    for n, it in enumerate(pl["items"]):
        item, parts = it["item"], it["parts"]
        shade = ITEM_SHADES[n % 2]
        x1, y1, x2, y2 = parts["outer"]
        if item.get("confidence", 100) < low_confidence:
            _dashed_rect(canvas, (x1, y1), (x2, y2), shade, 2)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), shade, 2)
        for b in parts["desc"]:
            cv2.rectangle(canvas, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), shade, 1)
        for b in parts["discount_label"]:
            cv2.rectangle(canvas, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), PART_COLOURS["discount"], 1)
        for name in ("barcode", "qty", "price", "amount", "discount"):
            colour = PART_COLOURS[name]
            for b in parts[name]:
                if name == "barcode":
                    _dashed_rect(canvas, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), colour, 1, 6)
                else:
                    cv2.rectangle(canvas, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), colour, 2)
        code = item.get("classification_code")
        tag = f"#{item.get('line_number', n + 1)}" + (f" {code}" if code else "") + \
              f" {item.get('confidence', 0):.0f}%"
        tags.append((tag, (x1, y1, x2, y2), shade))

    # Item tags after every item is drawn: beside the item's box (right, then
    # left), never over a value — a tag on a ledger used to hide the posting
    # date of the row above it.
    for tag, (x1, y1, x2, y2), shade in tags:
        _place_label(canvas, tag, (x1, y1, x2, y2), shade, small, occupied,
                     first=[(x2 + 6, y1 + 2), (-(x1 - 6), y1 + 2)], drawn=labels_drawn)

    for i in pl["unparsed"]:
        if 0 <= i < len(result.lines) and result.lines[i].words:
            ln = result.lines[i]
            _dashed_rect(canvas, (ln.left - 4, int(ln.top) - 4), (ln.right + 4, int(ln.bottom) + 4),
                         UNPARSED_COLOUR, 2, 8)
            _tag(canvas, "unparsed", ln.left - 4, int(ln.top) - 4, UNPARSED_COLOUR, small)

    drawn: list[str] = []
    for key, value, f in pl["entries"]:
        box = pl["fields"].get(key)
        if not box:
            continue
        x1, y1, x2, y2 = box
        colour = (COLOURS.get(key) or CODE_FIELD_COLOURS.get(key)
                  or SUMMARY_EXTRAS.get(key, (DEFAULT_COLOUR,))[0])
        conf = f.get("confidence", 0)
        pad = 3
        if conf < low_confidence:
            _dashed_rect(canvas, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), colour)
        else:
            cv2.rectangle(canvas, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), colour, 2)
        parts = pl["extra"].get(key, [])
        for bx in parts:                     # the other printed lines of a summed value
            cv2.rectangle(canvas, (bx[0] - pad, bx[1] - pad), (bx[2] + pad, bx[3] + pad), colour, 2)
        shown = f"{value} {PAYMENT_LABELS.get(value, '')}".strip() if key == "payment_mode" else ""
        if parts:
            shown = f"= {value} from {len(parts) + 1} lines"
        label = f"{key}{' ' + shown if shown else ''} {conf:.0f}%"
        _place_label(canvas, label, (x1 - pad, y1 - pad, x2 + pad, y2 + pad), colour,
                     max(0.38, small + 0.04), occupied, drawn=labels_drawn)
        drawn.append(key)

    return _with_legend(canvas, pl["entries"], drawn, pl["not_read"], pl["missing"],
                        bool(pl["items"]), pl["same"])


def _flow(strip, items, x0, y, max_w, scale, k=1.0):
    """Lay out (colour, text, dashed) swatches left to right, wrapping."""
    x = x0
    sw, gap, step = int(16 * k), int(22 * k), int(24 * k)
    for colour, text, dashed in items:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, _thick(scale))
        need = gap + tw + int(18 * k)
        if x + need > max_w and x > x0:
            x, y = x0, y + step
        if dashed:
            _dashed_rect(strip, (x, y - int(11 * k)), (x + sw, y + int(3 * k)), colour, 2, 4)
        else:
            cv2.rectangle(strip, (x, y - int(11 * k)), (x + sw, y + int(3 * k)), colour, -1)
        cv2.putText(strip, text, (x + gap, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (40, 40, 40), _thick(scale), cv2.LINE_AA)
        x += need
    return y


def _wrap_text(strip, text, x, y, max_w, scale, colour, k=1.0):
    words, line = text.split(), ""
    t = _thick(scale)
    for word in words:
        trial = (line + " " + word).strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, t)[0][0] > max_w - x and line:
            cv2.putText(strip, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, t, cv2.LINE_AA)
            line, y = word, y + int(20 * k)
        else:
            line = trial
    if line:
        cv2.putText(strip, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, t, cv2.LINE_AA)
    return y


def _with_legend(canvas, entries, drawn, not_read, missing, has_items, same=()) -> np.ndarray:
    """Strip along the bottom: what every colour means, and what has no box."""
    h, w = canvas.shape[:2]
    k = max(1.0, w / 1100)                 # the legend grows with the page, like the labels
    scale = 0.45 * k
    t = _thick(scale)
    m = int(12 * k)
    strip = np.full((int(900 * k), w, 3), 250, dtype=np.uint8)
    y = int(22 * k)
    cv2.putText(strip, "Solid = confident   Dashed = please check   Grey = OCR word",
                (m, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (60, 60, 60), t, cv2.LINE_AA)

    by_key = {key: v for key, v, _ in entries}
    field_items = []
    for key in drawn:
        colour = (COLOURS.get(key) or CODE_FIELD_COLOURS.get(key)
                  or SUMMARY_EXTRAS.get(key, (DEFAULT_COLOUR,))[0])
        v = str(by_key.get(key, ""))
        if key == "payment_mode":
            v = f"{v} {PAYMENT_LABELS.get(v, '')}".strip()
        if len(v) > 48:                    # a full supplier name, not "HYATT REGENCY KUANTAN RESO"
            v = v[:46] + ".."
        field_items.append((colour, f"{key}: {v}", False))
    y = _flow(strip, field_items, m, y + int(26 * k), w - m, scale, k)

    if has_items:
        y += int(30 * k)
        cv2.putText(strip, "Line items:", (m, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (40, 40, 40), t, cv2.LINE_AA)
        y = _flow(strip, [(ITEM_SHADES[0], "item / description", False),
                          (PART_COLOURS["qty"], "qty", False),
                          (PART_COLOURS["price"], "unit price", False),
                          (PART_COLOURS["amount"], "amount", False),
                          (PART_COLOURS["discount"], "discount", False),
                          (PART_COLOURS["barcode"], "barcode", True),
                          (UNPARSED_COLOUR, "unparsed line", True)],
                      m, y + int(24 * k), w - m, scale, k)

    if same:
        y += int(30 * k)
        y = _wrap_text(strip, "Same printed value as another field: " + ", ".join(
            f"{key} = {owner}" for key, owner in same), m, y, w - m, scale, (90, 90, 90), k)
    if not_read:
        y += int((24 if same else 30) * k)
        txt = "Calculated or assumed, no printed source: " + ", ".join(
            f"{key} ({'assumed' if f.get('source') == 'default' else 'calculated'})" for key, f in not_read)
        y = _wrap_text(strip, txt, m, y, w - m, scale, (0, 90, 180), k)
    if missing:
        y += int(24 * k)
        y = _wrap_text(strip, "Read but not found on the page: " + ", ".join(missing),
                       m, y, w - m, scale, (40, 40, 200), k)
    return np.vstack([canvas, strip[:y + int(18 * k)]])


def make_annotated_overlay(raw_bytes: bytes, profile: str = "rapid",
                           engine: str | None = None) -> bytes:
    """
    PNG bytes of the preprocessed page with every extracted value boxed.

    Runs the SAME preprocess -> OCR -> extract path as /extract, so the picture
    can never disagree with the JSON the caller got.
    """
    from .extract import extract_all, prepare_result
    from .ocr import run_ocr
    from .preprocess import preprocess

    image, _diag = preprocess(raw_bytes, profile=profile)
    # prepare_result first, then extract on THAT result: the line indices in
    # payload["regions"] must address the same list of lines the boxes come
    # from, and the column re-grouping rewrites that list.
    result = prepare_result(run_ocr(image, engine=engine))
    payload = extract_all(result, already_prepared=True)
    try:
        from .classify import get_model
        model = get_model()
        supplier = (payload["fields"].get("supplier_name") or {}).get("value")
        for it in payload["items"]:
            pred = model.predict(it["description"], supplier_name=supplier,
                                 context=payload.get("context"))
            it["classification_code"] = pred.get("code")
    except Exception:                                          # pragma: no cover
        pass                       # the overlay is still useful without codes
    canvas = draw(image, result, payload)

    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:                                              # pragma: no cover
        raise RuntimeError("Failed to encode annotated overlay")
    return encoded.tobytes()
