"""
Stage 4b — line-item table, bill summary and arithmetic reconciliation.

Why a rewrite: the old parser matched whole OCR *lines* against a handful of
row-shaped regexes.  Anything the regexes did not anticipate (a per-item
"Saving (6.99)" row, a bill-level "Discount 10%", a "SST 6%" row inside the
table, a tax-code flag "S"/"Z" after the amount, price-before-qty layouts)
either produced a wrong item or dropped it.  This module instead reasons
about TOKENS WITH X-COORDINATES:

  1. classify every token (money / percent / barcode / qty / index / text),
  2. find the item region (header row .. first summary row),
  3. learn where the AMOUNT column is from the data itself (the rightmost
     money tokens cluster),
  4. walk rows with a small state machine that distinguishes
        ITEM rows, wrapped DESCRIPTION rows, numbers-only DATA rows and
        MODIFIER rows (discount / tax / free-of-charge) that attach to the
        item directly above them,
  5. parse the summary block (subtotal, bill discount, service charge, one
     or more tax lines, rounding, total, payment, change),
  6. reconcile everything arithmetically, choosing between the two legal
     readings of a discounted line (printed amount is NET vs GROSS) by
     whichever makes the receipt add up, and allocate bill-level tax to
     lines the way the LHDN UBL schema needs it (tax per line).

Every LineItem carries the fields LHDN's line-level schema asks for:
subtotal (qty*price, before discount), discount amount/rate, charge amount,
total_excluding_tax (net), tax type / rate / amount, total_including_tax.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

from . import emphasis as _emph
from .currency import PREFIX_RE as _CUR, PREFIXES as _CUR_FORMS
from .ocr import Line, OcrResult, Word

# ── Token patterns ───────────────────────────────────────────────────────────
_MONEY_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}"
RE_MONEY_TOKEN = re.compile(
    r"^(?P<open>\()?(?P<neg>-)?" + _CUR + r"?\.?\s*(?P<num>" + _MONEY_CORE + r")(?P<neg2>-)?(?P<close>\))?(?P<flag>[A-Z]{1,3})?$",
    re.I)
# "$80", "€1,250", "¥3000": a whole amount with no cents. Only with a currency
# sign in front (any in currency.py) — a bare "80" could be a quantity, a code
# or a page number.
RE_MONEY_WHOLE = re.compile(
    r"^(?P<open>\()?(?P<neg>-)?" + _CUR + r"\.?\s?(?P<num>\d{1,3}(?:,\d{3})+|\d{1,7})(?P<close>\))?$", re.I)
# "189,00" — a decimal point misread as a comma
RE_MONEY_COMMA = re.compile(r"^\(?-?(?:RM)?(\d{1,3}(?:\.\d{3})*),(\d{2})\)?$", re.I)
RE_PERCENT = re.compile(r"^\(?(\d{1,2}(?:\.\d{1,2})?)%\)?$")          # "6%" or "(6%)"
RE_BARCODE = re.compile(r"^\d{8,14}$")
RE_INT = re.compile(r"^\d{1,3}$")
RE_QTY_DEC = re.compile(r"^\d{1,3}\.\d{1,3}$")           # 1.000 / 2.5 (weights)
RE_QTY_X = re.compile(r"^(?:x|X)?(\d{1,3}(?:\.\d{1,3})?)(?:x|X|@)?$")
RE_INDEX = re.compile(r"^\d{1,2}[.):]?$")
RE_TAXFLAG = re.compile(r"^(SR|ZRL|ZR|ES|OS|TX|S|Z|E|T|N|A|B|C)$")
RE_UOM = re.compile(r"^(?:\d+(?:\.\d+)?)?(ml|l|g|kg|mg|pcs|pc|pkt|pack|unit|units|nos|ea|box|btl|ctn|set|pair|hr|hrs|kwh|m|cm|mm)$", re.I)

RE_ALPHA = re.compile(r"[A-Za-z]{2,}")

HEADER_WORDS = {"description", "desc", "item", "items", "perihal", "butiran", "barang", "product", "particulars",
                "qty", "quantity", "kuantiti", "kty", "unit", "price", "harga", "amount", "amt", "jumlah",
                "total", "rm", "disc", "discount", "tax", "sst", "code", "no",
                # ledger / folio headers, and the Malay half of a bilingual one
                "date", "tarikh", "deskripsi", "reference", "rujukan", "debit", "credit", "kredit",
                "charges", "caj", "payment", "bayaran"}

# ── Keyword families (bilingual; matched on a normalised lowercase string) ──
KW = {
    "subtotal": ["subtotal", "sub total", "sub-total", "sub tot", "jumlah kecil", "sub jumlah", "gross total",
                 "total before", "amount before", "total excl", "jumlah sebelum", "total sales", "sales total",
                 "total amount excl", "net sales"],
    "discount": ["discount", "disc", "diskaun", "less", "rebate", "saving", "savings", "promo", "promotion",
                 "coupon", "voucher", "markdown", "offer", "potongan", "member disc", "you save", "you saved",
                 "jimat", "penjimatan", "coins", "coin", "redeemed", "redeem", "cashback", "cash back"],
    "charge": ["service charge", "svc charge", "svc chg", "service chg", "s/c", "s.c.", "caj perkhidmatan",
               "delivery charge", "delivery fee", "packaging", "surcharge", "handling", "caj penghantaran",
               "processing fee", "admin fee", "sustainability charge", "sustainability charges",
               "green fee", "heritage fee", "resort fee", "facility charge", "caj kemudahan",
               # e-commerce: "Shipping Fee 4.90", "Postage", "Delivery 5.00"
               "shipping fee", "shipping", "postage", "delivery", "courier", "freight", "caj pos"],
    "tax": ["sst", "gst", "service tax", "sales tax", "tourism tax", "cukai", "tax", "vat", "svc tax",
            "s.tax", "sv tax", "levy"],
    "rounding": ["rounding", "round adj", "round", "pembundaran", "adj", "adjustment", "rnd"],
    "total": ["nett total", "net total", "grand total", "total payable", "total amount", "amount due",
              "amount payable", "jumlah besar", "jumlah perlu dibayar", "jumlah bayaran", "total due",
              "balance due", "total incl", "total inclusive", "total (incl", "total rm", "total:", "total",
              "jumlah", "net payable", "nett payable", "total bill", "bill total", "amt due", "amount payable"],
    "payment": ["cash", "tunai", "card", "kad", "credit", "debit", "visa", "master", "mastercard", "amex",
                "tng", "touch n go", "touch 'n go", "grabpay", "grab pay", "boost", "shopeepay", "e-wallet",
                "ewallet", "duitnow", "qr", "fpx", "online", "tendered", "paid", "payment", "bayaran",
                "received", "diterima", "cheque", "cek", "transfer", "wallet", "prepaid", "deposit"],
    "change": ["change", "baki", "balance", "refund", "wang baki"],
    "count": ["total item", "total items", "total qty", "no of item", "item count", "bilangan", "qty:", "items:",
              "total quantity", "no. of items", "number of items"],
    "foc": ["foc", "free", "percuma", "complimentary", "f.o.c"],
    "words": ["ringgit malaysia", "amount in words", "jumlah dalam perkataan", "malaysian ringgit", "ringgit only"],
    "inclusive": ["inclusive", "incl.", "incl of", "includes", "included", "termasuk", "inc. sst", "inc sst",
                  "incl sst", "incl gst", "price include"],
}

TAX_TYPE_BY_KEYWORD = [
    ("01", ["sales tax", "cukai jualan", "s.tax", "sales"]),
    ("02", ["service tax", "cukai perkhidmatan", "svc tax", "sv tax", "service"]),
    ("03", ["tourism tax", "cukai pelancongan", "ttx"]),
    ("04", ["high value", "hvgt"]),
    ("05", ["sales tax on low value", "lvg"]),
]

# "j[l1i]n": OCR reads the "l" of "Jln" as I or 1 ("12 JIn Contoh Off JIn Mawar").
_ADDRESS_KW = re.compile(r"\bjalan\b|\bj[l1i]n\b|\blorong\b|\btaman\b|\bpersiaran\b|\blebuh\b|\bkampung\b|\bkg\b|"
                         r"\bwisma\b|\bmenara\b|\bblok\b|\bblock\b|\bbandar\b|\bseksyen\b|\bkuala lumpur\b|"
                         r"\bselangor\b|\bjohor\b|\bpenang\b|\bpulau pinang\b|\bsabah\b|\bsarawak\b|\bmelaka\b|"
                         r"\bperak\b|\bkedah\b|\bpahang\b|\bnegeri sembilan\b|\bterengganu\b|\bkelantan\b|\bperlis\b", re.I)


class _AddressMatcher:
    """An address line has a street/state keyword AND a number or commas;
    a dish called "Nasi Goreng Kampung" has the keyword only."""
    def search(self, text: str):
        if _ADDRESS_KW.search(text) and (re.search(r"\d", text) or "," in text):
            return True
        if len(re.findall(",", text)) >= 2:
            return True
        return None


ADDRESS_LIKE = _AddressMatcher()
NON_ITEM = [
    re.compile(r"\bpage\s+\d+\s+of\s+\d+\b", re.I),
    re.compile(r"@[\w.-]+\.\w+|https?://|www\.", re.I),
    re.compile(r"\btel\b|\bphone\b|\bfax\b|\bwhatsapp\b|\bemail\b", re.I),
    re.compile(r"\btid\b\s*:|\bapproval\s*code\b|\bmid\b\s*:|\bref\s*no\b|\btrace\b", re.I),
    re.compile(r"\bcustomer\s*id\b|\bpoint\s*(opening|collection|redemption|balance)\b|\bmember\b", re.I),
    re.compile(r"\bentitlement\b|\bstamps?\s*(earned|collected)\b|\bloyalty\s*point", re.I),
    re.compile(r"\bcashier\b|\bcounter\b|\bterminal\b|\bpos\s*id\b|\btable\b\s*(no|:)", re.I),
    re.compile(r"\b(?:date|tarikh|time|masa)\b\s*:?\s*\d", re.I),
    re.compile(r"\b(?:invoice|inv|receipt|resit|bill|doc)\b\s*(?:no|number|#)", re.I),
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%()./:'&\- ]", " ", s.lower())).strip()


def _has_kw(text: str, family: str) -> bool:
    t = " " + _norm(text) + " "
    for k in KW[family]:
        if k in t:
            # Word-boundary guard for very short keys ("disc", "less", "adj", "round", "tax").
            if len(k) <= 5 and not re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", t):
                continue
            return True
    return False


# ── Token typing ─────────────────────────────────────────────────────────────
@dataclass
class Tok:
    word: Word
    kind: str               # money | percent | barcode | int | qtydec | taxflag | text | index | uom
    value: float | None = None
    negative: bool = False
    flag: str | None = None

    @property
    def text(self) -> str:
        return self.word.text

    @property
    def x(self) -> int:
        return self.word.x

    @property
    def right(self) -> int:
        return self.word.right


def money_value(text: str) -> tuple[float, bool, str | None] | None:
    """Parse a single money token -> (abs_value, is_negative, trailing_flag)."""
    t = text.strip()
    m = RE_MONEY_TOKEN.match(t)
    if m:
        val = float(m.group("num").replace(",", ""))
        neg = bool(m.group("neg") or m.group("neg2") or (m.group("open") and m.group("close")))
        return val, neg, (m.group("flag") or None)
    m = RE_MONEY_WHOLE.match(t)
    if m:
        neg = bool(m.group("neg") or (m.group("open") and m.group("close")))
        return float(m.group("num").replace(",", "")), neg, None
    m = RE_MONEY_COMMA.match(t)
    if m:
        val = float(m.group(1).replace(".", "") + "." + m.group(2))
        neg = t.startswith("(") or t.startswith("-")
        return val, neg, None
    return None


def type_token(w: Word, prev: Tok | None) -> Tok:
    t = w.text.strip()
    mv = money_value(t)
    if mv:
        val, neg, flag = mv
        return Tok(w, "money", val, neg, flag)
    if t in ("-", "(", ")"):                 # detached sign/parenthesis → merge into neighbour
        return Tok(w, "sign", None, t == "-")
    if t.lower() in ("x", "@", "*", "at"):   # "2 x 8.50" / "3.50 @ 2" connectors
        return Tok(w, "op")
    m = RE_PERCENT.match(t)
    if m:
        return Tok(w, "percent", float(m.group(1)))
    if RE_BARCODE.match(t):
        return Tok(w, "barcode")
    if RE_TAXFLAG.match(t):
        return Tok(w, "taxflag", flag=t.upper())
    if RE_UOM.match(t):
        return Tok(w, "uom")
    if RE_INT.match(t):
        return Tok(w, "int", float(t))
    if RE_QTY_DEC.match(t):
        return Tok(w, "qtydec", float(t))
    m = RE_QTY_X.match(t)
    if m and (t[0] in "xX@" or t[-1] in "xX@"):
        return Tok(w, "int", float(m.group(1)))
    if RE_INDEX.match(t):
        return Tok(w, "index", float(re.sub(r"\D", "", t)))
    return Tok(w, "text")


RE_CODE_GLUED = re.compile(r"^(\d{4,14})([A-Za-z/][A-Za-z/&'.-]*)$")   # "1004565L/BOY"


def _split_glued_code(words: list[Word]) -> list[Word]:
    """POS receipts print a product code glued to the name: "1004565L/BOY"."""
    if not words:
        return words
    w = words[0]
    m = RE_CODE_GLUED.match(w.text)
    if not m:
        return words
    code, rest = m.group(1), m.group(2)
    unit = w.w / max(len(w.text), 1)
    a = Word(code, w.conf, w.x, w.y, int(unit * len(code)), w.h, w.frag, w.weight)
    b = Word(rest, w.conf, w.x + int(unit * len(code)), w.y, max(int(unit * len(rest)), 1), w.h, w.frag, w.weight)
    return [a, b] + words[1:]


_MONTHS = r"jan|feb|mac|mar|apr|mei|may|jun|jul|ogo|aug|sep|sept|okt|oct|nov|dis|dec"
RE_MONTH = re.compile(rf"^({_MONTHS})\.?$", re.I)


def _mark_dates(toks: list[Tok]) -> list[Tok]:
    """
    Retype the numbers of a "25 Sep 26" / "3 Nov 2026" date into kind "date".

    A ledger row begins with its posting date, and its day-of-month is a bare
    integer sitting exactly where a quantity column would be — which is how
    every line of a hotel folio came back with `quantity: 26`, the day the
    stay ended.  Typing the date explicitly keeps it out of both the quantity
    candidates and the description.
    """
    out = list(toks)
    for i, t in enumerate(out):
        if not RE_MONTH.match(t.text):
            continue
        if i and out[i - 1].kind in ("int", "index", "qtydec") and (out[i - 1].value or 0) <= 31:
            out[i - 1] = Tok(out[i - 1].word, "date")
            out[i] = Tok(t.word, "date")
            if i + 1 < len(out) and out[i + 1].kind in ("int", "index") and (out[i + 1].value or 0) <= 2100:
                out[i + 1] = Tok(out[i + 1].word, "date")
    return out


def _signed_columns(region: list[Line], page_w: float) -> list[tuple[float, float]]:
    """
    Columns where the table prints whole amounts WITH a currency sign ("₹320",
    "$80"), as (left, right) edges. Only a column seen on at least two rows
    counts: one stray "$5" in a description is not a column.
    """
    seen: list[tuple[float, float]] = []
    for l in region:
        for w in l.words:
            if RE_MONEY_WHOLE.match(w.text.strip()):
                seen.append((w.x, w.right))
    tol = max(0.02 * page_w, 12)
    cols = []
    for a, b in seen:
        same = [s_ for s_ in seen if abs(s_[0] - a) < tol or abs(s_[1] - b) < tol]
        if len(same) >= 2 and not any(abs(c[0] - a) < tol or abs(c[1] - b) < tol for c in cols):
            cols.append((a, b))
    return cols


def _promote_bare(toks: list[Tok], cols: list[tuple[float, float]], page_w: float) -> list[Tok]:
    """
    OCR sometimes drops the currency sign on one row ("Denim Jacket 1 320 320"
    between "2 ₹80 ₹160" and "3 ₹50 ₹150"). A bare whole number standing in a
    column where the other rows print a signed amount is that amount.
    """
    if not cols:
        return toks
    tol = max(0.02 * page_w, 12)
    out = []
    for t in toks:
        if t.kind in ("int", "text", "barcode") and re.fullmatch(r"\d{1,3}(?:,\d{3})+|\d{1,7}", t.text) \
                and any(abs(t.word.x - a) < tol or abs(t.word.right - b) < tol for a, b in cols):
            t = Tok(t.word, "money", float(t.text.replace(",", "")))
        out.append(t)
    return out


def tokenize(line: Line) -> list[Tok]:
    toks: list[Tok] = []
    prev = None
    words = _split_glued_code(line.words)
    for idx, w in enumerate(words):
        tk = type_token(w, prev)
        # A leading 4-7 digit number followed by text is a product code, not a
        # quantity ("88084 L/BOY B/WSH", "95448 WS BASKET").
        if idx == 0 and re.fullmatch(r"\d{4,7}", w.text) and len(words) > 1 \
                and not RE_MONEY_TOKEN.match(words[1].text):
            tk = Tok(w, "barcode")
        # "1.00 UNIT": a money-shaped number directly before a unit-of-measure
        # is a quantity.
        if tk.kind == "money" and idx + 1 < len(words) and RE_UOM.match(words[idx + 1].text) \
                and not RE_UOM.match(w.text):
            tk = Tok(w, "qtydec", tk.value)
        # Fold a detached "-" or "(" into the following money token, and a
        # detached ")" / "-" into the preceding one:  "( 6.99 )", "6.99 -".
        if tk.kind == "sign":
            if toks and toks[-1].kind == "money" and tk.text in (")", "-"):
                toks[-1].negative = True
                continue
            toks.append(tk)
            continue
        if tk.kind == "money" and toks and toks[-1].kind == "sign" and toks[-1].text in ("-", "("):
            tk.negative = True
            toks.pop()
        toks.append(tk)
        prev = tk
    return _mark_dates([t for t in toks if t.kind != "sign"])


def _text_of(toks: list[Tok]) -> str:
    return " ".join(t.text for t in toks if t.kind in ("text", "uom", "index", "int", "qtydec", "percent", "taxflag"))


def _desc_of(toks: list[Tok], keep_lead: bool = False) -> str:
    """Description = the text-ish tokens (keeps sizes like 50ML, drops money/barcode
    and a bare unit word that follows a quantity: "1.00 UNIT").

    keep_lead: the table has no No. column, so a leading number belongs to the
    name ("3 Tier Letter Tray") instead of being a row index."""
    parts = []
    if keep_lead and len(toks) > 1 and toks[0].kind in ("int", "index") and toks[1].kind == "text":
        parts.append(toks[0].text)
    for i, t in enumerate(toks):
        if t.kind == "uom" and not re.search(r"\d", t.text) and i > 0 and toks[i - 1].kind in ("int", "qtydec", "money"):
            continue
        if t.kind in ("text", "uom", "percent"):
            parts.append(t.text)
    return re.sub(r"\s{2,}", " ", " ".join(parts)).strip(" .:-|*#")


# ── Data model ───────────────────────────────────────────────────────────────
@dataclass
class LineItem:
    line_number: int
    description: str
    quantity: float
    unit_price: float
    subtotal: float                       # qty * unit_price (before discount)
    discount_amount: float = 0.0
    discount_rate: float | None = None
    charge_amount: float = 0.0
    total_excluding_tax: float = 0.0      # net of line discount, before tax
    tax_type_code: str = "06"             # LHDN TaxTypes: 01 sales, 02 service, 06 N/A, E exempt
    tax_rate: float | None = None
    tax_amount: float = 0.0
    total_including_tax: float = 0.0
    unit_code: str = "C62"
    barcode: str | None = None
    item_code: str | None = None          # the seller's own code (ITEM CODE / SKU column), kept out of the name
    printed_amount: float | None = None   # what the receipt showed in the amount column
    amount_is_net: bool | None = None
    confidence: float = 0.0
    flags: list[str] = field(default_factory=list)
    classification_code: str | None = None
    classification_confidence: float = 0.0
    classification_alternatives: list[dict] = field(default_factory=list)
    classification_source: str | None = None
    # Indices into OcrResult.lines this item was built from: its description
    # lines, its data row, and any modifier rows (discount, tax, charge) that
    # attached to it. Internal geometry for the overlay — not part of the API.
    source_lines: list[int] = field(default_factory=list)

    def dict(self) -> dict:
        d = asdict(self)
        d.pop("source_lines", None)
        return d


@dataclass
class TaxLine:
    type_code: str
    rate: float | None
    amount: float
    label: str
    # True when the tax is charged on a bill-level FEE, not on the goods:
    # "Shipping Fee SST 0.29", "Service tax on shipping fee (6%) 0.29".
    # Such tax is never spread over the item lines.
    on_charge: bool = False


@dataclass
class Summary:
    subtotal: float | None = None
    discount_amount: float = 0.0
    discount_rate: float | None = None
    charge_amount: float = 0.0
    charge_rate: float | None = None
    charge_label: str | None = None          # "Shipping Fee", "Service Charge 10%"
    # The printed amounts behind a summed discount or charge — "Shopee Voucher
    # -105.74", "Shop Voucher -97.90", "Coins -0.55" — so the overlay can box
    # each line that makes up 204.19, a number printed nowhere itself.
    discount_parts: list[float] = field(default_factory=list)
    charge_parts: list[float] = field(default_factory=list)
    tax_lines: list[TaxLine] = field(default_factory=list)
    total_tax_amount: float | None = None
    rounding_amount: float = 0.0
    total_excluding_tax: float | None = None
    total_including_tax: float | None = None
    total_payable: float | None = None
    paid_amount: float | None = None
    change_amount: float | None = None
    item_count: int | None = None
    tax_inclusive: bool = False
    sources: dict = field(default_factory=dict)   # field -> "printed" | "derived"
    confidence: dict = field(default_factory=dict)
    # How loudly the page printed the amount payable (emphasis.value_emphasis):
    # 1.0 = like every other amount, >= 1.15 = bold and/or larger.
    payable_emphasis: float | None = None

    def dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class Check:
    name: str
    ok: bool
    detail: str

    def dict(self) -> dict:
        return asdict(self)


# ── Region detection ─────────────────────────────────────────────────────────
def _is_header_row(line: Line) -> bool:
    # A bilingual header prints both languages in one cell ("DATE/TARIKH",
    # "DESCRIPTION/DESKRIPSI"), so each cell is scored on its parts.
    words = []
    for w in line.words:
        words.extend(p for p in (re.sub(r"[^a-z]", "", s) for s in w.text.lower().split("/")) if p)
    if not words:
        return False
    toks = tokenize(line)
    if any(t.kind in ("money", "date") for t in toks):
        # "Date / Tarikh   27 Sep 26" is a labelled value, not a table header:
        # two of its three words are header words, which used to be enough to
        # make it one — and then the item region began at the letterhead.
        return False
    hits = {w for w in words if w in HEADER_WORDS}
    # Three distinct column words: "Property SST No:" and "Invoice No. / No.
    # Invois" each score two and are labels, not headers — and taking the
    # first of them as the header started the item table at the letterhead.
    if len(hits) < 3:
        return False
    return len(hits) >= len(set(words)) * 0.5


def _is_summary_start(line: Line, toks: list[Tok]) -> bool:
    t = line.text
    has_money = any(k.kind == "money" for k in toks)
    if _has_kw(t, "count") or _has_kw(t, "words"):
        return True
    if (_has_kw(t, "subtotal") or _has_kw(t, "total")) and (has_money or len(toks) <= 4):
        # "Total" inside a product name ("TOTAL CARE SHAMPOO 400ML  1  18.90  18.90")
        # is guarded three ways: the label must START the row, a summary row
        # carries at most ONE money value, and it has no quantity column.
        n = _norm(t)
        has_qty = any(k.kind in ("int", "qtydec", "barcode") for k in toks)
        if has_qty and has_money:
            return False
        if any(n.startswith(k.split()[0]) for k in KW["subtotal"] + KW["total"]) or n.startswith("gross"):
            return True
        # Two-column layouts glue a note onto the totals row ("Notes : Total
        # Amount Due 255.00 …"): accept when the text before the first money
        # is short and ends with the total label.
        text_part = " ".join(k.text for k in toks if k.kind not in ("money",))
        return len(text_part.split()) <= 6 and bool(re.search(r"\b(total|jumlah|amount due|amount payable)\b", _norm(text_part)))
    return False


def _looks_like_item_start(toks: list[Tok]) -> bool:
    """A row with a description and a money value in it, or 'N <text>'."""
    has_text = any(k.kind == "text" for k in toks)
    has_money = any(k.kind == "money" for k in toks)
    if has_text and has_money:
        return True
    if has_money and any(k.kind in ("int", "qtydec", "op", "barcode") for k in toks):
        return True          # numbers-only data row ("2 x 8.50  17.00")
    if toks and toks[0].kind in ("index", "int") and has_text and len(toks) >= 2:
        return True
    return False


def find_regions(result: OcrResult, summary_labels: set[str] | None = None) -> tuple[int, int]:
    """Return (first_item_line_idx, summary_start_idx) as indices into result.lines.

    summary_labels: bill labels learned from corrections ("amount settled"); a
    row carrying one ends the item table even though no rule knows the words."""
    lines = result.lines
    header_idx = None
    for i, ln in enumerate(lines):
        if _is_header_row(ln):
            header_idx = i
            break

    start = header_idx + 1 if header_idx is not None else None
    if start is None:
        # No header: the first row that looks like an item and is not part of
        # the address/meta block (no address keywords, not a date/tel line).
        for i, ln in enumerate(lines):
            toks = tokenize(ln)
            if _looks_like_item_start(toks) and not ADDRESS_LIKE.search(ln.text) \
                    and not any(p.search(ln.text) for p in NON_ITEM) and not _is_summary_start(ln, toks):
                start = i
                break
    if start is None:
        return len(lines), len(lines)
    if header_idx is None and start > 0:
        # "Nasi Goreng" / "2 x 8.50  17.00": the numbers row was found first,
        # its description is the text-only row directly above it.
        prev = lines[start - 1]
        ptoks = tokenize(prev)
        first_has_text = any(k.kind == "text" for k in tokenize(lines[start]))
        if not first_has_text and ptoks and all(k.kind in ("text", "uom", "index", "int") for k in ptoks) \
                and not ADDRESS_LIKE.search(prev.text) and not any(p.search(prev.text) for p in NON_ITEM):
            start -= 1

    end = len(lines)
    for i in range(start, len(lines)):
        if _is_summary_start(lines[i], tokenize(lines[i])) or \
                (summary_labels and line_label(lines[i].text) in summary_labels):
            end = i
            break
    return start, end


# ── Header column map (formal invoices) ─────────────────────────────────────
COLUMN_LABELS = [
    # "credit" is listed first so a CREDIT/KREDIT column is never mistaken for
    # the amount column: on a hotel folio or any ledger-style invoice that
    # column holds payments and settlements, which are not line items.
    ("credit", r"\b(credit|kredit)\b"),
    ("price", r"\b(price|harga|rate|u/price|u\.price)\b"),
    ("qty", r"\b(qty|quantity|kuantiti|kty|unit|units)\b"),
    ("discount", r"\b(disc|discount|diskaun|less)\b"),
    ("subtotal", r"\b(sub ?total|subtotal|jumlah kecil)\b"),
    ("excl", r"\b(excl|exclude|excluding|before tax|net)\b"),
    ("tax", r"\b(tax|gst|sst|cukai|vat)\b"),
    ("amount", r"\b(incl|including|inclusive|amount|amt|total|jumlah|debit)\b"),
]


def _cluster_x(centres: list[float], tol: float) -> list[list[float]]:
    out: list[list[float]] = []
    for c in sorted(centres):
        if out and c - out[-1][-1] <= tol:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def learn_columns(region: list[Line], header: Line | None, page_w: int) -> dict[str, float] | None:
    """
    Learn the numeric columns of a multi-column invoice table from the DATA
    and assign their roles by ARITHMETIC, using header words only as a
    tie-break.  Header text is unreliable on photographed invoices: two-row
    headers ("Total Excl. / GST (RM)") get merged across columns by the
    detector, and one fragment can span two columns.  The numbers themselves
    cannot lie: the column whose values satisfy qty × value ≈ another column
    is the unit price; the column that added to another gives the rightmost
    column is the tax, and its partner is the amount excluding tax.
    """
    rows: list[list[Tok]] = []
    for l in region:
        toks = tokenize(l)
        moneys = [t for t in toks if t.kind == "money"]
        if len(moneys) < 2:
            continue
        first_text = next((i for i, t in enumerate(toks) if t.kind == "text"), None)
        nums = [t for i, t in enumerate(toks) if t.kind in ("money", "qtydec", "int")
                and (first_text is None or i > first_text)]
        if nums:
            rows.append(nums)
    if not rows:
        return None
    tol = 0.035 * page_w
    clusters = _cluster_x([(t.x + t.right) / 2.0 for r in rows for t in r], tol)
    centres = [sum(c) / len(c) for c in clusters]
    # value matrix: row -> cluster index -> Tok
    grid: list[dict[int, Tok]] = []
    for r in rows:
        d: dict[int, Tok] = {}
        for t in r:
            cx = (t.x + t.right) / 2.0
            k = min(range(len(centres)), key=lambda i: abs(centres[i] - cx))
            if abs(centres[k] - cx) <= tol and k not in d:
                d[k] = t
        grid.append(d)
    n = len(centres)
    present = [sum(1 for d in grid if k in d) for k in range(n)]
    keep = [k for k in range(n) if present[k] >= max(1, len(grid) // 2)]
    if len(keep) < 2:
        return None

    def val(d: dict[int, Tok], k: int) -> float | None:
        t = d.get(k)
        return None if t is None or t.value is None else (-t.value if t.negative else t.value)

    def close_all(f) -> bool:
        checks = [f(d) for d in grid]
        checks = [c for c in checks if c is not None]
        return bool(checks) and all(checks) and len(checks) >= max(1, len(grid) // 2)

    roles: dict[str, int] = {}
    amount_k = keep[-1]
    roles["amount"] = amount_k
    # qty: a column whose tokens are not money-typed (qtydec/int) or whose header says qty
    for k in keep:
        toks_k = [d[k] for d in grid if k in d]
        if toks_k and sum(1 for t in toks_k if t.kind in ("qtydec", "int")) >= len(toks_k) * 0.6:
            roles["qty"] = k
            break
    money_cols = [k for k in keep if k not in roles.values()]

    # price: qty × col ≈ some other column (or the amount)
    if "qty" in roles:
        q = roles["qty"]
        for k in money_cols:
            def f(d, k=k, q=q):
                if q not in d or k not in d:
                    return None
                qv, pv = val(d, q), val(d, k)
                if not qv:
                    return None
                return any(_close(qv * pv, val(d, j), 0.011) for j in keep if j != k and val(d, j) is not None)
            if close_all(f):
                roles["price"] = k
                break
    money_cols = [k for k in money_cols if k != roles.get("price")]

    # tax + excl: col_t + col_e ≈ amount, col_t <= col_e
    for kt in money_cols:
        if kt == amount_k:
            continue
        for ke in money_cols:
            if ke in (kt, amount_k):
                continue
            def f(d, kt=kt, ke=ke):
                a, t, e = val(d, amount_k), val(d, kt), val(d, ke)
                if None in (a, t, e):
                    return None
                return _close(t + e, a, 0.011) and t <= e
            if close_all(f):
                roles["tax"], roles["excl"] = kt, ke
                break
        if "tax" in roles:
            break
    # a tax column that is all zeros is identified by its header words
    if "tax" not in roles and header is not None:
        for kt in money_cols:
            if kt == amount_k:
                continue
            if all(val(d, kt) == 0.0 for d in grid if kt in d) and _header_words_near(header, centres[kt], tol * 1.5) & {"gst", "sst", "tax", "cukai", "vat"}:
                roles["tax"] = kt
                # excl = the column left of it whose values equal the amount
                for ke in money_cols:
                    if ke not in (kt, amount_k) and centres[ke] < centres[kt] and close_all(lambda d, ke=ke: (
                            None if val(d, ke) is None or val(d, amount_k) is None else _close(val(d, ke), val(d, amount_k), 0.011))):
                        roles["excl"] = ke
                break
    money_cols = [k for k in money_cols if k not in roles.values()]

    # subtotal: qty × price (before discount) or the column left of excl
    base_k = roles.get("excl", amount_k)
    for k in money_cols:
        if "price" in roles and "qty" in roles and close_all(lambda d, k=k: (
                None if val(d, k) is None or val(d, roles["qty"]) is None or val(d, roles["price"]) is None
                else _close(val(d, roles["qty"]) * val(d, roles["price"]), val(d, k), 0.011))):
            roles["subtotal"] = k
            break
    money_cols = [k for k in money_cols if k not in roles.values()]
    # discount: subtotal - col ≈ excl/amount
    sub_k = roles.get("subtotal")
    if sub_k is not None:
        for k in money_cols:
            if close_all(lambda d, k=k: (None if None in (val(d, sub_k), val(d, k), val(d, base_k))
                                         else _close(val(d, sub_k) - abs(val(d, k)), val(d, base_k), 0.011))):
                roles["discount"] = k
                break
    # header words as tie-break for anything still unassigned
    if header is not None:
        for k in [k for k in keep if k not in roles.values()]:
            words = _header_words_near(header, centres[k], tol * 1.5)
            for name, pat in COLUMN_LABELS:
                if name not in roles and any(re.search(pat, w) for w in words):
                    roles[name] = k
                    break
    return {name: centres[k] for name, k in roles.items()}


_RE_REFERENCE_COL = re.compile(r"^(reference|rujukan|ref\.?|remarks?|catatan|notes?)$", re.I)


def _reference_column(header: Line | None, page_w: float) -> tuple[float, float] | None:
    """
    x-span of a REFERENCE / RUJUKAN (or remarks / notes) column in the header,
    from the label's left edge to the next header label. Ledger-style invoices
    print booking notes there, on the item's row and on wrapped rows below it.
    """
    if header is None:
        return None
    words = sorted(header.words, key=lambda w: w.x)
    for i, w in enumerate(words):
        if any(_RE_REFERENCE_COL.match(part) for part in re.split(r"[/|]", w.text.strip(" :"))):
            hi = words[i + 1].x if i + 1 < len(words) else page_w
            return (w.x - 0.01 * page_w, hi - 0.01 * page_w)
    return None


_RE_CODE_COL = re.compile(r"^(code|sku|kod|part\s*no\.?|stock\s*code)$", re.I)
_CODE_PREFIX = {"item", "product", "stock", "part", "barang", "produk"}


def _code_column(header: Line | None, page_w: float) -> tuple[float, float] | None:
    """
    x-span of an ITEM CODE / SKU column: the seller's own product code
    ("QD2-00350"). It sits between the name and the quantity on every row;
    read as text it would be glued onto the item's name.
    """
    if header is None:
        return None
    words = sorted(header.words, key=lambda w: w.x)
    for i, w in enumerate(words):
        if not _RE_CODE_COL.match(w.text.strip(" :.")):
            continue
        lo = w.x
        prev = words[i - 1] if i else None
        if prev is not None and prev.text.strip(" :.").lower() in _CODE_PREFIX \
                and w.x - prev.right < 0.03 * page_w:
            lo = prev.x                                   # "ITEM CODE" is one column under two words
        hi = words[i + 1].x if i + 1 < len(words) else page_w
        return (lo - 0.01 * page_w, hi - 0.01 * page_w)
    return None


def _has_index_column(region: list[Line]) -> bool:
    """Does the table number its rows (a No. column)? Only then is a leading
    number on an item row an index. Rows numbered 1, 2, 3 … (on the name line
    or the number line) or most rows starting with a number say yes; "3 Tier
    Letter Tray" among unnumbered rows says no."""
    numbered, n_rows = [], 0
    for ln in region:
        tk = tokenize(ln)
        has_money = any(t.kind == "money" for t in tk)
        lead = bool(tk) and tk[0].kind in ("int", "index") and len(tk) > 1 and tk[1].kind in ("text", "uom")
        if has_money:
            n_rows += 1
        if lead:
            numbered.append(int(tk[0].value or 0))
    if not numbered:
        return True                      # nothing to decide: the old behaviour
    if numbered[:3] == list(range(numbered[0], numbered[0] + len(numbered[:3]))) and len(numbered) >= 2:
        return True                      # 1, 2, 3 …
    return len(numbered) > max(1, n_rows // 2)


def _header_words_near(header: Line, x: float, tol: float) -> set[str]:
    return {re.sub(r"[^a-z%/]", "", w.text.lower()) for w in header.words if abs(w.cx - x) <= tol}


def _assign_by_columns(toks: list[Tok], cols: dict[str, float], tol: float) -> dict[str, Tok]:
    """Map each numeric token to the nearest header column."""
    out: dict[str, Tok] = {}
    for t in toks:
        if t.kind not in ("money", "int", "qtydec", "percent"):
            continue
        cx = (t.x + t.right) / 2.0
        best, bd = None, tol
        for name, x in cols.items():
            d = abs(cx - x)
            if d < bd:
                best, bd = name, d
        if best and best not in out:
            out[best] = t
    return out


# ── Column geometry ──────────────────────────────────────────────────────────
def _amount_column(lines: list[Line], page_width: int) -> tuple[float, float]:
    """
    Right edge of the amount column, learned from the rows themselves:
    take the rightmost money token of every row, and pick the densest
    cluster of their right edges.  Returns (column_right, tolerance).
    """
    rights = []
    for ln in lines:
        moneys = [t for t in tokenize(ln) if t.kind == "money"]
        if moneys:
            rights.append(max(m.right for m in moneys))
    tol = max(12.0, 0.05 * page_width)
    if not rights:
        return float(page_width), tol
    rights.sort()
    best, best_n = rights[-1], 0
    for r in rights:
        n = sum(1 for q in rights if abs(q - r) <= tol)
        if n > best_n or (n == best_n and r > best):
            best, best_n = r, n
    return float(best), tol


# ── Row interpretation ───────────────────────────────────────────────────────
def _credit_column(header: Line | None, page_w: int) -> tuple[float, float] | None:
    """
    (centre, tolerance) of a CREDIT / KREDIT column, if the table has one.

    Ledger-style invoices — hotel folios above all — print charges under DEBIT
    and settlements (a card payment, a deposit applied) under CREDIT.  A value
    in the credit column is not a line item; counting it as one both invents a
    phantom item and doubles the subtotal.
    """
    if header is None:
        return None
    for w in header.words:
        if re.search(r"\b(credit|kredit)\b", w.text, re.I):
            return (w.x + w.right) / 2.0, 0.06 * page_w
    return None


def _pick_numbers(toks: list[Tok], amount_right: float, tol: float,
                  cols: dict[str, float] | None = None,
                  credit: tuple[float, float] | None = None) -> dict | None:
    """
    From a row's tokens work out (qty, unit_price, amount, barcode, flag).
    With a header column map, numbers are read by column; otherwise prefers
    combinations that satisfy qty*price ≈ amount, then positional defaults.
    Returns None when the row has no usable amount, or a dict carrying
    `credit_only` when every value on the row sits in the credit column.
    """
    moneys = [t for t in toks if t.kind == "money"]
    if not moneys:
        return None
    if credit is not None:
        cx, ctol = credit
        charged = [m for m in moneys if abs((m.x + m.right) / 2.0 - cx) > ctol]
        if not charged:
            return {"credit_only": True, "amount": moneys[-1].value}
        toks = [t for t in toks if t.kind != "money" or t in charged]
        moneys = charged
    if cols:
        by = _assign_by_columns(toks, cols, tol * 1.6)
        amt_tok = by.get("amount") or by.get("excl") or by.get("subtotal")
        if amt_tok is not None and amt_tok.kind == "money" and (by.get("price") or by.get("excl") or by.get("subtotal")):
            qty = by["qty"].value if by.get("qty") and by["qty"].value else None
            price = by["price"].value if by.get("price") and by["price"].kind == "money" else None
            amount = -amt_tok.value if amt_tok.negative else amt_tok.value
            net = by["excl"].value if by.get("excl") and by["excl"].kind == "money" else None
            tax = by["tax"].value if by.get("tax") and by["tax"].kind == "money" else None
            disc = by["discount"].value if by.get("discount") and by["discount"].kind == "money" else None
            if qty is None:
                qty = 1.0 if price is None or price == 0 else round(abs(amount) / price, 3)
            if price is None:
                price = round(abs(amount) / qty, 4) if qty else abs(amount)
            barcode = next((t.text for t in toks if t.kind == "barcode"), None)
            return {"qty": qty, "price": price, "amount": amount, "barcode": barcode, "flag": None,
                    "n_money": len(moneys), "amount_tok": amt_tok, "net": net, "tax": tax, "disc": disc,
                    "by_column": True}
    # amount = rightmost money; prefer one sitting in the learned column
    in_col = [m for m in moneys if abs(m.right - amount_right) <= tol]
    amount_tok = (in_col or moneys)[-1]
    amount = -amount_tok.value if amount_tok.negative else amount_tok.value
    others = [m for m in moneys if m is not amount_tok]
    qty_cands = [t for t in toks if t.kind in ("int", "qtydec") and t.x < amount_tok.x]
    # a leading index ("1 DESLY …", "2 Creative Curvy …") is not a quantity
    # when text follows it and the row has other numbers to work with.
    if qty_cands and toks and qty_cands[0] is toks[0] and any(t.kind == "text" for t in toks[1:]):
        if len(qty_cands) > 1 or any(t.kind == "barcode" for t in toks) or len(moneys) >= 2:
            qty_cands = qty_cands[1:]
    barcode = next((t.text for t in toks if t.kind == "barcode"), None)
    flag = amount_tok.flag or next((t.flag for t in toks if t.kind == "taxflag" and t.x > amount_tok.x), None)

    best = None
    for q in qty_cands or []:
        for p in others:
            if q.value and abs(q.value * p.value - abs(amount)) <= max(0.011, 0.005 * abs(amount)):
                best = (q.value, p.value)
                break
        if best:
            break
    if best is None:
        # price-only combos: amount == price (qty 1) or qty printed as "2 x"
        if others:
            price = others[-1].value if others[-1].x < amount_tok.x else others[0].value
            qty = qty_cands[-1].value if qty_cands else None
            if qty is None or qty <= 0:
                qty = 1.0
            best = (qty, price)
        elif qty_cands and qty_cands[-1].value and qty_cands[-1].value > 0:
            q = qty_cands[-1].value
            best = (q, round(abs(amount) / q, 4))
        else:
            best = (1.0, abs(amount))
    qty, price = best
    return {"qty": qty, "price": price, "amount": amount, "barcode": barcode, "flag": flag,
            "n_money": len(moneys), "amount_tok": amount_tok}


def _modifier_kind(text: str) -> str | None:
    n = _norm(text)
    if not n:
        return None
    if _has_kw(n, "foc") and len(n) < 25:
        return "foc"
    if _has_kw(n, "discount"):
        return "discount"
    if _has_kw(n, "tax") and len(n) < 40:
        return "tax"
    if _has_kw(n, "charge"):
        return "charge"
    return None


# Greedy, so it strips through the LAST total word: a two-column page glues the
# opposite column onto the label ("World of Hyatt Summary Total Service Tax 6%").
_RE_STRIP_TOTAL = re.compile(r"^.*\b(?:total|jumlah)s?\b[\s:.-]*")
_TAX_HEADS = ("service tax", "sales tax", "tourism tax", "svc tax", "sv tax", "s.tax",
              "sst", "gst", "vat", "cukai", "tax", "levy")


def _names_a_tax(n: str) -> bool:
    """
    Is this summary line naming a TAX, or a total that merely mentions one?

    Strip the leading total word and look at what is left.  "Total Service Tax
    8% MYR" becomes "service tax 8% myr" — the tax is the subject.  "Total
    Sales INCL SVC TAX" becomes "sales incl svc tax", where the tax is a
    qualifier on a sales total, and "Total After Adj INCL SVC TAX" likewise.
    Getting this backwards cost a hotel its 316.00 tax, and reading it the
    other way turned a supermarket's 119.50 sales total into 119.50 of tax.
    """
    rest = _RE_STRIP_TOTAL.sub("", n, count=1).strip()
    return any(rest.startswith(h) for h in _TAX_HEADS)


_RE_TOTAL_HEAD = re.compile(r"^(total|sub ?-? ?total|grand|nett?|balance|jumlah)\b")
_RE_STRONG_ROUNDING = re.compile(r"\b(rounding|adjustment|pembundaran|round adj)\b")


def _total_headed_adjustment(n: str) -> bool:
    """
    "Total After Adj INCL SVC TAX   119.50" is a TOTAL, not a rounding line.

    The rounding family has to match the short forms real receipts print
    ("Adj", "Rnd", "Round"), and those turn up inside total labels too.  When
    the line is headed by a total word and the only rounding evidence is one
    of those abbreviations, it is the total that is being named.  Reading it
    as rounding cost twice over: a bogus 119.50 rounding, and a total payable
    of 239.00 derived as excl + tax + that rounding.
    """
    return bool(_RE_TOTAL_HEAD.match(n)) and not _RE_STRONG_ROUNDING.search(n)


def _tax_type_from_label(text: str) -> str:
    n = _norm(text)
    for code, kws in TAX_TYPE_BY_KEYWORD:
        if any(k in n for k in kws):
            return code
    if "sst" in n:
        return "02" if "service" in n else "SST"       # ambiguous — resolved by context later
    if "gst" in n:
        return "01"
    return "02"


# ── Item extraction ──────────────────────────────────────────────────────────
def _hinted_columns(header: Line | None, hints: dict[str, str], page_w: float):
    """Column centres (and the code column's span) from headings a user's
    correction tied to each part: {"qty": "qty", "price": "item price", "code": "item code"}."""
    if header is None or not hints:
        return {}, None
    hws = sorted(header.words, key=lambda w: w.x)
    toks = [re.sub(r"[^a-z]", "", w.text.lower()) for w in hws]
    cols, code_span = {}, None
    for role, label in hints.items():
        want = label.split()
        for i in range(len(hws) - len(want) + 1):
            if toks[i:i + len(want)] == want:
                x0, x1 = hws[i].x, hws[i + len(want) - 1].right
                if role == "code":
                    hi = hws[i + len(want)].x if i + len(want) < len(hws) else page_w
                    code_span = (x0 - 0.01 * page_w, hi - 0.01 * page_w)
                elif role in ("qty", "price", "amount", "discount"):
                    cols[role] = (x0 + x1) / 2.0
                break
    return cols, code_span


def extract_items(result: OcrResult, column_hints: dict[str, str] | None = None,
                  summary_labels: set[str] | None = None
                  ) -> tuple[list[LineItem], list[str], int, int, list[int]]:
    """Returns (items, unparsed_descriptions, start_idx, summary_idx, unparsed_line_indices).

    column_hints: {part: heading} learned from a user's correction of this
    layout (learning.py), e.g. {"qty": "qty", "code": "item code"}. A heading
    found in the table header pins that column; the rest is read as usual."""
    lines = result.lines
    start, end = find_regions(result, summary_labels)
    region = lines[start:end]
    page_w = result.page_width or (max((l.right for l in lines), default=1000))
    signed = _signed_columns(region, page_w)

    def tok_row(l: Line) -> list[Tok]:
        return _promote_bare(tokenize(l), signed, page_w)
    amount_right, tol = _amount_column(region, page_w)
    header = lines[start - 1] if start > 0 and _is_header_row(lines[start - 1]) else None
    if header is None and column_hints and start > 0:
        header = lines[start - 1]
    cols = learn_columns(region, header, page_w)
    hinted, hinted_code = _hinted_columns(header, column_hints or {}, page_w)
    if hinted:
        cols = {**(cols or {}), **hinted}
    # Only trust a learned column map when it explains more than the plain
    # "rightmost money is the amount" heuristic would: at least a price or
    # an excl/tax pair must have been identified.
    if cols and not ({"price", "excl", "subtotal"} & set(cols)):
        cols = None
    # Left edge of the numeric columns: text-only rows that stay left of it
    # are wrapped description lines ("Eames Chair (Grey)" under the item row).
    num_lefts = []
    for l in region:
        tk = tok_row(l)
        if not any(t.kind == "money" for t in tk):
            continue
        first_text = next((i for i, t in enumerate(tk) if t.kind == "text"), None)
        # A row's leading index ("1  979.00  1  979.00") is the No. column at
        # the left margin, not a number column; counting it put the numbers'
        # left edge at the margin and no wrapped name could ever fit before it.
        skip = 1 if first_text is None and len(tk) > 1 and tk[0].kind in ("int", "index") else 0
        nums = [t.x for i, t in enumerate(tk) if t.kind in ("money", "int", "qtydec")
                and i >= skip and (first_text is None or i > first_text)]
        if nums:
            num_lefts.append(min(nums))
    desc_limit = (sorted(num_lefts)[len(num_lefts) // 2] - 0.02 * page_w) if num_lefts else None
    credit = _credit_column(header, page_w)
    ref_span = _reference_column(header, page_w)
    code_span = hinted_code or _code_column(header, page_w)
    keep_lead = not _has_index_column(region)
    last_row_was_item = False

    items: list[LineItem] = []
    unparsed: list[str] = []
    buffer: list[str] = []          # wrapped description text waiting for numbers
    buffer_barcode: str | None = None
    pending: dict | None = None     # numbers printed BEFORE their product name
    buf_idx: list[int] = []         # line indices behind `buffer`
    pend_idx: int | None = None     # line index behind `pending`
    unparsed_lines: list[int] = []
    n = 0

    def flush(nums: dict, desc: str) -> LineItem | None:
        nonlocal n
        desc = desc.strip(" .:-|*#")
        if len(desc) < 2 or not RE_ALPHA.search(desc):
            return None
        qty, price, amount = nums["qty"], nums["price"], nums["amount"]
        if amount < 0:
            # A negative amount row with text is a discount/return line, not
            # an item (handled by the modifier path) — but if we reach here
            # treat as a returned item: keep the sign.
            pass
        n += 1
        gross = round(qty * price, 2)
        it = LineItem(line_number=n, description=desc, quantity=qty, unit_price=price,
                      subtotal=gross, total_excluding_tax=round(amount, 2),
                      barcode=nums.get("barcode"), printed_amount=round(amount, 2))
        gap = abs(gross - amount) / max(gross, abs(amount), 0.01)
        it.confidence = 92.0 if gap < 0.005 else 80.0 if gap < 0.35 else 55.0
        if gap >= 0.35:
            it.flags.append("amount_far_from_qty_x_price")
        if nums.get("flag"):
            it.flags.append(f"taxflag:{nums['flag']}")
        if nums.get("by_column"):
            if nums.get("disc"):
                it.discount_amount = round(abs(nums["disc"]), 2)
                it.flags.append("line_discount")
            if nums.get("net") is not None:
                it.total_excluding_tax = round(nums["net"], 2)
                it.printed_amount = round(nums["net"], 2)
                if nums.get("tax") is not None:
                    it.tax_amount = round(nums["tax"], 2)
                    it.flags.append("line_tax")
                elif abs(amount - nums["net"]) > 0.011:
                    it.tax_amount = round(amount - nums["net"], 2)
                    it.flags.append("line_tax")
            elif nums.get("tax"):
                it.tax_amount = round(nums["tax"], 2)
                it.flags.append("line_tax")
            it.confidence = max(it.confidence, 85.0)
        if amount == 0 and qty * price == 0:
            it.flags.append("zero_amount")
            it.confidence = min(it.confidence, 60.0)
        items.append(it)
        return it

    for idx, ln in enumerate(region, start):
        _n_items, _n_unp = len(items), len(unparsed)
        _buf_len, _pend = len(buffer), pending
        _last = items[-1] if items else None
        _snap = _item_state(_last)
        row_code = None
        try:
            text = ln.text.strip()
            if not text:
                continue
            if any(p.search(text) for p in NON_ITEM):
                continue
            toks = tok_row(ln)
            if code_span:
                in_code = [t for t in toks if t.kind != "money" and code_span[0] <= t.x < code_span[1]]
                if in_code:
                    row_code = " ".join(t.text for t in in_code)
                    toks = [t for t in toks if t not in in_code]
                    if not toks:
                        continue
            if ref_span:
                # Text under a REFERENCE column is a booking note or a guest
                # name ("Guest Name #4407=>…"), not part of the item name.
                toks = [t for t in toks if t.kind == "money" or not (ref_span[0] <= t.x < ref_span[1])]
                if not toks:
                    continue
            kinds = [t.kind for t in toks]
            has_text = "text" in kinds
            moneys = [t for t in toks if t.kind == "money"]
            desc_text = _desc_of(toks, keep_lead)
            mod = _modifier_kind(desc_text) if has_text else None
            # An UNLABELLED promotion row: the amount-column value is negative and
            # there is no quantity column ("2ND @ RM0.10  -22.80", "PWP @ 20% SEP26  -4.50").
            # Whatever the label says, a negative amount under an item is a
            # discount on that item.
            if mod is None and items and moneys and moneys[-1].negative \
                    and not any(k in ("int", "qtydec") for k in kinds) and not buffer:
                mod = "discount"
            # A row with a quantity column or two money values is an ITEM even if
            # its name contains "free"/"promo"/"tax" ("SUGAR FREE GUM 2 2.50 5.00").
            n_money = len(moneys)
            has_qty_col = any(k.kind in ("int", "qtydec") for k in toks) and n_money >= 1
            amount_negative = bool(moneys) and moneys[-1].negative
            if mod and not amount_negative and (n_money >= 2 or (has_qty_col and mod != "discount") or
                                                (mod == "foc" and moneys and any(m.value for m in moneys))):
                mod = None

            # ── MODIFIER rows: attach to the item directly above ────────────
            if mod and items and (moneys or any(k == "percent" for k in kinds)):
                last = items[-1]
                pct = next((t.value for t in toks if t.kind == "percent"), None)
                val = abs(moneys[-1].value) if moneys else None
                if mod == "discount":
                    if val is None and pct is not None:
                        val = round(last.subtotal * pct / 100.0, 2)
                    last.discount_amount = round(last.discount_amount + (val or 0.0), 2)
                    last.discount_rate = pct if pct is not None else last.discount_rate
                    last.flags.append("line_discount")
                elif mod == "tax":
                    last.tax_rate = pct if pct is not None else last.tax_rate
                    if val is not None:
                        last.tax_amount = round(last.tax_amount + val, 2)
                    last.tax_type_code = _tax_type_from_label(desc_text)
                    last.flags.append("line_tax")
                elif mod == "charge":
                    last.charge_amount = round(last.charge_amount + (val or 0.0), 2)
                    last.flags.append("line_charge")
                continue
            if mod == "foc" and items and not moneys:
                items[-1].flags.append("foc")
                continue

            # A bare negative money row ("-6.99" / "(6.99)") with no label is a
            # discount for the item above.
            if not has_text and moneys and all(m.negative for m in moneys) and items and len(toks) <= 2:
                items[-1].discount_amount = round(items[-1].discount_amount + abs(moneys[-1].value), 2)
                items[-1].flags.append("line_discount")
                continue

            nums = _pick_numbers(toks, amount_right, tol, cols, credit) if moneys else None
            if nums and nums.get("credit_only"):
                continue            # a settlement in the CREDIT column, not an item

            # ── wrapped description BELOW its item row (formal invoices) ─────
            if not moneys and has_text and last_row_was_item and not buffer and items and desc_limit is not None \
                    and ln.right <= desc_limit and not (toks[0].kind in ("index", "int") and len(toks) > 1) \
                    and not _modifier_kind(desc_text):
                items[-1].description = (items[-1].description + " " + desc_text).strip()
                continue
            last_row_was_item = False

            # ── DATA-ONLY row: numbers for the buffered description ─────────
            if nums and not has_text:
                if buffer:
                    desc = " ".join(buffer)
                    if buffer_barcode and not nums.get("barcode"):
                        nums["barcode"] = buffer_barcode
                    # A PDF lays a two-line name out around its numbers, the
                    # row vertically centred in the cell:
                    #     Apple AirPods Pro 2nd Generation with
                    #     1                 979.00   1   979.00
                    #     MagSafe Charging Case (USB-C)
                    # so the line BELOW may continue the name too.
                    if flush(nums, desc):
                        last_row_was_item = True
                    buffer, buffer_barcode = [], None
                elif nums.get("barcode") and nums["amount"] > 0:
                    # Some POS terminals print the scan line FIRST and the product
                    # name underneath it:
                    #     1x 2373087239006          239.00
                    #     CROCODILE BB (MIROZA)
                    #     DISC 50% @ 119.50        -119.50
                    # Hold the numbers for the next description row.  The barcode
                    # is what makes this safe: a stray totals row has none.
                    pending = nums
                # else: numbers with no description — ignore (a stray total row)
                continue

            # ── ITEM row: description + amount on one row ───────────────────
            if nums and has_text:
                desc = desc_text
                # A leading index number ("3 CMD AHA…") is part of the numbering, not the name.
                if toks and toks[0].kind in ("index", "int") and (len(toks) > 1 and toks[1].kind == "text"):
                    pass  # _desc_of already excluded int tokens
                if buffer and len(desc.split()) <= 2 and not _modifier_kind(desc):
                    desc = " ".join(buffer + [desc])            # "… CREAM" + "20G 1 25.60 25.60"
                elif buffer:
                    # The buffered text had no numbers of its own → it was a
                    # description whose data row we never found.
                    unparsed.append(" ".join(buffer))
                buffer, buffer_barcode = [], None
                pending = None
                if flush(nums, desc):
                    last_row_was_item = True
                continue

            # ── DESCRIPTION rows (no amount) ────────────────────────────────
            if has_text or "barcode" in kinds:
                # The name for a scan line that was printed above it.
                if pending is not None and desc_text and not _modifier_kind(desc_text):
                    flush(pending, desc_text)
                    pending = None
                    continue
                starts_new = bool(toks) and toks[0].kind in ("index", "int") and len(toks) > 1 and toks[1].kind in ("text", "uom")
                if starts_new and buffer:
                    unparsed.append(" ".join(buffer))
                    buffer, buffer_barcode = [], None
                if desc_text:
                    buffer.append(desc_text)
                bc = next((t.text for t in toks if t.kind == "barcode"), None)
                if bc:
                    buffer_barcode = bc
                continue
        finally:
            # Attribute this line. Reading the state change after the fact keeps
            # the bookkeeping out of every branch above.
            if len(unparsed) > _n_unp:
                unparsed_lines.extend(buf_idx)
                buf_idx = []
            if len(items) > _n_items:
                owned = [idx]
                if _pend is not None and pending is None and pend_idx is not None:
                    owned.append(pend_idx)
                    pend_idx = None
                if buf_idx and not buffer:
                    owned.extend(buf_idx)
                    buf_idx = []
                items[-1].source_lines = sorted(set(owned))
                if row_code and not items[-1].item_code:
                    items[-1].item_code = row_code
            elif pending is not None and pending is not _pend:
                pend_idx = idx
            elif len(buffer) > (0 if len(unparsed) > _n_unp else _buf_len):
                buf_idx.append(idx)
            elif _last is not None and _item_state(_last) != _snap:
                _last.source_lines.append(idx)

    if buffer:
        unparsed.append(" ".join(buffer))
        unparsed_lines.extend(buf_idx)
    return items, unparsed, start, end, unparsed_lines


def _item_state(it: "LineItem | None") -> tuple | None:
    """What a modifier row can change on the item above it."""
    if it is None:
        return None
    return (it.description, it.discount_amount, it.charge_amount, it.tax_amount,
            it.tax_rate, len(it.flags))


# ── Summary extraction ───────────────────────────────────────────────────────
# The label of the amount the customer actually paid or owes. Once one of
# these is read, a later, weaker "total" line cannot replace it: e-commerce
# receipts print "Total Paid RM 780.00" and then a tax breakdown ending in
# "Total inclusive of service tax 5.19", which is a total of the SHIPPING FEE.
def _louder(kept: float | None, new: float) -> bool:
    """Is the total already read clearly louder than the new candidate?"""
    return kept is not None and kept >= _emph.BOLD_AT and kept >= new * EMPHASIS_MARGIN


EMPHASIS_MARGIN = 1.15      # louder = at least 15 % bigger/heavier, not a pixel's noise

STRONG_PAYABLE = ("total paid", "amount paid", "grand total", "nett total", "net total", "total payable",
                  "amount due", "amount payable", "total due", "balance due", "jumlah besar",
                  "jumlah perlu dibayar", "net payable", "nett payable", "jumlah bayaran", "total to pay")

# A heading that opens a block RESTATING figures already given above it:
#   "For service tax on shipping fee purposes:"   "SST Summary"   "Tax Breakdown"
# Lines inside such a block may add detail (a rate) but never new money.
_RE_BREAKDOWN_HEAD = re.compile(
    r"^for\b.*\bpurposes?\b|\b(tax|sst|gst|cukai|vat)\s+(summary|breakdown|analysis|details)\b|"
    r"\bsummary of (tax|sst|gst)\b|\bringkasan cukai\b")


def _charge_name(text: str) -> str:
    """The fee's own words, without its amount: "Shipping Fee 4.90" -> "Shipping Fee"."""
    words = [w for w in text.split() if not money_value(w) and not RE_PERCENT.match(w)]
    return " ".join(words).strip(" :.-") or text.strip()


_CURRENCY_WORDS = {"sen"} | {p.lower() for p in _CUR_FORMS if p.isalpha()}   # rm, myr, usd, rp …


def line_label(text: str) -> str:
    """
    The LABEL of a line: its words without amounts, numbers, percentages or
    currency. "Redeemed 55 Shopee Coins -0.55" -> "redeemed shopee coins".
    Learned labels (learning.py) are stored and matched in this form, so the
    same label is recognised whatever amount sits next to it.
    """
    out = []
    for w in text.split():
        if money_value(w) or RE_PERCENT.match(w) or re.fullmatch(r"[\d.,:/()%#-]+", w):
            continue
        n = re.sub(r"[^a-z]", "", w.lower())
        if n and n not in _CURRENCY_WORDS:
            out.append(n)
    return " ".join(out)


# Bill families a learned label can force a line into (see learning.py).
LEARNABLE_FAMILIES = ("subtotal", "discount", "charge", "tax", "rounding", "total", "payment", "change")


def extract_summary(result: OcrResult, summary_start: int, learned: dict | None = None) -> Summary:
    """
    `learned`: label -> family, from corrections on earlier receipts (this
    supplier's, and labels confirmed across suppliers). A line whose label is
    learned is read as that family before any keyword rule runs: once a user
    has said "Amount Settled" is the amount payable, it is.
    """
    learned = learned or {}
    s = Summary()
    lines = result.lines[summary_start:]
    # Tax-inclusive pricing is asserted by a sentence ("Total inclusive of 6%
    # SST", "prices include GST"), never by a column header ("Total Incl. GST").
    body = "\n".join(_norm(l.text) for l in result.lines if not _is_header_row(l))
    s.tax_inclusive = bool(re.search(
        r"(inclusive of|incl\.? of|includes?|included|termasuk|price[s]? (are )?incl)\s*(\d+(\.\d+)?\s*%\s*)?(sst|gst|tax|cukai|vat)",
        body)) or bool(re.search(r"\b(sst|gst|tax) (is )?(inclusive|included)\b", body))

    def value_for(i: int) -> tuple[float | None, float | None]:
        """Rightmost money on line i, else on line i+1 if that line is money-only."""
        toks = tokenize(lines[i])
        moneys = [t for t in toks if t.kind == "money"]
        pct = next((t.value for t in toks if t.kind == "percent"), None)
        if moneys:
            m = moneys[-1]
            return (-m.value if m.negative else m.value), pct
        if i + 1 < len(lines):
            nt = tokenize(lines[i + 1])
            if nt and all(t.kind in ("money", "text") for t in nt) and any(t.kind == "money" for t in nt) \
                    and not any(t.kind == "text" and len(t.text) > 3 for t in nt):
                m = [t for t in nt if t.kind == "money"][-1]
                return (-m.value if m.negative else m.value), pct
        return None, pct

    def add_tax(n: str, label: str, pct: float | None, amount: float, on_charge: bool, restating: bool) -> None:
        # The same tax printed twice — once in the bill, once in a breakdown —
        # is ONE tax. A restatement only fills in what the first mention
        # lacked (the rate, a precise tax type, the fact that it is on a fee).
        twin = next((tl for tl in s.tax_lines if abs(tl.amount - amount) < 0.005 and amount > 0), None)
        if twin is not None and (restating or twin.on_charge or on_charge):
            if twin.rate is None and pct is not None:
                twin.rate = pct
            code = _tax_type_from_label(n)
            if twin.type_code == "SST" and code != "SST":
                twin.type_code = code
            twin.on_charge = twin.on_charge or on_charge
            return
        if restating:
            return                       # a breakdown never adds money the bill did not charge
        s.tax_lines.append(TaxLine(_tax_type_from_label(n), pct, amount, label, on_charge))

    payable_strong = False
    in_breakdown = False
    base_h = _emph.money_height(result)       # the typical amount's height on this page
    for i, ln in enumerate(lines):
        t = ln.text
        n = _norm(t)
        if not n:
            continue
        val, pct = value_for(i)

        if val is None and _RE_BREAKDOWN_HEAD.search(n):
            in_breakdown = True
            continue

        forced = learned.get(line_label(t)) if val is not None else None
        if forced:
            if forced == "subtotal":
                if s.subtotal is None:
                    s.subtotal, s.sources["subtotal"] = abs(val), "printed"
            elif forced == "discount":
                s.discount_amount = round(s.discount_amount + abs(val), 2)
                s.discount_parts.append(abs(val))
                s.sources["discount_amount"] = "printed"
            elif forced == "charge":
                s.charge_amount = round(s.charge_amount + abs(val), 2)
                s.charge_parts.append(abs(val))
                s.charge_label = _charge_name(t) if not s.charge_label else f"{s.charge_label}; {_charge_name(t)}"
                s.sources["charge_amount"] = "printed"
            elif forced == "tax":
                add_tax(n, t.strip(), pct, abs(val), _has_kw(n, "charge"), restating=False)
                s.sources["total_tax_amount"] = "printed"
            elif forced == "rounding":
                s.rounding_amount, s.sources["rounding_amount"] = val, "printed"
            elif forced == "total":
                s.total_payable, s.sources["total_payable"] = abs(val), "printed"
                s.payable_emphasis = _emph.value_emphasis(ln, base_h)
                payable_strong = True
            elif forced == "payment":
                s.paid_amount = abs(val)
            elif forced == "change":
                s.change_amount = abs(val)
            continue

        if _has_kw(n, "count"):
            # "Item Count 1   Change Amt 0.00" (AEON) prints the count and the
            # change on ONE line: take the integer before the first amount,
            # then let the line fall through so the change is still read.
            toks = tokenize(ln)
            first_money = next((k for k, tk in enumerate(toks) if tk.kind == "money"), len(toks))
            ints = [tk for tk in toks[:first_money] if tk.kind == "int"]
            if ints and s.item_count is None:
                s.item_count = int(ints[-1].value)
            if val is None:
                continue

        has_tax = _has_kw(n, "tax") and not (_has_kw(n, "total") and "tax" not in n.split()[0] and val is None)
        names_tax = has_tax and (not _has_kw(n, "total") or _names_a_tax(n))
        # A tax line that names a fee is the tax ON that fee: "Shipping Fee SST
        # 0.29" is 0.29 of tax, not a second 0.29 shipping charge.
        tax_on_fee = names_tax and _has_kw(n, "charge")

        if in_breakdown:
            # Inside "For service tax on shipping fee purposes:" every figure
            # restates one above it: "Total exclusive of service tax 4.90" is
            # the shipping fee, "Total inclusive of service tax 5.19" the fee
            # plus its tax. Only a tax line can add detail (its 6 % rate).
            if names_tax and val is not None:
                add_tax(n, t.strip(), pct, abs(val), tax_on_fee, restating=True)
            continue

        n_text_words = len([k for k in tokenize(ln) if k.kind not in ("money",)])
        if _has_kw(n, "change") and n_text_words <= 5:
            if val is not None:
                s.change_amount = abs(val)
            continue
        if _has_kw(n, "payment") and not _has_kw(n, "total") and n_text_words <= 8 and not _has_kw(n, "discount"):
            if val is not None and (s.paid_amount is None or val >= s.paid_amount):
                s.paid_amount = abs(val)
            continue
        if _has_kw(n, "rounding") and not _total_headed_adjustment(n):
            if val is not None:
                s.rounding_amount = val
                s.sources["rounding_amount"] = "printed"
            continue
        if tax_on_fee:
            if val is not None:
                add_tax(n, t.strip(), pct, abs(val), True, restating=False)
                s.sources["total_tax_amount"] = "printed"
            continue
        if _has_kw(n, "charge"):
            if val is not None:
                s.charge_amount = round(s.charge_amount + abs(val), 2)
                s.charge_parts.append(abs(val))
                s.charge_rate = pct
                name = _charge_name(t)
                s.charge_label = name if not s.charge_label else f"{s.charge_label}; {name}"
                s.sources["charge_amount"] = "printed"
            continue
        if _has_kw(n, "discount") and not _has_kw(n, "subtotal"):
            if val is not None:
                s.discount_amount = round(s.discount_amount + abs(val), 2)
                s.discount_parts.append(abs(val))
                s.discount_rate = pct if pct is not None else s.discount_rate
                s.sources["discount_amount"] = "printed"
            continue
        if has_tax:
            if _has_kw(n, "total") and not _names_a_tax(n):
                pass
            else:
                if val is not None:
                    add_tax(n, t.strip(), pct, abs(val), False, restating=False)
                    s.sources["total_tax_amount"] = "printed"
                elif pct is not None:
                    s.tax_lines.append(TaxLine(_tax_type_from_label(n), pct, 0.0, t.strip()))
                continue
        # Any other NEGATIVE amount in the bill block takes money off the bill:
        # a voucher, coins, a promo code — whatever the platform calls it.
        if val is not None and val < 0 and not _has_kw(n, "total") and not _has_kw(n, "subtotal"):
            s.discount_amount = round(s.discount_amount + abs(val), 2)
            s.discount_parts.append(abs(val))
            s.sources["discount_amount"] = "printed"
            continue
        if _has_kw(n, "subtotal"):
            if val is not None:
                # prefer the FIRST subtotal-ish line (gross total etc.)
                if s.subtotal is None:
                    s.subtotal = abs(val)
                    s.sources["subtotal"] = "printed"
            mq = re.search(r"\b(?:qty|quantity|items?)\s*[:.]?\s*(\d{1,4})\b", n)
            if mq and s.item_count is None:
                s.item_count = int(mq.group(1))
            continue
        if _has_kw(n, "total"):
            if val is not None:
                strong = any(k in n for k in STRONG_PAYABLE)
                # the LAST total-family line with money wins, unless a payment
                # line already follows, or a STRONG payable label ("Total
                # Paid", "Grand Total") was read and this one is weaker.
                if s.paid_amount is None and (strong or not payable_strong):
                    e = _emph.value_emphasis(ln, base_h)
                    # Between two totals of the same label strength, the one
                    # the page prints LOUDER (bold, larger) is the payable: a
                    # later quiet "Total Points 125.00" does not replace a
                    # big bold "TOTAL 45.50". A stronger label still wins.
                    if s.total_payable is not None and strong == payable_strong \
                            and _louder(s.payable_emphasis, e):
                        continue
                    s.total_payable = abs(val)
                    s.sources["total_payable"] = "printed"
                    s.payable_emphasis = e
                    payable_strong = payable_strong or strong
                    if _has_kw(n, "inclusive"):
                        s.tax_inclusive = True
            continue

    if s.tax_lines:
        s.total_tax_amount = round(sum(tl.amount for tl in s.tax_lines), 2)
    # A sum of several printed lines is computed, not printed.
    if len(s.discount_parts) > 1:
        s.sources["discount_amount"] = "summed"
    if len(s.charge_parts) > 1:
        s.sources["charge_amount"] = "summed"
    return s


# ── Reconciliation ───────────────────────────────────────────────────────────
def _close(a: float | None, b: float | None, tol: float = 0.011) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def reconcile(items: list[LineItem], s: Summary, tax_evidence: bool) -> list[Check]:
    checks: list[Check] = []

    # 1. Net vs gross reading of discounted lines ────────────────────────
    discounted = [it for it in items if it.discount_amount > 0]
    for it in items:
        if it.discount_amount <= 0:
            it.amount_is_net = True
            it.total_excluding_tax = round(it.printed_amount if it.printed_amount is not None else it.subtotal, 2)
    if discounted:
        def net_sum(as_net: bool) -> float:
            tot = 0.0
            for it in items:
                if it.discount_amount > 0:
                    tot += it.printed_amount if as_net else it.printed_amount - it.discount_amount
                else:
                    tot += it.total_excluding_tax
            return round(tot, 2)
        target = s.subtotal
        if target is None and s.total_payable is not None:
            target = round(s.total_payable - (s.total_tax_amount or 0.0) - s.rounding_amount
                           + s.discount_amount - s.charge_amount, 2)
        a, b = net_sum(True), net_sum(False)
        if target is not None and (_close(a, target) or _close(b, target)):
            as_net = _close(a, target)
        else:
            # No summary to check against: decide per line by arithmetic.
            as_net = None
        for it in discounted:
            if as_net is None:
                line_as_net = not _close(it.printed_amount, it.subtotal, 0.011)
            else:
                line_as_net = as_net
            it.amount_is_net = line_as_net
            it.total_excluding_tax = round(it.printed_amount if line_as_net else it.printed_amount - it.discount_amount, 2)
            if it.discount_rate is None and it.subtotal > 0:
                it.discount_rate = round(100.0 * it.discount_amount / it.subtotal, 2)
            # A discount reconciling qty*price with the printed net is strong evidence the line is right.
            if _close(it.subtotal - it.discount_amount, it.total_excluding_tax, 0.011):
                it.confidence = max(it.confidence, 95.0)
                it.flags = [f for f in it.flags if f != "amount_far_from_qty_x_price"]

    for it in items:
        it.total_excluding_tax = round(it.total_excluding_tax + it.charge_amount, 2)

    line_sum = round(sum(it.total_excluding_tax for it in items), 2)

    # 2. Subtotal ───────────────────────────────────────────────────────
    if s.subtotal is None and items:
        s.subtotal = line_sum
        s.sources["subtotal"] = "derived"
        s.confidence["subtotal"] = 70.0
    elif s.subtotal is not None and items:
        ok = _close(s.subtotal, line_sum, 0.011)
        checks.append(Check("items_sum_equals_subtotal", ok,
                            f"sum(lines)={line_sum:.2f} vs subtotal={s.subtotal:.2f}"))
        s.confidence["subtotal"] = 97.0 if ok else 55.0
        if not ok:
            _try_repair_items(items, s.subtotal, checks)
            line_sum = round(sum(it.total_excluding_tax for it in items), 2)
    if s.item_count is not None and items:
        ok = s.item_count == len(items) or s.item_count == round(sum(i.quantity for i in items))
        checks.append(Check("item_count_matches", ok, f"printed={s.item_count} parsed={len(items)}"))

    # 3. Tax-inclusive receipts: printed lines already include tax ──────
    charge_inside = False
    tax_total = s.total_tax_amount
    # Tax charged on a bill-level fee ("Shipping Fee SST") belongs to that fee:
    # it is part of the bill's tax total but never spread over the goods.
    charge_tax = round(sum(tl.amount for tl in s.tax_lines if tl.on_charge), 2)
    goods_lines = [tl for tl in s.tax_lines if not tl.on_charge]
    rate = next((tl.rate for tl in goods_lines if tl.rate), None)

    # Some documents never print the word "inclusive" but say it in their
    # arithmetic: a hotel folio whose charges sum exactly to the printed total
    # while a tax of 316.00 is also printed can only mean the tax sits inside
    # those charges.  Split it back out in proportion to the printed amounts —
    # exact arithmetic on printed numbers, with no rate assumed, because the
    # bill mixes 6 % and 8 % lines and a flat sustainability charge.
    if (not s.tax_inclusive and items and tax_total and tax_total > 0 and not charge_tax
            and _close(s.total_payable, line_sum) and line_sum > tax_total):
        remaining = tax_total
        for k, it in enumerate(items):
            share = (round(remaining, 2) if k == len(items) - 1
                     else round(tax_total * it.total_excluding_tax / line_sum, 2))
            remaining = round(remaining - share, 2)
            it.tax_amount = share
            it.total_including_tax = it.total_excluding_tax
            it.total_excluding_tax = round(it.total_excluding_tax - share, 2)
            it.flags.append("tax_inclusive_split")
        line_sum = round(sum(it.total_excluding_tax for it in items), 2)
        s.subtotal = line_sum
        s.sources["subtotal"] = "derived"
        charge_inside = True            # the bill charge is inside those lines too
        checks.append(Check("tax_inside_printed_total", True,
                            f"lines sum to the printed total {s.total_payable:.2f} with "
                            f"{tax_total:.2f} tax printed — lines read as tax-inclusive"))
    if s.tax_inclusive and rate and items:
        for it in items:
            gross_incl = it.total_excluding_tax
            net = round(gross_incl / (1 + rate / 100.0), 2)
            it.tax_amount = round(gross_incl - net, 2)
            it.total_excluding_tax = net
            it.tax_rate = rate
            it.total_including_tax = gross_incl
            it.flags.append("tax_inclusive_split")
        line_sum = round(sum(it.total_excluding_tax for it in items), 2)
        if s.subtotal is not None:
            s.subtotal = line_sum  # printed/derived subtotal was inclusive; LHDN wants exclusive
        if tax_total is None or tax_total == 0.0:
            tax_total = round(sum(it.tax_amount for it in items), 2)
            s.total_tax_amount = tax_total
            s.sources["total_tax_amount"] = "derived"

    # 4. Total excluding tax = subtotal - bill discount + bill charges ───
    if s.subtotal is not None:
        add_charge = 0.0 if charge_inside else s.charge_amount
        s.total_excluding_tax = round(s.subtotal - s.discount_amount + add_charge, 2)
        # It is a printed number only when nothing was taken off or added:
        # then it IS the printed subtotal. Otherwise it was worked out.
        s.sources["total_excluding_tax"] = "printed" if (
            s.sources.get("subtotal") == "printed" and not s.discount_amount and not add_charge) else "derived"

    # 5. Tax ────────────────────────────────────────────────────────────
    if tax_total is None and s.total_payable is not None and s.total_excluding_tax is not None:
        gap = round(s.total_payable - s.total_excluding_tax - s.rounding_amount, 2)
        if abs(gap) <= 0.011:
            tax_total = 0.0
            s.total_tax_amount = 0.0
            s.sources["total_tax_amount"] = "derived"
        elif tax_evidence and gap > 0:
            tax_total = gap
            s.total_tax_amount = gap
            s.sources["total_tax_amount"] = "derived"
            s.confidence["total_tax_amount"] = 60.0
            checks.append(Check("tax_derived_from_gap", True, f"tax = payable - excl - rounding = {gap:.2f}"))
        else:
            checks.append(Check("unexplained_gap", False,
                                f"payable {s.total_payable:.2f} - excl {s.total_excluding_tax:.2f} - rounding "
                                f"{s.rounding_amount:.2f} = {gap:.2f} with no tax line — items may be missing"))
            s.confidence["subtotal"] = min(s.confidence.get("subtotal", 70.0), 40.0)

    # 6. Allocate bill-level tax to lines (LHDN needs tax per line) ─────
    goods_tax = round((tax_total or 0.0) - charge_tax, 2)
    if items and goods_tax > 0 and not any(it.tax_amount > 0 for it in items):
        tax_total_goods = goods_tax
        code = goods_lines[0].type_code if goods_lines else "02"
        if code == "SST":
            # Malaysian SST: service tax is 6 % / 8 %, sales tax 5 % / 10 %.
            if rate in (6.0, 8.0):
                code = "02"
            elif rate in (5.0, 10.0):
                code = "01"
            else:
                code = "02" if any(_looks_like_service(it.description) for it in items) else "01"
        # taxable lines: everything unless a Z/E/ZRL flag says otherwise
        taxable = [it for it in items if not any(f in ("taxflag:Z", "taxflag:ZRL", "taxflag:E", "taxflag:ZR", "taxflag:ES")
                                                  for f in it.flags)]
        base = sum(it.total_excluding_tax for it in taxable) or 1.0
        if rate is None and base > 0:
            rate = _snap_rate(100.0 * tax_total_goods / base)
        remaining = tax_total_goods
        for k, it in enumerate(taxable):
            if k == len(taxable) - 1:
                share = round(remaining, 2)
            else:
                share = round(tax_total_goods * it.total_excluding_tax / base, 2)
                remaining = round(remaining - share, 2)
            it.tax_amount = share
            it.tax_rate = rate
            it.tax_type_code = code
            it.flags.append("tax_allocated_from_bill")
        for it in items:
            if it not in taxable:
                it.tax_type_code = "E"
                it.tax_rate = 0.0
    for it in items:
        if it.tax_amount == 0 and it.tax_rate in (None, 0.0):
            it.tax_type_code = it.tax_type_code if it.tax_type_code in ("E",) else "06"
            it.tax_rate = 0.0
        elif it.tax_amount > 0 and it.tax_type_code in ("06", "SST"):
            it.tax_type_code = "02" if _looks_like_service(it.description) else "01"
        it.total_including_tax = round(it.total_excluding_tax + it.tax_amount, 2)
        if it.tax_rate is None and it.subtotal:
            it.tax_rate = round(100.0 * it.tax_amount / max(it.total_excluding_tax, 0.01), 2)

    if items and any(it.tax_amount > 0 for it in items):
        lt = round(sum(it.tax_amount for it in items), 2)
        if tax_total is None:
            s.total_tax_amount = lt
            s.sources["total_tax_amount"] = "derived"
        elif not _close(lt + charge_tax, tax_total, 0.02):
            checks.append(Check("line_tax_equals_bill_tax", False, f"sum(line tax)={lt:.2f} vs bill tax={tax_total:.2f}"))
    if s.total_tax_amount is None:
        s.total_tax_amount = 0.0 if items and s.total_payable is not None and _close(
            s.total_payable, (s.total_excluding_tax or 0) + s.rounding_amount, 0.011) else None

    # 7. Total payable ──────────────────────────────────────────────────
    if s.total_excluding_tax is not None:
        expected = round(s.total_excluding_tax + (s.total_tax_amount or 0.0) + s.rounding_amount, 2)
        s.total_including_tax = round(s.total_excluding_tax + (s.total_tax_amount or 0.0), 2)
        if s.total_payable is None:
            s.total_payable = expected
            s.sources["total_payable"] = "derived"
            s.confidence["total_payable"] = 65.0
        else:
            ok = _close(s.total_payable, expected, 0.011)
            checks.append(Check("excl_plus_tax_plus_rounding_equals_payable", ok,
                                f"{s.total_excluding_tax:.2f} + {s.total_tax_amount or 0:.2f} + {s.rounding_amount:.2f} "
                                f"= {expected:.2f} vs payable {s.total_payable:.2f}"))
            if ok:
                for k in ("subtotal", "total_excluding_tax", "total_tax_amount", "total_payable"):
                    s.confidence[k] = max(s.confidence.get(k, 90.0), 96.0)
            else:
                # A rounding line that was not printed explains a ≤ 0.05 gap.
                gap = round(s.total_payable - (s.total_excluding_tax + (s.total_tax_amount or 0.0)), 2)
                if abs(gap) <= 0.05 and s.sources.get("rounding_amount") != "printed":
                    s.rounding_amount = gap
                    s.sources["rounding_amount"] = "derived"
                    checks[-1] = Check(checks[-1].name, True, checks[-1].detail + f" (implied rounding {gap:+.2f})")
                else:
                    for k in ("total_excluding_tax", "total_tax_amount", "total_payable"):
                        s.confidence[k] = min(s.confidence.get(k, 90.0), 60.0)
    if s.paid_amount is not None and s.total_payable is not None and s.change_amount is not None:
        ok = _close(s.paid_amount - s.change_amount, s.total_payable, 0.011)
        checks.append(Check("paid_minus_change_equals_payable", ok,
                            f"{s.paid_amount:.2f} - {s.change_amount:.2f} vs {s.total_payable:.2f}"))
    for k in ("subtotal", "total_excluding_tax", "total_tax_amount", "total_payable", "rounding_amount"):
        s.confidence.setdefault(k, 90.0 if s.sources.get(k) == "printed" else 70.0)
    return checks


# Malaysian rates: sales tax 5 % / 10 %, service tax 6 % / 8 %, old GST 6 %.
_LEGAL_RATES = (5.0, 6.0, 8.0, 10.0)


def _snap_rate(r: float) -> float:
    """
    A rate worked out as tax / base carries the cents' rounding: 0.29 / 4.90
    is 5.92 %. Snap to the legal rate it is within half a point of. A result
    nowhere near any legal rate is kept as computed — it means the base is
    wrong, and showing 0.06 % beats inventing 6 %.
    """
    near = min(_LEGAL_RATES, key=lambda x: abs(x - r))
    return near if abs(near - r) <= 0.5 else round(r, 2)


def _looks_like_service(desc: str) -> bool:
    return bool(re.search(r"\b(fee|service|svc|consult|subscription|rental|repair|maintenance|labour|labor|"
                          r"charge|installation|training|course|membership|hosting|design|cleaning|delivery)\b",
                          desc, re.I))


def _try_repair_items(items: list[LineItem], subtotal: float, checks: list[Check]) -> None:
    """
    Sum of lines ≠ subtotal.  Try the two most common single-line OCR
    failures, and accept a repair only if it makes the receipt add up
    EXACTLY — otherwise leave the numbers alone and flag them.

      a. one line's amount lost its decimal point ("6291" for "62.91"), or
      b. one line's printed amount is wrong but qty*price(-discount) is right.
    """
    total = round(sum(it.total_excluding_tax for it in items), 2)
    diff = round(subtotal - total, 2)
    for it in items:
        alt = round(it.subtotal - it.discount_amount + it.charge_amount, 2)
        if _close(round(total - it.total_excluding_tax + alt, 2), subtotal, 0.011) and not _close(alt, it.total_excluding_tax):
            checks.append(Check("repaired_line_amount", True,
                                f"line {it.line_number}: {it.total_excluding_tax:.2f} -> {alt:.2f} (qty*price-discount) makes subtotal match"))
            it.total_excluding_tax = alt
            it.flags.append("amount_repaired_from_qty_x_price")
            it.confidence = min(it.confidence, 75.0)
            return
    # unresolved: flag the line(s) whose qty*price disagrees with the amount
    for it in items:
        if "amount_far_from_qty_x_price" in it.flags:
            it.confidence = min(it.confidence, 50.0)
    checks.append(Check("items_sum_mismatch_unresolved", False,
                        f"difference {diff:+.2f}; possible missing/misread line"))
