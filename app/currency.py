"""
The currencies a receipt can be printed in, in ONE place.

Three parts of the service need the same list, and used to keep their own:

  * items.py     reads "RM12.50", "$80", "€1,250", "¥3,000" as amounts;
  * extract.py   decides the currency field (MYR, USD, EUR …);
  * annotate.py  boxes the symbol the currency was read from.

Each entry: ISO code, the ways it is printed in front of an amount (most
specific first, so "S$" is tried before "$"), and the confidence when only a
symbol was seen. A symbol shared by two currencies gets a lower confidence:
"$" is several dollars, "¥" is both yen and yuan, so the user checks it.
"""
from __future__ import annotations

import re

#            code   printed as                    confidence from a symbol alone
CURRENCIES = [
    ("MYR", ("RM", "MYR"), 90),
    ("USD", ("US$", "USD"), 85),
    ("SGD", ("S$", "SGD"), 85),
    ("AUD", ("A$", "AUD"), 85),
    ("HKD", ("HK$", "HKD"), 85),
    ("NZD", ("NZ$", "NZD"), 85),
    ("CAD", ("C$", "CAD"), 85),
    ("BND", ("B$", "BND"), 85),
    ("TWD", ("NT$", "TWD"), 85),
    ("EUR", ("€", "EUR"), 85),
    ("GBP", ("£", "GBP"), 85),
    ("CNY", ("RMB", "CNY", "CN¥"), 85),
    ("JPY", ("JPY", "¥", "￥"), 70),        # "¥" alone is also used for yuan
    ("THB", ("฿", "THB"), 85),
    ("IDR", ("Rp", "IDR"), 85),
    ("PHP", ("₱", "PHP"), 85),
    ("INR", ("₹", "INR", "Rs"), 85),
    ("KRW", ("₩", "KRW"), 85),
    ("VND", ("₫", "VND"), 85),
    ("CHF", ("CHF",), 85),
    ("USD", ("$",), 65),                    # a bare "$": usually US dollars, but could be S$, A$ …
]

# Every symbol / code that can sit in front of an amount, longest first so a
# regex alternation tries "US$" before "$" and "HK$" before "$".
PREFIXES: list[str] = sorted({p for _, ps, _ in CURRENCIES for p in ps}, key=len, reverse=True)
PREFIX_RE = "(?:" + "|".join(re.escape(p) for p in PREFIXES) + ")"

# Characters OCR must keep (ocr.py drops other non-Latin glyphs as noise).
SYMBOL_CHARS = "".join(sorted({ch for p in PREFIXES for ch in p if ord(ch) > 127}))


def printed_forms(code: str) -> tuple[str, ...]:
    """How this currency is printed: "USD" -> ("US$", "USD", "$")."""
    out: list[str] = []
    for c, ps, _ in CURRENCIES:
        if c == code.upper():
            out += [p for p in ps if p not in out]
    return tuple(out) or (code.upper(),)


def _symbol_pattern(p: str) -> re.Pattern:
    """A printed form, as it must appear to count: a letter form as a word of
    its own ("RMB 80"), a two-letter one only in front of a number ("Rp50.000",
    "Rs. 120"), "US$"/"HK$" not inside a longer word, a symbol anywhere."""
    if p.isalpha():
        tail = r"\.?\s?(?=\d)" if len(p) == 2 else r"(?![A-Za-z])"
        return re.compile(r"(?<![A-Za-z])" + re.escape(p) + tail)
    if p[0].isalpha():                                  # "US$ 80", "HK$10"
        return re.compile(r"(?<![A-Za-z])" + re.escape(p) + r"(?=\s?\d)")
    # a bare symbol beside a number: "$957", "€ 12", "12,50 €"
    return re.compile(re.escape(p) + r"(?=\s?\d)|(?<=\d)\s?" + re.escape(p))


def detect(text: str) -> tuple[str, float] | None:
    """
    The currency of a page's text: (code, confidence), or None.

    An ISO code printed anywhere ("Total USD 80.00") beats a symbol; MYR wins
    whenever it is printed at all (a Malaysian receipt may quote another
    currency once, for a foreign card). A two-letter form ("Rp", "Rs", "RM")
    only counts in front of a number.
    """
    up = text.upper()
    if "MYR" in up or re.search(r"(?<![A-Z])RM\s*\d|\bRM\b", up):
        return "MYR", 90.0
    for code, _, _ in CURRENCIES:
        if code != "MYR" and re.search(r"\b" + code + r"\b", up):
            return code, 85.0
    for code, forms, conf in CURRENCIES:
        for p in forms:
            if p == code:
                continue                                # the codes were checked above
            if _symbol_pattern(p).search(text):
                return code, float(conf)
    return None
