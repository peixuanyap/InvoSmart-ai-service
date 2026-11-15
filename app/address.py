"""
Addresses: recognising an address line, and splitting an address into the
parts LHDN asks for (address lines, postcode, city, state code, country code).

    parse("12 Jalan Contoh, Taman Maju, 47300 Petaling Jaya, Selangor")
      -> {"lines": ["12 Jalan Contoh", "Taman Maju", "47300 Petaling Jaya", "Selangor"],
          "postcode": "47300", "city": "Petaling Jaya", "state": "Selangor",
          "state_code": "10", "state_from": "printed",
          "country": "Malaysia", "country_code": "MYS"}

Which lines ARE an address is decided in extract.py (under the supplier's
name, in the "Bill to" block, under "Ship to"); this module only reads them.

State codes are LHDN's (01 Johor … 16 Putrajaya, 17 not applicable), country
codes ISO 3166 alpha-3, which MyInvois uses. A state that is not printed is
inferred from a Malaysian postcode and marked `state_from: "postcode"`, so the
review screen can ask the user to confirm it.
"""
from __future__ import annotations

import re

# LHDN state codes; every way a state is commonly printed.
STATES = [
    ("01", "Johor", ["johor", "johor bahru state", "johore"]),
    ("02", "Kedah", ["kedah"]),
    ("03", "Kelantan", ["kelantan"]),
    ("04", "Melaka", ["melaka", "malacca"]),
    ("05", "Negeri Sembilan", ["negeri sembilan", "n sembilan", "n. sembilan", "negri sembilan"]),
    ("06", "Pahang", ["pahang"]),
    ("07", "Pulau Pinang", ["pulau pinang", "penang", "p pinang", "p. pinang"]),
    ("08", "Perak", ["perak"]),
    ("09", "Perlis", ["perlis"]),
    ("10", "Selangor", ["selangor", "selangor darul ehsan"]),
    ("11", "Terengganu", ["terengganu", "trengganu"]),
    ("12", "Sabah", ["sabah"]),
    ("13", "Sarawak", ["sarawak"]),
    ("14", "Wilayah Persekutuan Kuala Lumpur", ["wilayah persekutuan kuala lumpur", "w.p. kuala lumpur",
                                                 "wp kuala lumpur", "kuala lumpur"]),
    ("15", "Wilayah Persekutuan Labuan", ["wilayah persekutuan labuan", "w.p. labuan", "wp labuan", "labuan"]),
    ("16", "Wilayah Persekutuan Putrajaya", ["wilayah persekutuan putrajaya", "w.p. putrajaya",
                                              "wp putrajaya", "putrajaya"]),
]
NOT_APPLICABLE = "17"
_STATE_FORMS = sorted(((form, code, name) for code, name, forms in STATES for form in forms),
                      key=lambda t: -len(t[0]))

COUNTRIES = [
    ("MYS", "Malaysia", ["malaysia"]),
    ("SGP", "Singapore", ["singapore"]),
    ("IDN", "Indonesia", ["indonesia"]),
    ("THA", "Thailand", ["thailand"]),
    ("BRN", "Brunei", ["brunei", "brunei darussalam"]),
    ("CHN", "China", ["china", "p.r.c.", "prc"]),
    ("HKG", "Hong Kong", ["hong kong"]),
    ("JPN", "Japan", ["japan"]),
    ("IND", "India", ["india"]),
    ("AUS", "Australia", ["australia"]),
    ("GBR", "United Kingdom", ["united kingdom", "u.k.", "england"]),
    ("USA", "United States", ["united states", "u.s.a.", "usa"]),
]

# First two digits of a Malaysian postcode -> state code. Used only when the
# state itself is not printed (reported as state_from = "postcode").
_POSTCODE_STATE = [
    ((1, 2), "09"), ((5, 9), "02"), ((10, 14), "07"), ((15, 18), "03"), ((20, 24), "11"),
    ((25, 28), "06"), ((30, 36), "08"), ((39, 39), "06"), ((40, 48), "10"), ((49, 49), "06"),
    ((50, 60), "14"), ((62, 62), "16"), ((63, 68), "10"), ((69, 69), "06"), ((70, 73), "05"),
    ((75, 78), "04"), ((79, 86), "01"), ((87, 87), "15"), ((88, 91), "12"), ((93, 98), "13"),
]

_STREET = re.compile(
    r"\b(st|street|rd|road|ave|avenue|lane|ln|blvd|boulevard|drive|dr|way|place|pl|"
    r"jalan|jln|j[l1i]n|lorong|lrg|persiaran|psrn|lebuh|lebuhraya|taman|tmn|kampung|kg|wisma|menara|"
    r"blok|block|bangunan|bgn|plaza|kompleks|complex|tingkat|floor|level|lot|unit|suite|seksyen|"
    r"bandar|pusat|industrial|perindustrian|park)\b\.?", re.I)
_NOT_ADDRESS_START = re.compile(
    r"\s*(tel|phone|fax|h/?p|mobile|e-?mail|invoice|inv|receipt|resit|date|tarikh|due|pay\s*by|reg|co\.?\s*no|"
    r"company\s*no|roc|brn|sst|gst|tin|account|acc|bank|attn|attention|ic|nric|id)\b", re.I)
_POSTCODE = re.compile(r"(?<![\d-])(\d{5})(?![\d-])")
_ANY_POSTCODE = re.compile(r"(?<![\d-])(\d{4,6})(?![\d-])")
# Towns whose name contains a state's: the state is NOT cut out of these.
_CITY_NAMED_LIKE_A_STATE = {"johor bahru", "kuala lumpur", "putrajaya", "labuan", "melaka", "kuala terengganu",
                            "kuala kedah", "kuala perlis", "kuala pahang", "pulau pinang", "kota kinabalu"}


def state_of(text: str) -> tuple[str, str] | None:
    """(code, name) of a Malaysian state printed in `text`, longest form first."""
    t = " " + re.sub(r"\s+", " ", text.lower()) + " "
    for form, code, name in _STATE_FORMS:
        if re.search(r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", t):
            return code, name
    return None


def country_of(text: str) -> tuple[str, str] | None:
    t = " " + text.lower() + " "
    for code, name, forms in COUNTRIES:
        if any(re.search(r"(?<![a-z])" + re.escape(f) + r"(?![a-z])", t) for f in forms):
            return code, name
    return None


def looks_like_address(text: str) -> bool:
    """
    Is this one printed line part of a postal address? A street word with a
    number ("12 Jalan Contoh", "123 Anywhere St."), a postcode with a town
    ("47300 Petaling Jaya"), a Malaysian state, or a comma-separated run.
    Labels ("Tel:", "Invoice No.", "Account No:") and e-mails never are.
    """
    t = text.strip()
    if not re.search(r"[A-Za-z]{2}", t) or re.search(r"@|https?://|www\.", t, re.I):
        return False
    if _NOT_ADDRESS_START.match(t):
        return False
    from .items import ADDRESS_LIKE
    if ADDRESS_LIKE.search(t):
        return True
    if _POSTCODE.search(t) and re.search(r"[A-Za-z]{3}", t):
        return True
    if _STREET.search(t) and re.search(r"\d", t):
        return True
    return bool(state_of(t) or country_of(t))


def continues_address(text: str, so_far: list[str] | None = None) -> bool:
    """A line that ends an address already begun: a town or state on its own
    ("CHERAS", "Selangor Darul Ehsan", "Any City, ST 12345"). Once the address
    has its postcode, only a state or a country may follow; an amount never."""
    t = text.strip()
    if re.search(r"\d[\d,]*\.\d{2}\b", t):
        return False                                    # a price: the item table, not an address
    if so_far and any(_POSTCODE.search(x) or _ANY_POSTCODE.search(x) and re.search(r"[A-Z]{2}\s+\d", x)
                      for x in so_far):
        return bool((state_of(t) or country_of(t)) and len(t.split()) <= 4 and not re.search(r"\d", t))
    if looks_like_address(t):
        return True
    if ":" in t or re.search(r"\d{6,}", t) or _NOT_ADDRESS_START.match(t):
        return False
    return 1 <= len(t.split()) <= 4 and bool(re.fullmatch(r"[A-Za-z][A-Za-z .'\-,]*", t))


def parse(value: str | None) -> dict:
    """The parts of an address (see the module note). Every key is always present."""
    out = {"lines": [], "postcode": None, "city": None, "state": None, "state_code": None,
           "state_from": None, "country": None, "country_code": None}
    if not value:
        return out
    segs = [s.strip(" ,") for s in re.split(r"\s*(?:,|\n)\s*", str(value)) if s.strip(" ,")]
    out["lines"] = segs
    text = ", ".join(segs)

    st = state_of(text)
    co = country_of(text)
    m = None
    for m in _POSTCODE.finditer(text):
        pass                                        # the LAST 5-digit number is the postcode
    if m:
        out["postcode"] = m.group(1)
    elif co and co[0] != "MYS":
        for m in _ANY_POSTCODE.finditer(text):
            pass                                    # Singapore 238826, a 4-digit code …
        out["postcode"] = m.group(1) if m else None

    # City: what sits beside the postcode in its segment ("47300 Petaling Jaya"),
    # minus the state; failing that, the segment before the postcode's
    # ("Any City, ST 12345").
    if out["postcode"]:
        k = next(i for i, s in enumerate(segs) if out["postcode"] in s)
        rest = re.sub(r"\s+", " ", segs[k].replace(out["postcode"], " ")).strip(" ,.-")
        if st and rest.lower() not in _CITY_NAMED_LIKE_A_STATE:
            for f, c, _ in _STATE_FORMS:                     # "47300 Petaling Jaya Selangor": drop the state
                if c == st[0] and rest.lower().endswith(" " + f):
                    rest = rest[:-len(f)].strip(" ,.-")
                    break
            if rest.lower() in {f for f, c, _ in _STATE_FORMS if c == st[0]}:
                rest = ""                                    # the segment is only the state
        if co and co[0] != "MYS" and rest.lower() == co[1].lower():
            rest = ""
        if re.search(r"[A-Za-z]{3}", rest) and not re.fullmatch(r"[A-Z]{2}", rest):
            out["city"] = rest
        elif k > 0 and not _STREET.search(segs[k - 1]) and not re.search(r"\d", segs[k - 1]):
            out["city"] = segs[k - 1]
            if re.fullmatch(r"[A-Z]{2}", rest):
                out["state"] = rest                  # "ST 12345": a foreign state abbreviation, as printed

    if st:
        out["state_code"], out["state"], out["state_from"] = st[0], st[1], "printed"
        co = co or ("MYS", "Malaysia")
    elif out["postcode"] and (co is None or co[0] == "MYS"):
        pc = int(out["postcode"][:2])
        code = next((c for (lo, hi), c in _POSTCODE_STATE if lo <= pc <= hi), None)
        if code and (co or _looks_malaysian(text)):
            out["state_code"] = code
            out["state"] = next(n for c, n, _ in STATES if c == code)
            out["state_from"] = "postcode"
            co = co or ("MYS", "Malaysia")
    if co:
        out["country_code"], out["country"] = co
        if co[0] != "MYS" and out["state_code"] is None:
            out["state_code"] = NOT_APPLICABLE
    return out


def _looks_malaysian(text: str) -> bool:
    """Malaysian street words: without them a 5-digit number may be a US ZIP code."""
    return bool(re.search(r"\b(jalan|jln|lorong|taman|tmn|persiaran|kampung|kg|lebuh|bandar|seksyen|wisma|"
                          r"menara|bangunan)\b", text, re.I))
