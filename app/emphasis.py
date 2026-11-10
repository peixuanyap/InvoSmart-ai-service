"""
Visual emphasis: bold and large text.

A receipt shouts the two things a reader must find: who is selling (the
company name, bold, often larger) and what to pay (the total, bold, usually
the largest number on the page). Neither OCR engine reports font weight, so
it is measured here, and only where the measurement can be trusted:

  * PDF text layer -> the font itself says so (PyMuPDF span flag / a font
    named "...-Bold", "...Black", "...Semibold").  Exact.
  * screenshot / rendered page (quality.is_digital) -> stroke width measured
    from the pixels.  Clean anti-aliased glyphs make this reliable: on the
    Shopee screenshot every bold word measured >= 1.18 x the page's typical
    stroke and every regular word <= 1.08.
  * phone photo -> NOT measured.  Blur, low light and thermal print thicken
    regular text: on the Caring and Hyatt photos the "boldest" words were
    "are", "can" and the small print, so a photo keeps weight = None and
    only its text size is used.

The value stored on each Word is `weight`: its stroke width relative to the
page's median (1.0 = typical, >= BOLD_AT = bold or large-and-heavy), or None
when unknown.  Stroke width grows with font size as well as with weight, so
it measures EMPHASIS, which is what matters — a large regular "RM 780.00"
and a bold "Total Paid" are both the page pointing at the answer.

Emphasis is only ever a tie-break or a small bonus.  Receipts also bold the
word TOTAL, the title "TAX INVOICE", table headers, labels such as
"Customer Name:", and restatements such as Shopee's "Total inclusive of
service tax 5.19".  Labels, structure and the arithmetic checks decide;
emphasis settles what they leave open.
"""
from __future__ import annotations

import re

import numpy as np

BOLD_AT = 1.15            # weight at or above this reads as emphasised
PDF_BOLD_WEIGHT = 1.3     # weight given to a word whose PDF font is bold
_MIN_WORDS = 12           # fewer measurable words than this: no reliable page median
_UPSCALE = 3              # measure on a 3x crop so thin strokes are not quantised to 1-2 px
_RE_PDF_BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demibold|demi\b|[-,]bd\b|extrabold", re.I)


def pdf_span_is_bold(span: dict) -> bool:
    """PyMuPDF span: flag bit 4 (value 16) is bold; some fonts only say so in their name."""
    return bool(int(span.get("flags", 0)) & 16) or bool(_RE_PDF_BOLD_FONT.search(span.get("font", "") or ""))


def _stroke_width(crop: np.ndarray) -> float | None:
    """Mean stroke width of the ink in a word crop: 2 x area / perimeter.

    For a thin stroke of length L and width s, area ~ L*s and perimeter ~ 2L,
    so 2A/P ~ s.  It is continuous (no pixel quantisation, unlike reading a
    distance transform) and needs no skeletonisation."""
    import cv2
    if crop.size < 30 or min(crop.shape[:2]) < 4:
        return None
    big = cv2.resize(crop, None, fx=_UPSCALE, fy=_UPSCALE, interpolation=cv2.INTER_CUBIC)
    _, ink = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    share = float((ink > 0).mean())
    if not 0.03 < share < 0.75:              # blank crop, or a filled box / logo
        return None
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter < 10:
        return None
    return 2.0 * float((ink > 0).sum()) / perimeter / _UPSCALE


def measure_image(image: np.ndarray, words: list) -> bool:
    """Set `weight` on every measurable word of a DIGITAL image. Returns True
    if the page was measured; on a photo (or too few words) nothing is set."""
    import cv2

    from .quality import is_digital
    if image is None or not words or not is_digital(image):
        return False
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    H, W = grey.shape[:2]
    raw: list[tuple[object, float]] = []
    for w in words:
        if len(re.sub(r"[^A-Za-z0-9]", "", w.text)) < 2:   # punctuation and single glyphs are too noisy
            continue
        x0, y0 = max(int(w.x), 0), max(int(w.y), 0)
        x1, y1 = min(int(w.x + w.w), W), min(int(w.y + w.h), H)
        if x1 <= x0 or y1 <= y0:
            continue
        sw = _stroke_width(grey[y0:y1, x0:x1])
        if sw is not None:
            raw.append((w, sw))
    if len(raw) < _MIN_WORDS:
        return False
    median = float(np.median([sw for _, sw in raw])) or 1.0
    for w, sw in raw:
        w.weight = round(sw / median, 3)
    return True


def line_weight(line) -> float | None:
    """Letter-weighted weight of a line's measured words, None if none were measured."""
    pairs = [(w.weight, len(w.text)) for w in line.words if getattr(w, "weight", None) is not None]
    if not pairs:
        return None
    total = sum(n for _, n in pairs)
    return sum(v * n for v, n in pairs) / total


def is_emphasised(line, part: str = "text") -> bool:
    """Is the line (its words, or only its text words / its value) visibly heavy?"""
    if part == "text":
        words = [w for w in line.words if re.search(r"[A-Za-z]{2}", w.text)]
    else:
        words = [w for w in line.words if re.search(r"\d", w.text)][-1:]
    vals = [w.weight for w in words if getattr(w, "weight", None) is not None]
    return bool(vals) and float(np.median(vals)) >= BOLD_AT


def value_word(line):
    """The rightmost word carrying a digit: where a summary line prints its amount."""
    return next((w for w in reversed(line.words) if re.search(r"\d", w.text)), None)


def money_height(result) -> float:
    """Median height of the amounts on the page: the yardstick for 'large'."""
    hs = [w.h for w in result.words if re.fullmatch(r"-?\(?(rm|myr)?\s*\d[\d,]*\.\d{2}\)?", w.text, re.I)]
    return float(np.median(hs)) if hs else float(np.median([w.h for w in result.words] or [1.0]))


def value_emphasis(line, base_h: float) -> float:
    """How loudly the line prints its amount: size of the value relative to the
    page's typical amount, times its weight when known. 1.0 = ordinary."""
    w = value_word(line)
    if w is None or base_h <= 0:
        return 1.0
    size = w.h / base_h
    weight = w.weight if getattr(w, "weight", None) is not None else 1.0
    return round(size * weight, 3)
