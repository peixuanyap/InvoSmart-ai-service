"""
Build an OcrResult from a textual layout so parser behaviour can be tested
without an image or an OCR engine.

A receipt is given as a list of rows.  A row is either a plain string (one
fragment starting at x=40) or a list of (text, x) fragments, in pixels on a
notional 800 px wide page.  Each fragment is split into tokens exactly the
way the OCR layer splits a detector box.
"""
from __future__ import annotations

from app.ocr import OcrResult, Word, group_into_lines

CHAR_W = 9
LINE_H = 22


def build(rows, page_width: int = 800) -> OcrResult:
    words: list[Word] = []
    y = 20
    frag = 0
    for row in rows:
        frags = [(row, 40)] if isinstance(row, str) else row
        for text, x in frags:
            cursor = x
            for tok in text.split():
                w = CHAR_W * len(tok)
                words.append(Word(tok, 98.0, cursor, y, w, LINE_H - 4, frag))
                cursor += w + CHAR_W
            frag += 1
        y += LINE_H + 8
    lines = group_into_lines(words)
    return OcrResult(words=words, lines=lines, mean_conf=98.0,
                     raw_text="\n".join(l.text for l in lines), engine="fixture",
                     page_width=page_width, page_height=y)


def R(*frags):
    """Right-aligned helper: R(('desc', 40), ('1', 420), ('189.00', 560), ('189.00', 700))"""
    return list(frags)


def right(text: str, right_edge: int) -> tuple[str, int]:
    """Place a fragment so that its right edge lands on `right_edge`."""
    return (text, right_edge - CHAR_W * len(text))


_MONEY = __import__("re").compile(r"^\(?-?[\d,]+\.\d{2}\)?$")
_QTY = __import__("re").compile(r"^\d{1,3}x?$")


def build_lines(lines: list[str], page_width: int = 820) -> OcrResult:
    """
    Lay plain receipt text out the way RapidOCR returns a thermal receipt: text
    from the left margin, the trailing amounts right-aligned into columns, and a
    quantity just left of them. Lets a test reproduce the LINE STRUCTURE of a
    real OCR run from its raw_text without needing the image or the engine.
    """
    words: list[Word] = []
    y = 30
    for line in lines:
        toks = line.split()
        tail = []
        while toks and _MONEY.match(toks[-1]) and len(tail) < 3:
            tail.insert(0, toks.pop())
        qty = toks.pop() if len(tail) >= 2 and toks and _QTY.match(toks[-1]) else None
        x = 30
        for t in toks:
            words.append(Word(t, 98.0, x, y, CHAR_W * len(t), LINE_H - 4))
            x += CHAR_W * (len(t) + 1)
        for edge, t in zip((790, 650, 540), reversed(tail)):
            words.append(Word(t, 98.0, edge - CHAR_W * len(t), y, CHAR_W * len(t), LINE_H - 4))
        if qty:
            words.append(Word(qty, 98.0, 470, y, CHAR_W * len(qty), LINE_H - 4))
        y += LINE_H + 8
    lines_ = group_into_lines(words)
    return OcrResult(words=words, lines=lines_, mean_conf=98.0,
                     raw_text="\n".join(l.text for l in lines_), engine="fixture",
                     page_width=page_width, page_height=y)
