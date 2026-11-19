"""A colon OCR reads as its own word must not hide the label in front of it.

"Invoice No : INV-2025-0412" with ":" as a separate word used to stop the
search for the label, so the learner anchored the number to the page title
far above it, and on the next invoice read the "Terms : 30" row instead."""
from app.ocr import Word
from app.learning import _left_anchor


def _w(t, x, y=285, h=26):
    return Word(t, 98.0, x, y, 12 * len(t), h)


def test_label_found_across_a_lone_colon():
    inv, no, colon, val = _w("Invoice", 703), _w("No", 790), _w(":", 883), _w("INV-2025-0412", 904)
    words = [(w, 0) for w in (inv, no, colon, val)]
    got = _left_anchor([val], words)
    assert [w.text for w in got] == ["Invoice", "No"]


def test_label_still_found_without_a_colon():
    inv, no, val = _w("Invoice", 703), _w("No", 790), _w("INV-2025-0412", 840)
    got = _left_anchor([val], [(w, 0) for w in (inv, no, val)])
    assert [w.text for w in got] == ["Invoice", "No"]


def test_a_value_word_is_still_not_a_label():
    amt, colon, val = _w("30", 700), _w(":", 760), _w("Days", 790)
    assert _left_anchor([val], [(w, 0) for w in (amt, colon, val)]) is None
