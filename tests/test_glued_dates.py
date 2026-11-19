"""
OCR often drops the space between a label and the date printed after it
("Tarikh Bil19/04/2025"), or between a date and the time ("25/08/20261:57").
The date must still be read. Names and numbers are fictional.

    python -m pytest -q tests/test_glued_dates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import _unglue_datetime, extract_all  # noqa: E402
from tests.helpers import build, right  # noqa: E402


@pytest.mark.parametrize("raw, fixed", [
    ("Tarikh Bil19/04/2025", "Tarikh Bil 19/04/2025"),
    ("Date:05.04.25", "Date: 05.04.25"),
    ("25/08/20261:57:05PM", "25/08/2026 1:57:05PM"),
    ("Tarikh 19/04/2025", "Tarikh 19/04/2025"),        # already spaced: unchanged
    ("Ruj. Kami HT/0915", "Ruj. Kami HT/0915"),        # not a date: unchanged
])
def test_unglue(raw, fixed):
    assert _unglue_datetime(raw) == fixed


def test_a_date_glued_to_its_label_is_read():
    r = build([
        [("PERNIAGAAN CONTOH ENTERPRISE", 300)],
        [("Ruj. Kami", 740), ("HT/0915", 860)],
        [("Tarikh", 740), ("Bil19/04/2025", 815)],
        [("Perkara", 80), ("Jumlah", 1100)],
        [("Rambutan (kg)", 80), right("117.00", 1150)],
        [("JUMLAH", 700), right("117.00", 1150)],
    ], page_width=1240)
    assert extract_all(r)["fields"]["issue_date"]["value"] == "2025-04-19"
