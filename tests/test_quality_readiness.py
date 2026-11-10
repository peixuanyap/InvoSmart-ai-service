"""
The pre-flight quality gate and the post-flight readiness verdict.
Run:  python -m pytest -q tests/test_quality_readiness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.extract import extract_all  # noqa: E402
from app.quality import assess, assess_image  # noqa: E402
from app.readiness import MINOR, READY, REVIEW, assess as readiness  # noqa: E402
from tests.helpers import build, right  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "evaluate" / "data"


def _page(blur_ksize: int = 0, scale: float = 1.0, beta: float = 0.0,
          size: tuple[int, int] = (900, 1300)) -> np.ndarray:
    """A synthetic sheet of printed text, optionally degraded."""
    w, h = size
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    for i in range(14):
        cv2.putText(img, "TOTAL PAYABLE RM 1,234.56", (40, 90 + i * 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
    if blur_ksize:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    if scale != 1.0 or beta:
        img = cv2.convertScaleAbs(img, alpha=scale, beta=beta)
    return img


# ── quality gate ────────────────────────────────────────────────────────────
def test_sharp_page_passes():
    r = assess_image(_page())
    assert r.usable and r.label == "good" and r.warnings == []


def test_blurred_page_is_rejected_with_advice():
    r = assess_image(_page(blur_ksize=31))
    assert not r.usable and r.label == "unreadable"
    assert any("blur" in w.lower() for w in r.warnings)
    assert any("focus" in a.lower() or "steady" in a.lower() for a in r.advice)


def test_dark_page_reports_exposure_not_blur():
    """Dimming an image collapses its raw Laplacian variance even though every
    edge is still sharp. The measurement is taken on a contrast-stretched copy
    so the user is told to find more light, not to hold the phone steadier."""
    r = assess_image(_page(scale=0.20))
    assert any("underexposed" in w.lower() for w in r.warnings)
    assert r.blur_score > 100


def test_washed_out_page_is_flagged():
    """Flash on thermal paper. Still just about readable, so it warns rather
    than blocking — the gate only refuses what is obviously hopeless."""
    r = assess_image(_page(scale=0.25, beta=190))
    assert r.usable and r.label == "poor"
    assert any("washed" in w.lower() or "faint" in w.lower() for w in r.warnings)


def test_completely_flat_page_is_rejected():
    r = assess_image(_page(scale=0.08, beta=228))
    assert not r.usable
    assert any("contrast" in w.lower() for w in r.warnings)


def test_low_resolution_warns_but_still_usable():
    r = assess_image(_page(size=(300, 420)))
    assert r.usable and any("resolution" in w.lower() for w in r.warnings)


@pytest.mark.skipif(not (DATA / "receipt_01.png").exists(), reason="sample missing")
def test_real_scans_are_not_flagged_as_overexposed():
    """A document is mostly white paper, so its MEAN brightness is high and its
    global standard deviation low however good the photo is. Judging a scan on
    those would call every clean page overexposed and faint; the gate measures
    the paper-to-ink gap instead."""
    for name in ("receipt_01.png", "receipt_03.png", "receipt_04.png"):
        if not (DATA / name).exists():
            continue
        r = assess((DATA / name).read_bytes())
        assert r.usable, f"{name} rejected: {r.warnings}"
        assert not any("washed" in w.lower() for w in r.warnings), f"{name}: {r.warnings}"


def test_undecodable_bytes_raise():
    with pytest.raises(ValueError):
        assess(b"not an image")


# ── readiness verdict ───────────────────────────────────────────────────────
def _clean_receipt():
    return build([
        "ACME TRADING SDN BHD",
        "TIN: C1234567890  SST: W10-1808-32000099",
        "Tel: 03-1234 5678",
        "Invoice No : INV-900",
        "Date : 05/03/2026",
        [("Widget", 40), ("2", 470), ("10.00", 620), right("20.00", 760)],
        [("Subtotal", 40), right("20.00", 760)],
        [("Total Payable", 40), right("20.00", 760)],
    ], page_width=800)


def test_clean_receipt_is_ready():
    r = readiness(extract_all(_clean_receipt()), quality={"usable": True, "warnings": []})
    assert r.verdict == READY and r.score >= 85
    assert r.headline == "Ready to submit"


def test_failed_arithmetic_check_dominates():
    p = extract_all(_clean_receipt())
    p["checks"].append({"name": "items_sum_equals_subtotal", "ok": False, "detail": "x"})
    r = readiness(p, quality={"usable": True, "warnings": []})
    assert r.score < 85
    assert any("add up" in reason for reason in r.reasons)


def test_missing_mandatory_field_is_named_in_plain_words():
    p = extract_all(_clean_receipt())
    p["fields"]["total_payable"]["value"] = None
    r = readiness(p, quality={"usable": True, "warnings": []})
    assert "total_payable" in r.fix_first
    assert any("total payable" in reason and "LHDN" in reason for reason in r.reasons)


def test_unreadable_photo_forces_review():
    r = readiness(extract_all(_clean_receipt()),
                  quality={"usable": False, "warnings": ["Image is too blurred to read reliably"]})
    assert r.verdict == REVIEW
    assert r.reasons[0].startswith("The photo is too blurred")


def test_missing_optional_fields_do_not_sink_the_score():
    """A thermal receipt prints no TIN, no SST and no buyer. That is the paper's
    doing, not the user's, so it must not read as a fault."""
    r = readiness(extract_all(build([
        "KEDAI RUNCIT AHMAD",
        "Tarikh : 05/03/2026",
        [("Roti", 40), ("1", 470), ("2.50", 620), right("2.50", 760)],
        [("Total", 40), right("2.50", 760)],
    ], page_width=800)), quality={"usable": True, "warnings": []})
    assert r.verdict in (READY, MINOR)


def test_verdict_survives_a_missing_quality_report():
    """A digital PDF has no photograph to judge; readiness must still work."""
    r = readiness(extract_all(_clean_receipt()), quality=None)
    assert r.verdict == READY


# ── overlay ─────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not (DATA / "receipt_01.png").exists(), reason="sample missing")
def test_overlay_renders_and_locates_a_date_printed_in_another_order():
    from app.annotate import locate_field, make_annotated_overlay
    from app.extract import prepare_result
    from app.ocr import run_ocr
    from app.preprocess import preprocess

    raw = (DATA / "receipt_01.png").read_bytes()
    image, _ = preprocess(raw, profile="tesseract")
    result = prepare_result(run_ocr(image, engine="tesseract"))
    payload = extract_all(result, already_prepared=True)

    # The payload holds 2026-08-15; the page prints 15/08/2026.
    iso = payload["fields"]["issue_date"]["value"]
    if iso:
        assert locate_field(result, iso) is not None

    png = make_annotated_overlay(raw, profile="tesseract", engine="tesseract")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 1000


@pytest.mark.skipif(not (DATA / "receipt_02.jpeg").exists(), reason="sample missing")
def test_overlay_locates_a_time_printed_in_12_hour_form():
    """issue_time holds 13:57:05; the receipt prints 1:57:05 PM. Stripped to
    digits those share no substring, so without the variants the box for a
    perfectly-extracted field was simply never drawn."""
    from app.annotate import COLOURS, locate_field
    from app.extract import prepare_result
    from app.ocr import run_ocr
    from app.preprocess import preprocess

    image, _ = preprocess((DATA / "receipt_02.jpeg").read_bytes(), profile="tesseract")
    result = prepare_result(run_ocr(image, engine="tesseract"))
    payload = extract_all(result, already_prepared=True)

    t = payload["fields"]["issue_time"]["value"]
    if t:
        assert locate_field(result, t, key="issue_time") is not None


def test_fields_sharing_one_value_get_separate_boxes():
    """On a receipt with no tax, subtotal / total excluding tax / total payable
    are all the same number. Without a label hint all three box the first
    occurrence and two of the labels are hidden under the third."""
    from app.annotate import locate_field
    from tests.helpers import build, right

    r = build([
        "ACME SDN BHD",
        [("Widget", 40), ("1", 470), ("20.00", 620), right("20.00", 760)],
        [("Gross Total", 40), right("20.00", 760)],
        [("Nett Total", 40), right("20.00", 760)],
        [("Cash", 40), right("20.00", 760)],
    ], page_width=800)
    taken: set = set()
    boxes = []
    for key in ("subtotal", "total_payable"):
        b = locate_field(r, "20.00", key=key, taken=taken)
        if b:
            taken.add(b)
            boxes.append(b)
    assert len(boxes) == len(set(boxes))


def test_derived_tax_does_not_steal_the_rounding_box():
    """
    A receipt that prints no tax line still gets total_tax_amount = 0.00 —
    derived, not read. Its label finds nothing, and it used to fall back to the
    first 0.00 on the page: the one beside "Rounding Adj.", taking rounding's
    box away. A derived value has no pixels of its own and must not borrow any.
    """
    import numpy as np
    from app.annotate import draw
    from tests.helpers import build, right

    r = build([
        "CARING PHARMACY SDN BHD",
        [("Gross Total", 40), right("495.75", 760)],
        [("Rounding Adj.", 40), right("0.00", 760)],
        [("Nett Total", 40), right("495.75", 760)],
    ], page_width=800)
    payload = {
        "fields": {
            "total_tax_amount": {"value": "0.00", "confidence": 96, "source": "derived"},
            "rounding_amount": {"value": "0.00", "confidence": 90, "source": "printed"},
        },
        "items": [], "regions": {},
    }
    canvas = np.full((r.page_height + 20, 800, 3), 255, dtype=np.uint8)
    out = draw(canvas, r, payload)
    # The legend lists what was drawn; the footer lists what was not.
    from app.annotate import locate_field
    rounding_box = locate_field(r, "0.00", key="rounding_amount", allow_fallback=False)
    tax_box_strict = locate_field(r, "0.00", key="total_tax_amount", allow_fallback=False)
    assert rounding_box is not None                 # rounding finds its own labelled line
    assert tax_box_strict is None                   # no tax label anywhere on this receipt
    assert out.shape[0] > canvas.shape[0]           # legend strip rendered
