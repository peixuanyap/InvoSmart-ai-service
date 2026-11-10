"""
Generates the side-by-side "what Tesseract actually sees" comparison image,
shared by debug_single.py (console) and main.py's /debug/compare endpoint
(browser) so both stay visually identical.
"""
from __future__ import annotations

import cv2
import numpy as np


def make_comparison_panel(raw_bytes: bytes, target_height: int = 1000, profile: str = "rapid") -> bytes:
    """
    Returns PNG bytes of a side-by-side panel: original upload (left) vs the
    exact image the OCR pipeline reads (right) — same preprocess() call your
    /extract endpoint uses, so what you see here is never out of sync with
    what actually ran.
    """
    from app.preprocess import preprocess

    buf = np.frombuffer(raw_bytes, np.uint8)
    orig = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if orig is None:
        raise ValueError("Could not decode image bytes")

    processed, diag = preprocess(raw_bytes, profile=profile)
    processed_bgr = (cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
                     if len(processed.shape) == 2 else processed)

    def resize_h(img, h):
        scale = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * scale), h))

    left = resize_h(orig, target_height)
    right = resize_h(processed_bgr, target_height)
    gap = np.full((target_height, 20, 3), 255, dtype=np.uint8)
    panel = np.hstack([left, gap, right])

    cv2.putText(panel, "ORIGINAL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    label = f"PREPROCESSED ({profile}: crop={diag.get('crop')}, deskew {diag.get('deskew_angle', 0):.1f} deg)"
    cv2.putText(panel, label, (left.shape[1] + 30, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    ok, encoded = cv2.imencode(".png", panel)
    if not ok:
        raise RuntimeError("Failed to encode comparison panel")
    return encoded.tobytes()