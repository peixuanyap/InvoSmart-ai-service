"""
Stage 2 — OpenCV image pre-processing.

Pipeline (every step toggleable so evaluate/evaluate_ocr.py can ablate it):

    decode -> crop to paper (+ perspective warp) -> deskew
           -> shadow / illumination normalisation -> (engine-specific) output

Two output "profiles", because the two OCR engines want different things:

  * profile="rapid"      (PP-OCR / RapidOCR)  — a COLOUR image at natural
    resolution.  PP-OCR's detector and recogniser were trained on photographs,
    so heavy binarisation or upscaling only *hurts*; what helps is removing
    the background, levelling the rows and flattening shadows gently.
  * profile="tesseract"  — grayscale, upscaled to ~1800 px tall, shadows
    flattened, mild CLAHE.  Tesseract's LSTM likes clean grayscale and does
    its own binarisation internally (measured: manual binarisation lowered
    mean confidence on every test image, so it is OFF by default).

Shadow removal — why morphological CLOSING and not a Gaussian blur:
a Gaussian estimate of the background smears dark text strokes into the
estimate, so text-dense regions get a darker "background" and come out
washed out after division; and it cannot follow a sharp crease/shadow edge.
A closing with a kernel larger than the stroke width first *fills* the dark
strokes with the surrounding paper level, giving a background estimate that
contains only paper + shadow.  Dividing the image by that estimate removes
the shadow while leaving strokes at full contrast.
"""
from __future__ import annotations

import cv2
import numpy as np

from .quality import is_digital

TARGET_HEIGHT_TESSERACT = 1800   # Tesseract wants ~300 DPI equivalents
MAX_HEIGHT_RAPID = 2600          # cap to bound latency
MIN_WIDTH_RAPID = 800            # narrow thermal receipts: upscale so glyphs are ≥ ~18 px


# ── Basic helpers ────────────────────────────────────────────────────────────
def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _resize_to_height(img: np.ndarray, target: int, only_up: bool = False) -> np.ndarray:
    h = img.shape[0]
    if h == target or (only_up and h >= target):
        return img
    scale = target / h
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


# ── Shadow / illumination normalisation ──────────────────────────────────────
def remove_shadows(gray: np.ndarray, kernel_frac: float = 0.02) -> np.ndarray:
    """
    Background estimate by morphological closing (kernel ≈ 2 % of image
    height, i.e. several times the stroke width but smaller than a shadow),
    smoothed, then divided out.  Returns uint8 with paper ≈ 240-255.
    """
    h = gray.shape[0]
    k = _odd(max(15, int(h * kernel_frac)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    bg = cv2.GaussianBlur(bg, (_odd(k), _odd(k)), 0)
    bg = np.maximum(bg, 1).astype(np.float32)
    flat = gray.astype(np.float32) / bg
    flat = np.clip(flat * 255.0, 0, 255)
    # Stretch so the darkest ink is genuinely dark again (division compresses
    # contrast on faint thermal prints).
    lo = np.percentile(flat, 1.0)
    hi = np.percentile(flat, 99.0)
    if hi - lo > 20:
        flat = (flat - lo) * (255.0 / (hi - lo))
    return np.clip(flat, 0, 255).astype(np.uint8)


def remove_shadows_colour(img: np.ndarray, kernel_frac: float = 0.02) -> np.ndarray:
    """Same operation on the L channel so a colour image keeps its hue."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = remove_shadows(l, kernel_frac)
    # Mild denoise on chroma only — text lives in L.
    a = cv2.medianBlur(a, 3)
    b = cv2.medianBlur(b, 3)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _clahe(gray: np.ndarray, clip: float = 2.0) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)


def _denoise(gray: np.ndarray) -> np.ndarray:
    """Non-local means keeps stroke edges far better than bilateral/Gaussian
    on thermal paper grain. Only applied when the image is visibly noisy."""
    return cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)


def _noise_level(gray: np.ndarray) -> float:
    """Laplacian std on paper areas ≈ sensor / paper-grain noise."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.std(lap))


# ── Deskew ───────────────────────────────────────────────────────────────────
def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def estimate_skew(gray: np.ndarray, limit: float = 7.0, coarse: float = 0.5, fine: float = 0.1) -> float:
    """
    Projection-profile skew estimate (coarse-to-fine search).  The angle
    whose horizontal ink projection has the sharpest peaks is the one where
    rows are level.  Sign can never be wrong (unlike minAreaRect).
    """
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    small = cv2.resize(thr, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)

    def score(a: float) -> float:
        prof = _rotate(small, a).sum(axis=1, dtype=np.float64)
        return float(np.var(np.diff(prof)))

    best_a, best_s = 0.0, -1.0
    a = -limit
    while a <= limit + 1e-9:
        s = score(a)
        if s > best_s:
            best_s, best_a = s, a
        a += coarse
    lo, hi = best_a - coarse, best_a + coarse
    a = lo
    while a <= hi + 1e-9:
        s = score(a)
        if s > best_s:
            best_s, best_a = s, a
        a += fine
    return best_a if abs(best_a) >= fine else 0.0


# ── Crop to the paper ────────────────────────────────────────────────────────
def crop_to_paper(img: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Isolate the receipt from the table/desk behind it.  Two independent
    detectors, most-specific first; if neither is confident, return the
    frame uncropped (a bad crop is worse than no crop).

      1. white-paper mask (bright + low-saturation) scored by solidity and
         tall aspect — robust on cluttered/textured backgrounds;
      2. edge contour — robust on plain dark backgrounds where the paper
         is dim but its outline is crisp.
    """
    page_area = img.shape[0] * img.shape[1]
    quad = _paper_quad_by_mask(img, page_area)
    method = "white_mask"
    if quad is None:
        quad = _paper_quad_by_edges(img, page_area)
        method = "edges"
    if quad is None:
        return img, "none"
    warped = _warp_quad(img, quad)
    return _tighten(warped), method


def _tighten(img: np.ndarray) -> np.ndarray:
    """
    Second, axis-aligned pass on the warped crop.  The rotated rectangle
    around the paper mask can still carry slivers of background (a bright
    wall touching the paper, a rounded corner) — recompute the paper mask
    inside the crop and trim to its column extents, keeping a small margin.
    Refuses to trim more than 30 % of the width, which would mean the mask
    is unreliable here.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    v_blur = cv2.GaussianBlur(v, (9, 9), 0)
    t, _ = cv2.threshold(v_blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = ((v_blur > min(max(t, 110), 200)) & (s < 70)).astype(np.uint8)
    col = mask.mean(axis=0)   # fraction of paper pixels per column
    cols = np.where(col > 0.6)[0]
    if cols.size == 0:
        return img
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    w = img.shape[1]
    if (x1 - x0) < 0.7 * w:
        return img
    pad = max(4, w // 100)
    return img[:, max(0, x0 - pad): min(w, x1 + pad)]


def _paper_quad_by_mask(img: np.ndarray, page_area: int) -> np.ndarray | None:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    # Brightness cut by Otsu on the V channel: on a "receipt on a table"
    # photo V is bimodal (paper vs. table) and Otsu lands between the modes.
    # Clamp so a very dark scene can't declare the table to be paper.
    v_blur = cv2.GaussianBlur(v, (9, 9), 0)
    otsu_t, _ = cv2.threshold(v_blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    v_cut = int(min(max(otsu_t, 110), 200))
    mask = ((v_blur > v_cut) & (s < 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    # If the paper already fills the frame (a scan, or a tight photo), the
    # Otsu split is just cutting the paper's own lighting gradient in half —
    # detect that from the frame border: mostly-paper border => nothing to
    # crop away.
    bh, bw = mask.shape
    band = max(3, min(bh, bw) // 50)
    border = np.concatenate([mask[:band].ravel(), mask[-band:].ravel(),
                             mask[:, :band].ravel(), mask[:, -band:].ravel()])
    if border.mean() / 255.0 > 0.55:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.06 * page_area:
            continue
        rect = cv2.minAreaRect(c)
        (rw, rh) = rect[1]
        if rw < 1 or rh < 1:
            continue
        solidity = area / (rw * rh)
        aspect = max(rw, rh) / min(rw, rh)
        if solidity < 0.6:
            continue
        score = area * solidity * min(aspect / 1.3, 1.0)
        if score > best_score:
            best, best_score = rect, score
    if best is None:
        return None
    return cv2.boxPoints(best)


def _paper_quad_by_edges(img: np.ndarray, page_area: int) -> np.ndarray | None:
    gray = _to_gray(img)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(biggest)
    if area < 0.25 * page_area or area > 0.95 * page_area:
        return None
    peri = cv2.arcLength(biggest, True)
    approx = cv2.approxPolyDP(biggest, 0.02 * peri, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(biggest))


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _warp_quad(img: np.ndarray, quad: np.ndarray, pad: int = 6) -> np.ndarray:
    src = _order_quad(quad)
    w = int(max(np.linalg.norm(src[0] - src[1]), np.linalg.norm(src[3] - src[2])))
    h = int(max(np.linalg.norm(src[0] - src[3]), np.linalg.norm(src[1] - src[2])))
    if w < 40 or h < 40:
        return img
    dst = np.array([[pad, pad], [w - 1 + pad, pad], [w - 1 + pad, h - 1 + pad], [pad, h - 1 + pad]],
                   dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, m, (w + 2 * pad, h + 2 * pad), borderMode=cv2.BORDER_REPLICATE)
    # A receipt is taller than wide; if the warp came out landscape the
    # minAreaRect was rotated 90° — fix orientation so text is upright.
    if out.shape[1] > out.shape[0] * 1.15:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    return out


# ── Public API ───────────────────────────────────────────────────────────────
def preprocess(image_bytes: bytes, profile: str = "rapid", crop: bool = True,
               deskew: bool = True, shadows: bool = True, denoise: str = "auto",
               binarize: bool = False) -> tuple[np.ndarray, dict]:
    """
    Returns (image for the OCR engine, diagnostics dict).

    profile: "rapid" -> colour BGR output; "tesseract" -> grayscale output.
    denoise: "auto" (only if the image is measurably noisy) | "on" | "off".
    """
    buf = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    diag: dict = {"original_shape": img.shape[:2], "profile": profile}

    # A screenshot or rendered page is already flat, straight and noise-free.
    # The photo clean-up below can only hurt it: the noise probe reads sharp
    # glyph edges as grain and smooths them, and shadow division re-stretches
    # contrast that was already perfect. Keep only the resize.
    if is_digital(img):
        diag["digital"] = True
        crop = deskew = shadows = False
        if denoise == "auto":
            denoise = "off"

    if crop:
        img, how = crop_to_paper(img)
        diag["crop"] = how
        diag["cropped_shape"] = img.shape[:2]

    if profile == "tesseract":
        img = _to_gray(img)
        img = _resize_to_height(img, TARGET_HEIGHT_TESSERACT, only_up=True)
    else:
        # PP-OCR's recogniser reads 48 px tall crops; a narrow receipt whose
        # glyphs are ~10 px tall loses the spaces between words ("CMDAHA/BHA").
        # Upscale so the paper is at least MIN_WIDTH_RAPID px wide, but never
        # beyond MAX_HEIGHT_RAPID tall (latency grows with pixel count).
        h, w = img.shape[:2]
        scale = 1.0
        if w < MIN_WIDTH_RAPID:
            scale = MIN_WIDTH_RAPID / w
        if h * scale > MAX_HEIGHT_RAPID:
            scale = MAX_HEIGHT_RAPID / h
        if abs(scale - 1.0) > 0.02:
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            diag["rescale"] = round(scale, 2)

    if deskew:
        angle = estimate_skew(_to_gray(img))
        if angle:
            img = _rotate(img, angle)
        diag["deskew_angle"] = round(angle, 2)

    gray_probe = _to_gray(img)
    noise = _noise_level(gray_probe)
    diag["noise_level"] = round(noise, 1)

    if shadows:
        img = remove_shadows(img) if img.ndim == 2 else remove_shadows_colour(img)
        diag["shadows_removed"] = True

    if denoise == "on" or (denoise == "auto" and noise > 28):
        if img.ndim == 2:
            img = _denoise(img)
        else:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            img = cv2.cvtColor(cv2.merge([_denoise(l), a, b]), cv2.COLOR_LAB2BGR)
        diag["denoised"] = True

    if profile == "tesseract":
        img = _clahe(img, 1.5)
        if binarize:
            img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, blockSize=31, C=15)
        diag["binarized"] = binarize

    diag["final_shape"] = img.shape[:2]
    return img, diag


def preprocess_raw(image_bytes: bytes, profile: str = "rapid") -> np.ndarray:
    """Control condition for the ablation study: decode only."""
    buf = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return _to_gray(img) if profile == "tesseract" else img
