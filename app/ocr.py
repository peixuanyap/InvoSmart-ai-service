"""
Stage 3 — OCR with pluggable engines.

Two free, fully-offline engines behind ONE data model:

  * "rapid"     RapidOCR (PP-OCR detection + recognition models running on
                onnxruntime).  Apache-2.0, no account, no API key, CPU only.
                Trained on photographed natural-scene text, so it copes with
                phone photos, shadows and slight blur far better than
                Tesseract, and its detector returns one box per text
                *fragment* ("Saving", "(6.99)") which is exactly the column
                geometry the item-table parser needs.
  * "tesseract" Kept as a fallback (and for the report's A/B comparison).

Both are normalised into the same Word / Line structures, so extract.py never
knows which engine produced the text.  A Word here is a *token* (no internal
whitespace) with a bounding box; a Line is a visual row rebuilt by
y-overlap clustering, NOT by trusting the engine's own line numbering.

Engine selection:  OCR_ENGINE=rapid|tesseract|auto   (default auto = rapid
if importable, else tesseract).
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .segment import recover_spaces

log = logging.getLogger("invosmart.ocr")

DEFAULT_TESSERACT_CONFIG = "--oem 3 --psm 6"


# ── Data model ───────────────────────────────────────────────────────────────
@dataclass
class Word:
    text: str
    conf: float          # 0-100
    x: int
    y: int
    w: int
    h: int
    frag: int = -1       # id of the detector fragment this token came from
    weight: float | None = None   # stroke width vs the page median (emphasis.py); None = not measured

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def y(self) -> float:
        return float(np.mean([w.cy for w in self.words])) if self.words else 0.0

    @property
    def top(self) -> float:
        return float(min(w.y for w in self.words)) if self.words else 0.0

    @property
    def bottom(self) -> float:
        return float(max(w.bottom for w in self.words)) if self.words else 0.0

    @property
    def height(self) -> float:
        return float(np.median([w.h for w in self.words])) if self.words else 0.0

    @property
    def left(self) -> int:
        return min(w.x for w in self.words) if self.words else 0

    @property
    def right(self) -> int:
        return max(w.right for w in self.words) if self.words else 0

    @property
    def conf(self) -> float:
        return float(np.mean([w.conf for w in self.words])) if self.words else 0.0


@dataclass
class OcrResult:
    words: list[Word]
    lines: list[Line]
    mean_conf: float
    raw_text: str
    engine: str = "unknown"
    page_width: int = 0
    page_height: int = 0
    weight_source: str = "none"   # "pdf_font" | "image_stroke" | "none" (a photo: size only)
    # The page picture(s) the words were read from: one BGR array, or a list
    # with one array per page (a multi-page PDF). Only the LLM uses it, and
    # only with a vision model (llm.py sends each page as its own picture).
    image: object = field(default=None, repr=False, compare=False)


# ── Engine availability ──────────────────────────────────────────────────────
_RAPID = None          # cached RapidOCR instance
_RAPID_FAILED = False


def _rapid_engine():
    """Lazily construct RapidOCR once (model load is ~1 s)."""
    global _RAPID, _RAPID_FAILED
    if _RAPID is not None or _RAPID_FAILED:
        return _RAPID
    try:
        try:
            from rapidocr import RapidOCR            # rapidocr >= 2 (PP-OCRv4/v5/v6 models)
            params = {"Global.log_level": "warning"}
            # OCR_REC_LANG=en swaps in the English-only PP-OCRv4 recogniser
            # (downloaded once, ~10 MB).  It keeps inter-word spaces more
            # reliably than the bundled multilingual model on dense
            # uppercase product names; the bundled model works offline.
            rec_lang = os.getenv("OCR_REC_LANG", "").lower()
            if rec_lang and rec_lang != "ch":
                try:
                    from rapidocr import LangRec, ModelType, OCRVersion
                    params.update({"Rec.lang_type": getattr(LangRec, rec_lang.upper()),
                                   "Rec.ocr_version": OCRVersion.PPOCRV4,
                                   "Rec.model_type": ModelType.MOBILE})
                except (ImportError, AttributeError):
                    log.warning("OCR_REC_LANG=%s not supported by this rapidocr version", rec_lang)
            _RAPID = RapidOCR(params=params)
        except ImportError:
            from rapidocr_onnxruntime import RapidOCR  # legacy package name
            _RAPID = RapidOCR()
    except Exception as e:                            # pragma: no cover
        log.warning("RapidOCR unavailable (%s) — falling back to Tesseract", e)
        _RAPID_FAILED = True
    return _RAPID


def available_engines() -> list[str]:
    out = []
    if _rapid_engine() is not None:
        out.append("rapid")
    try:
        import pytesseract  # noqa: F401
        out.append("tesseract")
    except ImportError:
        pass
    return out


def resolve_engine(engine: str | None = None) -> str:
    engine = (engine or os.getenv("OCR_ENGINE", "auto")).lower()
    if engine == "auto":
        return "rapid" if _rapid_engine() is not None else "tesseract"
    if engine == "rapid" and _rapid_engine() is None:
        return "tesseract"
    return engine


# ── Public entry point ───────────────────────────────────────────────────────
def run_ocr(image: np.ndarray, engine: str | None = None, lang: str = "eng",
            config: str = DEFAULT_TESSERACT_CONFIG) -> OcrResult:
    """
    image: BGR or grayscale numpy array (the output of preprocess()).
    """
    engine = resolve_engine(engine)
    if engine == "rapid":
        words = _run_rapid(image)
    else:
        words = _run_tesseract(image, lang=lang, config=config)

    h, w = image.shape[:2]
    words = _drop_off_column_noise(words, page_width=w)
    # Bold / large text, measured only where it can be trusted (screenshots).
    try:
        from .emphasis import measure_image
        measured = measure_image(image, words)
    except Exception:                        # emphasis is a bonus; never fail OCR over it
        log.debug("emphasis measurement failed", exc_info=True)
        measured = False
    lines = group_into_lines(words)
    mean_conf = float(np.mean([x.conf for x in words])) if words else 0.0
    raw_text = "\n".join(l.text for l in lines)
    return OcrResult(words=words, lines=lines, mean_conf=mean_conf, raw_text=raw_text,
                     engine=engine, page_width=w, page_height=h,
                     weight_source="image_stroke" if measured else "none")


# ── RapidOCR ─────────────────────────────────────────────────────────────────
# Currency symbols (£ € ¥ ฿ ₹ …) are kept: they decide the currency.
from .currency import SYMBOL_CHARS as _SYMBOLS  # noqa: E402
_NON_LATIN = re.compile(r"[^\x00-\x7F" + re.escape(_SYMBOLS) + r"]")


def _run_rapid(image: np.ndarray) -> list[Word]:
    eng = _rapid_engine()
    if eng is None:
        return _run_tesseract(image)
    if image.ndim == 2:
        import cv2
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    res = eng(image)
    # rapidocr>=2 returns an object with .boxes/.txts/.scores; the legacy
    # package returns (list_of_[box, text, score], elapse).
    if res is None:
        return []
    if hasattr(res, "boxes"):
        if res.boxes is None:
            return []
        triples = list(zip(res.boxes, res.txts, res.scores))
    else:
        triples = res[0] or []

    words: list[Word] = []
    for frag_id, (box, text, score) in enumerate(triples):
        text = (text or "").strip()
        if not text:
            continue
        # A fragment that is mostly non-Latin glyphs is the recogniser
        # hallucinating characters on background texture (a wall, a poster,
        # a patterned table) — Malaysian receipts are Latin-script.
        if len(_NON_LATIN.findall(text)) > max(1, len(text) // 3):
            continue
        text = _NON_LATIN.sub("", text).strip()
        if not text:
            continue
        pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        conf = float(score) * 100.0
        words.extend(_split_fragment(text, conf, int(x0), int(y0), int(x1 - x0), int(y1 - y0), frag_id))
    return words


def _split_fragment(text: str, conf: float, x: int, y: int, w: int, h: int, frag_id: int) -> list[Word]:
    """
    A detector box usually holds several tokens ("Gross Total", "1 189.00").
    Split on whitespace and hand each token a share of the box width in
    proportion to its character count.  Approximate, but the *order* and the
    left/right edges — which is all the column logic depends on — are exact.
    """
    # Recover word boundaries the recogniser dropped ("DESLYINTENSIVE…").
    text = recover_spaces(text)
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) == 1:
        return [Word(text, conf, x, y, max(w, 1), max(h, 1), frag_id)]
    total_chars = sum(len(t) for t in tokens) + (len(tokens) - 1)  # spaces count
    unit = w / max(total_chars, 1)
    out, cursor = [], float(x)
    for tok in tokens:
        tw = unit * len(tok)
        out.append(Word(tok, conf, int(round(cursor)), y, max(int(round(tw)), 1), max(h, 1), frag_id))
        cursor += tw + unit
    return out


# ── Tesseract ────────────────────────────────────────────────────────────────
def _run_tesseract(image: np.ndarray, lang: str = "eng", config: str = DEFAULT_TESSERACT_CONFIG) -> list[Word]:
    import pytesseract
    from pytesseract import Output

    win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(win):
        pytesseract.pytesseract.tesseract_cmd = win

    data = pytesseract.image_to_data(image, config=config, lang=lang, output_type=Output.DICT)
    words: list[Word] = []
    for i in range(len(data["text"])):
        text = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not text or conf < 0:
            continue
        # Tesseract "words" can contain internal spaces when psm merges cells.
        words.extend(_split_fragment(text, conf, int(data["left"][i]), int(data["top"][i]),
                                     int(data["width"][i]), int(data["height"][i]), i))
    return words


# ── Shared post-processing ───────────────────────────────────────────────────
def _drop_off_column_noise(words: list[Word], page_width: int) -> list[Word]:
    """
    Receipt text lives in one vertical band.  Fragments far outside the band
    that contains ~90 % of the text mass are background (posters, a second
    receipt at the edge of the frame).  Only applied when there are enough
    words to estimate the band robustly.
    """
    if len(words) < 12:
        return words
    lefts = np.array([w.x for w in words])
    rights = np.array([w.right for w in words])
    lo, hi = np.percentile(lefts, 5), np.percentile(rights, 95)
    margin = 0.12 * max(hi - lo, 1)
    return [w for w in words if w.right >= lo - margin and w.x <= hi + margin]


def group_into_lines(words: list[Word], overlap_ratio: float = 0.45) -> list[Line]:
    """
    Rebuild visual rows.  Two tokens share a row when their vertical extents
    overlap by at least `overlap_ratio` of the smaller height.  Overlap is
    more robust than centre-distance on receipts where a wrapped product
    name (small font) sits next to a tall price column, and it never drifts
    down a long page the way a running-mean anchor does.
    """
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w.cy, w.x))
    lines: list[Line] = []
    cur = Line(words=[ordered[0]])
    cur_top, cur_bot = ordered[0].y, ordered[0].bottom

    for w in ordered[1:]:
        inter = min(cur_bot, w.bottom) - max(cur_top, w.y)
        smaller = max(1.0, min(cur_bot - cur_top, w.h))
        if inter / smaller >= overlap_ratio:
            cur.words.append(w)
            # Grow the row's band only by the median-ish extent so one tall
            # outlier cannot swallow the next row.
            cur_top = min(cur_top, w.y) if w.h < 2.0 * smaller else cur_top
            cur_bot = max(cur_bot, w.bottom) if w.h < 2.0 * smaller else cur_bot
        else:
            cur.words.sort(key=lambda t: t.x)
            lines.append(cur)
            cur = Line(words=[w])
            cur_top, cur_bot = w.y, w.bottom
    cur.words.sort(key=lambda t: t.x)
    lines.append(cur)
    out: list[Line] = []
    for ln in lines:
        out.extend(split_stacked(ln))
    return out


# ── Stacked rows ─────────────────────────────────────────────────────────────
#
# On a curled or photographed A4 page RapidOCR returns detector boxes TALLER
# than the row pitch, so each row's box overlaps the next one and the overlap
# test above chains a whole block into one "line":
#
#   "Total Total Service Tourism Tax Tax 8% MYR MYR 316.00 0.00"
#
# which is "Total Service Tax 8% MYR 316.00" and "Total Tourism Tax MYR 0.00"
# printed one above the other. The tax amount is then unreadable, and so is
# the hotel letterhead.
#
# The giveaway is geometric: two words in ONE row can never sit on top of
# each other. A line containing such a pair is re-split by merging its words
# into rows closest-first, refusing any merge that would put two stacked
# words in the same row. A line with no stacked pair is returned untouched,
# so a straight thermal receipt is never affected.

STACK_X_OVERLAP = 0.3       # of the narrower word: "on top of each other"
STACK_DY = 0.3              # of the shorter word: centres clearly apart
ROW_MERGE_DY = 0.8          # of the median word height: furthest two parts of one row may sit


def _stacked(a: Word, b: Word) -> bool:
    overlap = min(a.right, b.right) - max(a.x, b.x)
    return (overlap > STACK_X_OVERLAP * max(1, min(a.w, b.w))
            and abs(a.cy - b.cy) > STACK_DY * max(1, min(a.h, b.h)))


def split_stacked(line: Line) -> list[Line]:
    words = line.words
    n = len(words)
    if n < 2 or not any(_stacked(words[i], words[j]) for i in range(n) for j in range(i + 1, n)):
        return [line]
    heights = sorted(w.h for w in words)
    tol = ROW_MERGE_DY * heights[len(heights) // 2]

    # Start from detector fragments: words split out of one detector box
    # share its geometry and are certainly one row.
    groups: dict = {}
    for w in words:
        groups.setdefault((w.frag, w.y, w.h), []).append(w)
    rows = list(groups.values())

    def centre(r):
        cs = sorted(w.cy for w in r)
        return cs[len(cs) // 2]

    while True:
        best = None
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                d = abs(centre(rows[i]) - centre(rows[j]))
                if d > tol or (best is not None and d >= best[0]):
                    continue
                if any(_stacked(a, b) for a in rows[i] for b in rows[j]):
                    continue
                best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        rows[i] = rows[i] + rows[j]
        del rows[j]

    rows.sort(key=centre)
    return [Line(words=sorted(r, key=lambda t: t.x)) for r in rows]


def words_right_of(line: Line, anchor_word: Word) -> list[Word]:
    return [w for w in line.words if w.x >= anchor_word.right]


# ── Multi-column layouts ─────────────────────────────────────────────────────
#
# A4 invoices print their letterhead in two side-by-side blocks (guest on the
# left, hotel on the right) and often their totals the same way.  Grouping
# purely by y-overlap interleaves the two blocks into one scrambled row:
#
#   "YATTREGENCY RESORT Pahang Phone: HYATT Telok Fax: +609 Chempedak, …"
#
# and then "HYATT REGENCY KUANTAN RESORT" does not exist as a line at all, so
# no amount of downstream cleverness can nominate it as the supplier.  The fix
# belongs here, at the point where rows are built.
#
# The test is purely geometric — no invoice vocabulary — so it is a no-op on
# the single-column thermal receipts that make up most of the corpus:
# a band of consecutive rows in which the SAME vertical strip is free of text
# in every row, and in which several rows carry text on both sides of it, is a
# two-column band.  The strip is the gutter; rows inside the band are emitted
# as a left line and a right line instead of one merged line.

MIN_BAND_ROWS = 3           # a gutter spanning 1-2 rows is just a wide space
MIN_BOTH_SIDES = 2          # rows that must straddle the gutter to prove it
MIN_GUTTER_FRAC = 0.045     # of page width
MAX_BANDS = 4


def _row_gap_at(line: Line, x: float, min_gap: float) -> bool:
    """True when `x` falls in a horizontal gap of at least `min_gap` px, i.e.
    no word straddles x and its nearest neighbours leave room for a gutter."""
    left = right = None
    for w in line.words:
        if w.x < x < w.right:
            return False
        if w.right <= x:
            left = w.right if left is None else max(left, w.right)
        elif w.x >= x:
            right = w.x if right is None else min(right, w.x)
    if left is None or right is None:
        return True                      # text on one side only — compatible
    return (right - left) >= min_gap


def _both_sides(line: Line, x: float) -> bool:
    return any(w.right <= x for w in line.words) and any(w.x >= x for w in line.words)


def _flows_independently(left: list[Line], right: list[Line], overlap_ratio: float) -> bool:
    """
    The discriminator between a two-column BLOCK and an ordinary table row.

    A table ("25 Sep 26 | Accommodation | 1,158.60") and a label/value pair
    ("Date / Tarikh | 27 Sep 26") put exactly one right-hand row beside each
    left-hand row — the two sides are one record and must stay on one line.
    Two independent text blocks (a guest address beside a hotel letterhead,
    a membership panel beside a totals panel) do not line up: the sides have
    different row counts, or some rows pair with nothing opposite them.
    """
    if len(left) < 2 or len(right) < 2:
        return False
    # Both sides must be blocks of TEXT.  A totals block ("SUBTOTAL (QTY 5)" |
    # "RM59.00", "CHANGE CASH" | "RM0.00") also has a wide clear gutter, but
    # its right-hand side is a column of single values belonging to the labels
    # opposite — splitting it strands every amount from its label.
    if _mean_tokens(left) < 1.6 or _mean_tokens(right) < 1.6:
        return False
    if _right_aligned(right):
        # The right side is a numeric column (amounts share one right edge).
        # Its values belong to the rows on the left, however wide the gap.
        return False
    if len(left) != len(right):
        return True
    for a, b in zip(left, right):
        inter = min(a.bottom, b.bottom) - max(a.top, b.top)
        smaller = max(1.0, min(a.bottom - a.top, b.bottom - b.top))
        if inter / smaller < overlap_ratio:
            return True                  # same count but not paired row-for-row
    return False


def _mean_tokens(lines: list[Line]) -> float:
    return sum(len(l.words) for l in lines) / max(len(lines), 1)


def _right_aligned(lines: list[Line], share: float = 0.6) -> bool:
    """Do most of these lines end on one common right edge?"""
    if len(lines) < 3:
        return False
    edges = sorted(l.right for l in lines)
    tol = max(4.0, 0.02 * (max(edges) - min(edges) + 1))
    best = max(sum(1 for e in edges if abs(e - ref) <= tol) for ref in edges)
    return best >= share * len(lines)


def find_gutter(words: list[Word], page_width: int) -> float | None:
    """
    The x of a vertical strip no word crosses, found from the WORDS.

    This has to work on words rather than on grouped lines, because by the time
    lines exist the evidence can be gone.  A page photographed with a curl puts
    the right-hand column's rows at different heights from the left's, so the
    two chain together during grouping; the merged row is then sorted by x,
    which INTERLEAVES the columns ("YATTREGENCY RESORT Pahang Phone: HYATT
    Telok Fax: ...") and leaves no gap anywhere along it.  Every word still sits
    squarely in its own column, so the occupancy histogram still shows the
    gutter that the merged line no longer does.
    """
    if len(words) < 12 or page_width <= 0:
        return None
    lo = min(w.x for w in words)
    hi = max(w.right for w in words)
    span = hi - lo
    min_gap = MIN_GUTTER_FRAC * page_width
    if span < 4 * min_gap:
        return None

    bins = 240
    occupied = np.zeros(bins, dtype=bool)
    for w in words:
        a = int((w.x - lo) / span * (bins - 1))
        b = int((w.right - lo) / span * (bins - 1))
        occupied[max(a, 0):min(b, bins - 1) + 1] = True

    # Longest clear run whose centre lies in the middle 60 % of the text span.
    best_len, best_mid = 0, None
    i = 0
    while i < bins:
        if occupied[i]:
            i += 1
            continue
        j = i
        while j < bins and not occupied[j]:
            j += 1
        mid_frac = ((i + j) / 2) / bins
        if 0.20 <= mid_frac <= 0.80 and (j - i) > best_len:
            best_len, best_mid = j - i, (i + j) / 2
        i = j
    if best_mid is None or (best_len / bins) * span < min_gap:
        return None

    x = lo + (best_mid / bins) * span
    left = sum(1 for w in words if w.right <= x)
    right = sum(1 for w in words if w.x >= x)
    # Both sides must carry real content, or this is a margin, not a gutter.
    if min(left, right) < 0.15 * len(words):
        return None
    return x


def find_column_bands(lines: list[Line], page_width: int,
                      overlap_ratio: float = 0.45) -> list[tuple[int, int, float]]:
    """Return non-overlapping (first_row, last_row, gutter_x) bands, in order."""
    if len(lines) < MIN_BAND_ROWS or page_width <= 0:
        return []
    min_gap = MIN_GUTTER_FRAC * page_width
    lo = min((l.left for l in lines), default=0)
    hi = max((l.right for l in lines), default=page_width)
    span = hi - lo
    if span < 4 * min_gap:
        return []
    # Candidate gutters: the middle 60 % of the text span, on a coarse grid.
    xs = [lo + span * (0.20 + 0.01 * k) for k in range(61)]

    found: list[tuple[int, int, int, float]] = []   # (score, first, last, x)
    for x in xs:
        run_start = None
        for i in range(len(lines) + 1):
            ok = i < len(lines) and _row_gap_at(lines[i], x, min_gap)
            if ok and run_start is None:
                run_start = i
            elif not ok and run_start is not None:
                first, last = run_start, i - 1
                straddling = sum(1 for j in range(first, last + 1) if _both_sides(lines[j], x))
                if last - first + 1 >= MIN_BAND_ROWS and straddling >= MIN_BOTH_SIDES:
                    lw, rw = _sides(lines[first:last + 1], x)
                    if _flows_independently(group_into_lines(lw, overlap_ratio),
                                            group_into_lines(rw, overlap_ratio), overlap_ratio):
                        found.append((straddling * 100 + (last - first), first, last, x))
                run_start = None
    if not found:
        return []

    found.sort(reverse=True)
    bands: list[tuple[int, int, float]] = []
    taken: set[int] = set()
    for _, first, last, x in found:
        rows = set(range(first, last + 1))
        if rows & taken or len(bands) >= MAX_BANDS:
            continue
        taken |= rows
        bands.append((first, last, x))
    bands.sort()
    return bands


def _sides(lines: list[Line], x: float) -> tuple[list[Word], list[Word]]:
    left = [w for l in lines for w in l.words if w.right <= x]
    right = [w for l in lines for w in l.words if w.x >= x]
    return left, right


def regroup_columns(result: "OcrResult", protect: tuple[int, int],
                    overlap_ratio: float = 0.45) -> "OcrResult":
    """
    Re-group the two-column bands of a page, one column at a time.

    `protect` is the (first, last) line range of the line-item table, which is
    left untouched: a table row is ONE record — its description belongs with
    its amount however wide the gap between them — whereas a letterhead or a
    totals panel beside a membership panel are two independent text flows that
    y-overlap grouping shuffles together.

    Re-grouping each side (rather than slicing the merged row in two) is what
    stops a tall line in one column from swallowing two lines of the other —
    the failure that merged a hotel folio's "Total Service Tax 8% MYR 316.00"
    into its neighbour and reported the 316.00 as 0.00.
    """
    lines = result.lines
    page_width = result.page_width or max((l.right for l in lines), default=0)
    lo = max(0, min(protect[0], len(lines)))
    hi = max(lo, min(protect[1], len(lines)))
    changed = False

    def _split_whole(seg: list[Line], x: float) -> list[Line] | None:
        """Re-group the entire segment either side of one gutter."""
        lw, rw = _sides(seg, x)
        left = group_into_lines(lw, overlap_ratio)
        right = group_into_lines(rw, overlap_ratio)
        if not _flows_independently(left, right, overlap_ratio):
            return None
        return sorted(left + right, key=lambda l: (l.top, l.left))

    def regroup(seg: list[Line]) -> list[Line]:
        nonlocal changed
        if len(seg) < MIN_BAND_ROWS:
            return seg
        # Row-level bands first: they localise a gutter that only spans part of
        # the segment, and they leave the rest of it alone.
        bands = find_column_bands(seg, page_width, overlap_ratio)
        if bands:
            changed = True
            out, cursor = [], 0
            for first, last, x in bands:
                out.extend(seg[cursor:first])
                lw, rw = _sides(seg[first:last + 1], x)
                regrouped = group_into_lines(lw, overlap_ratio) + group_into_lines(rw, overlap_ratio)
                out.extend(sorted(regrouped, key=lambda l: (l.top, l.left)))
                cursor = last + 1
            out.extend(seg[cursor:])
            return out
        # Nothing found row-wise. On a curled page the columns have already been
        # chained into rows that interleave, so ask the words instead.
        x = find_gutter([w for l in seg for w in l.words], page_width)
        if x is None:
            return seg
        split = _split_whole(seg, x)
        if split is None:
            return seg
        changed = True
        return split

    # The header row directly above the table stays with the table: the column
    # map is learned from it, and splitting it would lose that.
    head_end = lo - 1 if lo > 0 else 0
    out = regroup(lines[:head_end]) + lines[head_end:hi] + regroup(lines[hi:])
    if not changed:
        return result
    log.debug("re-grouped %d lines into %d across column bands", len(lines), len(out))
    return OcrResult(words=result.words, lines=out, mean_conf=result.mean_conf,
                     raw_text="\n".join(l.text for l in out), engine=result.engine,
                     page_width=result.page_width, page_height=result.page_height,
                     weight_source=result.weight_source)
