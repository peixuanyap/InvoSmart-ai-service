"""
Stage 6b — learning LAYOUTS from corrections (no retraining, no model).

The goal: a layout the rules have never seen may be read wrongly the FIRST
time; after the user corrects it once, the next document with that layout is
read correctly.

How a correction teaches the layout
  1. /extract keeps a SNAPSHOT of the page it read — every word with its box —
     and returns its `extraction_id`. With ?page=true it also returns those
     words and the page image, so a review screen can draw them.
  2. On the review screen the user corrects a field by POINTING at the words
     it is printed in ("PO00495"). /corrections receives each field's value
     AND the indices of those words. (Without words, the value is searched for
     in the text, as before — less exact, but still learned.)
  3. For each field, the system records WHERE the value sits relative to the
     nearest fixed label on the page:
        left    the label is just before it on the same line   ("PO No:  PO00495")
        above   a heading is printed over it, in its column     ("SUPPLIER" over "Taylor Dickens")
        pos     no label at all: its position on the page
     Relative positions survive a different photo size, tilt or crop, which
     absolute pixels would not.
  4. Bill amounts: the label of the line the user pointed at -> its family
     ("Grand Sum" -> total); several lines for one value -> each is learned.
  5. Item table: the column heading over the words the user pointed at
     ("QTY" -> quantity, "ITEM CODE" -> code).
  6. A layout FINGERPRINT — the fixed words printed on every copy of the form
     (labels, headings, table header) — so the next document is recognised
     even when its supplier name is misread and no registration number is
     printed. Templates are also found by registration / SST / TIN / name.
  7. Each correction with pointed words is also saved as a verified training
     record for the layout model (kie/data/own), so the next retrain learns
     from real corrections without Label Studio.

Learning is SHARED across all companies using the service (a decision made
for faster learning): one company's correction of a layout helps everyone
who receives that layout. A bad correction is undone by the next correct one
(a newer correction replaces a rule) or by POST /learning/forget.

Snapshots hold receipt text. They are kept next to the learning store
(data/snapshots/), at most SNAPSHOT_MAX of them and for SNAPSHOT_DAYS days.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import time
import uuid
from itertools import combinations
from pathlib import Path

from . import items as _items
from .memory import get_store, supplier_key
from .ocr import Line, OcrResult, Word

SNAPSHOT_MAX = int(os.getenv("SNAPSHOT_MAX", "1000"))
SNAPSHOT_DAYS = int(os.getenv("SNAPSHOT_DAYS", "30"))
GLOBAL_MIN_COUNT, GLOBAL_MIN_SUPPLIERS, GLOBAL_MIN_SHARE = 3, 2, 0.8
FINGERPRINT_MIN_WORDS = 5          # fewer fixed words than this: too generic to recognise a layout by
FINGERPRINT_MATCH = 0.75           # share of a template's fixed words that must be on the page

SUMMARY_FAMILY = {"subtotal": "subtotal", "discount_amount": "discount", "charge_amount": "charge",
                  "total_tax_amount": "tax", "rounding_amount": "rounding", "total_payable": "total",
                  "paid_amount": "payment", "change_amount": "change"}
# Fields whose value is COPIED from the page, so a position can be learned for
# them. Codes the service decides (payment mode, tax type, currency) are not
# text on the page and are never read back from a position.
HEADER_FIELDS = ("supplier_name", "invoice_number", "issue_date", "issue_time", "buyer_name", "registration_no",
                 "sst", "tin", "supplier_phone", "buyer_phone",
                 # Multi-line: point at every line once; the layout learns how many lines to read.
                 "supplier_address", "buyer_address", "shipping_name", "shipping_address")
ADDRESS_FIELDS = ("supplier_address", "buyer_address", "shipping_address")
ITEM_PART_ROLE = {"quantity": "qty", "unit_price": "price", "total_excluding_tax": "amount",
                  "item_code": "code", "discount_amount": "discount"}


def _snap_dir() -> Path:
    return Path(os.getenv("SNAPSHOT_DIR", str(Path(get_store().path).parent / "snapshots")))


def _own_dir() -> Path:
    return Path(os.getenv("KIE_OWN_DIR", str(Path(__file__).resolve().parents[1] / "kie" / "data" / "own")))


# ── page words ──────────────────────────────────────────────────────────────
def page_words(result: OcrResult) -> list[tuple[Word, int]]:
    """Every word in reading order with its line index. Index i in this list is
    THE word id used by /extract?page=true, the snapshot and /corrections."""
    return [(w, li) for li, ln in enumerate(result.lines) for w in ln.words]


def _tok(text: str) -> str:
    return re.sub(r"[^a-z]", "", str(text).lower())


def _labelish(w) -> bool:
    """A word that can be part of a fixed label: letters, no digits ("PO", "No:", "SUPPLIER")."""
    t = w.text if hasattr(w, "text") else w[0]
    return len(_tok(t)) >= 2 and not re.search(r"\d", t)


# ── snapshots ───────────────────────────────────────────────────────────────
def save_snapshot(result: OcrResult, payload: dict) -> str:
    from . import persist
    sid = uuid.uuid4().hex
    regions = payload.get("regions") or {}
    snap = {
        "id": sid, "t": int(time.time()), "page_width": result.page_width, "page_height": result.page_height,
        "lines": [[[w.text, w.x, w.y, w.w, w.h] for w in ln.words] for ln in result.lines],
        "words": [[w.text, w.x, w.y, w.w, w.h, li] for w, li in page_words(result)],
        "summary_start": regions.get("summary_start_line"),
        "item_start": regions.get("item_start_line"),
        "item_lines": sorted({i for ids in regions.get("item_lines") or [] for i in ids}),
        "item_rows": regions.get("item_lines") or [],
        "values": {k: f.get("value") for k, f in payload.get("fields", {}).items()},
        "field_words": payload.get("field_words") or {},
        "item_words": payload.get("item_words") or [],
    }
    if persist.using_database():                       # deployed: survives restarts (persist.py)
        persist.snapshot_put(sid, snap, SNAPSHOT_MAX, SNAPSHOT_DAYS)
        return sid
    d = _snap_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    _prune(d)
    return sid


def _prune(d: Path) -> None:
    files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime)
    cutoff = time.time() - SNAPSHOT_DAYS * 86400
    for p in files[:-SNAPSHOT_MAX] if len(files) > SNAPSHOT_MAX else []:
        p.unlink(missing_ok=True)
    for p in files:
        if p.exists() and p.stat().st_mtime < cutoff:
            p.unlink(missing_ok=True)


def load_snapshot(sid: str | None) -> dict | None:
    if not sid or not re.fullmatch(r"[0-9a-f]{32}", str(sid)):
        return None
    from . import persist
    if persist.using_database():
        return persist.snapshot_get(sid)
    p = _snap_dir() / f"{sid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _snap_result(snap: dict) -> tuple[list[Line], list[tuple[Word, int]]]:
    """Lines and indexed words of a snapshot (older snapshots have no word list)."""
    if snap.get("words"):
        lines: list[Line] = [Line(words=[]) for _ in range(max((r[5] for r in snap["words"]), default=-1) + 1)]
        words = []
        for t, x, y, w, h, li in snap["words"]:
            wd = Word(t, 99.0, x, y, w, h)
            lines[li].words.append(wd)
            words.append((wd, li))
        return lines, words
    lines = [Line(words=[Word(t, 99.0, x, y, w, h) for t, x, y, w, h in ws]) for ws in snap["lines"]]
    return lines, [(w, li) for li, ln in enumerate(lines) for w in ln.words]


def _lines_of(snap: dict) -> list[Line]:
    return _snap_result(snap)[0]


# ── identity and fingerprint ────────────────────────────────────────────────
def identity_keys(supplier_name: str | None, registration_no: str | None = None, sst: str | None = None,
                  tin: str | None = None) -> list[str]:
    """Most stable first: printed IDs survive an OCR misreading of the name."""
    keys = []
    for prefix, v in (("reg", registration_no), ("sst", sst), ("tin", tin)):
        if v:
            keys.append(f"{prefix}:{re.sub(r'[^A-Z0-9]', '', str(v).upper())}")
    sk = supplier_key(supplier_name)
    if sk:
        keys.append(f"name:{sk}")
    return keys


def fingerprint(lines: list[Line], item_lines: set[int] | None = None) -> list[str]:
    """
    The fixed words of a layout: label words ("PO", "No:", "Date:"), headings
    in capitals with no digits ("SUPPLIER", "DELIVERY ADDRESS"), the item
    table's header, and the totals labels. Names, addresses and item text
    change from one document to the next and are left out as far as can be
    told from one page; a second sample of the layout narrows it further.
    """
    item_lines = item_lines or set()
    out: set[str] = set()
    for li, ln in enumerate(lines):
        if li in item_lines:
            continue
        ws = ln.words
        for k, w in enumerate(ws):
            t = _tok(w.text)
            if len(t) < 2 or re.search(r"\d", w.text):
                continue
            is_label = w.text.rstrip().endswith(":") or (k + 1 < len(ws) and ws[k + 1].text.startswith(":"))
            # a label phrase: the words just before a colon ("Phone No:", "PO No:")
            nxt_colon = any(v.text.rstrip().endswith(":") for v in ws[k:k + 3])
            caps = w.text.isupper() and len(t) >= 2
            if is_label or nxt_colon or (caps and not re.search(r"\d", ln.text)):
                out.add(t)
    return sorted(out)


def _fp_score(tpl_fp: list[str], page_fp: set[str]) -> float:
    if len(tpl_fp) < FINGERPRINT_MIN_WORDS:
        return 0.0
    return sum(1 for t in tpl_fp if t in page_fp) / len(tpl_fp)


def _template(store, keys: list[str], create: bool = False, fp: list[str] | None = None) -> dict | None:
    """The template for this document: by printed ID / name first, then by
    layout fingerprint. `create` makes one under `keys` when none matches."""
    layouts = store.data.setdefault("layouts", {})
    alias = store.data.setdefault("layout_alias", {})
    primary = next((alias[k] for k in keys if k in alias), None)
    if primary is None and fp:
        page = set(fp)
        best = max(((tid, _fp_score(t.get("fingerprint") or [], page)) for tid, t in layouts.items()),
                   key=lambda kv: kv[1], default=(None, 0.0))
        if best[0] is not None and best[1] >= FINGERPRINT_MATCH:
            primary = best[0]
    if primary is None:
        if not create or not keys:
            return None
        primary = keys[0]
    if create:
        for k in keys:
            alias[k] = primary
        return layouts.setdefault(primary, {"labels": {}, "fields": {}, "columns": {}, "count": 0})
    return layouts.get(primary)


def find_template(keys: list[str], result: OcrResult, item_lines: set[int] | None = None) -> tuple[dict | None, str]:
    """(template, how it was found: "id" | "name" | "layout" | "")."""
    store = get_store()
    alias = store.data.get("layout_alias", {})
    hit = next((k for k in keys if k in alias), None)
    if hit:
        return store.data.get("layouts", {}).get(alias[hit]), ("name" if hit.startswith("name:") else "id")
    fp = fingerprint(result.lines, item_lines)
    tpl = _template(store, [], fp=fp)
    return (tpl, "layout") if tpl else (None, "")


# ── geometry helpers ────────────────────────────────────────────────────────
def _box(ws: list[Word]) -> tuple[float, float, float, float]:
    return (min(w.x for w in ws), min(w.y for w in ws), max(w.right for w in ws), max(w.bottom for w in ws))


def _h(ws: list[Word]) -> float:
    return float(statistics.median([w.h for w in ws])) if ws else 10.0


def _same_row(a: Word, b: Word) -> bool:
    top, bot = max(a.y, b.y), min(a.bottom, b.bottom)
    return bot - top >= 0.4 * min(a.h, b.h)


def _left_anchor(val: list[Word], words: list[tuple[Word, int]], taken: set = frozenset()) -> list[Word] | None:
    """The label words just before the value on the same row, nearest first.
    `taken` = ids of words that are VALUES of other fields: never a label."""
    first = min(val, key=lambda w: w.x)
    h = _h(val)
    row = sorted((w for w, _ in words if w not in val and _same_row(w, first) and w.right <= first.x + 2),
                 key=lambda w: -w.right)
    out, edge = [], first.x
    for w in row:
        if edge - w.right > (8 * h if not out else 2.5 * h):
            break
        if not out and not re.search(r"[A-Za-z0-9]", w.text):
            edge = w.x                    # a lone ":" or "-" between label and value: step over it
            continue
        if not _labelish(w) or id(w) in taken:
            break
        out.append(w)
        edge = w.x
        if len(out) == 3:
            break
    return list(reversed(out)) or None


def _above_anchor(val: list[Word], words: list[tuple[Word, int]], taken: set = frozenset(),
                  fixed: set = frozenset()) -> list[Word] | None:
    """
    The heading printed over the value, in the value's own column.

    An anchor must be a FIXED part of the layout, printed the same on the next
    document. The line directly above a value often is not: under "Billed to:"
    come the customer's name, phone and address, and anchoring the phone to
    the NAME above it ("under Estelle Darcy") finds nothing on the next
    invoice, made out to someone else. So the search climbs: lines holding
    another field's value (`taken`) are skipped, and a line with one of the
    layout's fixed words (`fixed`: a colon label, a capitals heading) is
    preferred over plain text.
    """
    x0, y0, x1, _ = _box(val)
    h = _h(val)
    cands = [w for w, _ in words if w not in val and w.bottom <= y0 + 0.3 * h and y0 - w.bottom <= 8 * h
             and w.right >= x0 - h and w.x <= x1 + h]
    rows: list[list[Word]] = []
    for w in sorted(cands, key=lambda w: -w.bottom):
        if rows and rows[-1][0].bottom - w.bottom < 0.6 * h:
            rows[-1].append(w)
        else:
            rows.append([w])
    weak = None
    for row in rows:                                    # nearest line first
        lab = [w for w in sorted(row, key=lambda w: w.x) if _labelish(w) and id(w) not in taken]
        if not lab:
            continue
        if any(_tok(w.text) in fixed for w in lab):
            return lab[:4]                              # "Invoice No." beside its number, "Billed to:"
        if any(id(w) in taken for w in row):
            continue                                    # only another field's value: it changes every time
        weak = weak or lab[:4]
    return weak


def _anchor_occurrences(anchor: list[str], words: list[tuple[Word, int]]) -> list[list[Word]]:
    """Every place the anchor's words are printed consecutively on one row."""
    out = []
    n = len(anchor)
    ws = [w for w, _ in words]
    for i in range(len(ws) - n + 1):
        cand = ws[i:i + n]
        if [_tok(w.text) for w in cand] == anchor and all(_same_row(cand[0], c) for c in cand[1:]):
            out.append(cand)
    return out


def _run_start(hit: Word, row: list[Word], h: float) -> Word:
    """The first word of the run `hit` belongs to: back along the row until a
    column gap or a label ("14" for a hit on "November" in "14 November 2026")."""
    cur = hit
    for w in sorted((w for w in row if w.right <= hit.x + 1 and w is not hit), key=lambda w: -w.right):
        if cur.x - w.right > 2.5 * h or (_labelish(w) and w.text.rstrip().endswith(":")):
            break
        cur = w
    return cur


def _run_right(start: Word, row: list[Word], h: float) -> list[Word]:
    """`start` and the words after it on its row, until a wide gap or the next label."""
    out = [start]
    for w in sorted((w for w in row if w.x > start.x), key=lambda w: w.x):
        if w.x - out[-1].right > 2.5 * h:
            break                                       # a column gap: the value has ended
        if _labelish(w) and (w.text.rstrip().endswith(":") or
                             any(v.text.startswith(":") for v in row if 0 <= v.x - w.right < h)):
            break                                       # the next label on the row ("Attn:")
        out.append(w)
    return out


# ── learning ────────────────────────────────────────────────────────────────
def _money_lines(lines: list[Line], start: int, skip: set) -> list[tuple[int, float]]:
    """(line index, rightmost amount) for every bill line."""
    out = []
    for i in range(max(0, start), len(lines)):
        if i in skip:
            continue
        moneys = [t for t in _items.tokenize(lines[i]) if t.kind == "money"]
        if moneys:
            m = moneys[-1]
            out.append((i, -m.value if m.negative else m.value))
    return out


def _locate_amount(field: str, value: float, cands: list[tuple[int, float]]) -> list[int] | None:
    exact = [i for i, v in cands if abs(abs(v) - value) < 0.005]
    if len(exact) == 1:
        return exact
    if exact:
        return None                       # the same amount on several lines: cannot tell which
    if field in ("discount_amount", "charge_amount"):
        want_negative = field == "discount_amount"
        pool = [(i, abs(v)) for i, v in cands if (v < 0) == want_negative or (not want_negative and v > 0)]
        found = []
        for r in range(2, min(4, len(pool)) + 1):
            for combo in combinations(pool, r):
                if abs(sum(v for _, v in combo) - value) < 0.005:
                    found.append([i for i, _ in combo])
            if found:
                break
        if len(found) == 1:
            return found[0]
    return None


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _value_forms(field: str, value: str) -> list[str]:
    from .annotate import _variants
    forms = _variants(str(value)) if field in ("issue_date", "issue_time") else [str(value)]
    return [f for f in (_norm_alnum(x) for x in forms) if len(f) >= 3]


def _find_block_words(lines: list[Line], value: str) -> list[Word] | None:
    """
    A value printed over several lines (an address): the words of each of its
    parts, found in order the way the review overlay boxes them
    (annotate._locate_block), so a confirmed address teaches the layout too.
    """
    from types import SimpleNamespace
    from .annotate import _locate_block
    boxes = _locate_block(SimpleNamespace(lines=lines), value, set())
    if not boxes:
        return None
    found = [w for ln in lines for w in ln.words
             if any(x0 - 1 <= (w.x + w.right) / 2 <= x1 + 1 and y0 - 1 <= (w.y + w.bottom) / 2 <= y1 + 1
                    for x0, y0, x1, y1 in boxes)]
    return found or None


def _find_value_words(lines: list[Line], field: str, value: str) -> list[Word] | None:
    """No words pointed at: find the value in the text (the older, guessing path)."""
    if field in ADDRESS_FIELDS:                   # several lines: matched part by part
        return _find_block_words(lines, value)
    forms = _value_forms(field, value)
    if not forms:
        return None
    for ln in lines:
        norms = [_norm_alnum(w.text) for w in ln.words]
        for i in range(len(norms)):
            acc = ""
            for j in range(i, len(norms)):
                acc += norms[j]
                if any(acc == f for f in forms):
                    return ln.words[i:j + 1]
                if not any(f.startswith(acc) for f in forms):
                    break
    return None


def _glued_lead(first_word: str, field: str, value: str) -> str:
    """
    The label printed glued to the front of a value's first word: "INVOICE//"
    in "INVOICE//INV071124", "Tel:" in "Tel:603-62522348". The learned layout
    finds that whole word next time, so the label must be cut off again.
    """
    forms = _value_forms(field, value)
    if field.endswith("_phone"):
        digits = _norm_alnum(value)
        forms += ["0" + digits[2:]] if digits.startswith("60") else []
    for i in range(1, len(first_word)):
        if first_word[i - 1].isalnum() or not re.search(r"[A-Za-z]", first_word[:i]):
            continue                                    # a label has letters and ends in punctuation: "No.:", "Tel:"
        rest = _norm_alnum(first_word[i:])
        if rest and any(f.startswith(rest) or rest.startswith(f) for f in forms):
            while i < len(first_word) and not first_word[i].isalnum():
                i += 1                                   # all of it: "INVOICE//", not "INVOICE/"
            return first_word[:i]
    return ""


def _rule_for(val: list[Word], words: list[tuple[Word, int]], pw: float, ph: float, line_of: dict,
              taken: set = frozenset(), fixed: set = frozenset()) -> dict:
    """Where a value sits, relative to the nearest fixed label."""
    h = _h(val)
    x0, y0, x1, y1 = _box(val)
    n_lines = len({line_of[id(w)] for w in val})
    base = {"lines": n_lines, "words": len(val)}
    left = _left_anchor(val, words, taken)
    if left:
        a = _box(left)
        return {**base, "rel": "left", "anchor": [_tok(w.text) for w in left], "dx": (x0 - a[2]) / h,
                "apos": [(a[0] + a[2]) / 2 / pw, (a[1] + a[3]) / 2 / ph]}
    above = _above_anchor(val, words, taken, fixed)
    if above:
        a = _box(above)
        # dx: left edges (a left-aligned block); dxr: right edges (a right-aligned
        # one, where a longer value starts further left: "14 November 2026").
        return {**base, "rel": "above", "anchor": [_tok(w.text) for w in above], "dx": (x0 - a[0]) / h,
                "dxr": (x1 - a[2]) / h, "dy": (y0 - a[3]) / h, "apos": [(a[0] + a[2]) / 2 / pw, (a[1] + a[3]) / 2 / ph]}
    return {**base, "rel": "pos", "anchor": [], "box": [x0 / pw, y0 / ph, x1 / pw, y1 / ph]}


def _same_rule(a: dict, b: dict) -> bool:
    return a.get("rel") == b.get("rel") and a.get("anchor") == b.get("anchor")


def _record_rule(store_rules: dict, key: str, rule: dict) -> dict:
    e = store_rules.get(key)
    if e and "rel" in e and _same_rule(e, rule):
        e["count"] += 1
        for k in ("dx", "dxr", "dy", "box", "apos", "lines", "words"):
            if k in rule:
                e[k] = rule[k]              # keep the latest geometry
    else:
        e = {**rule, "count": 1}            # new, or a newer correction replaces the old rule
        store_rules[key] = e
    return e


def _item_header(lines: list[Line], first_item_line: int) -> Line | None:
    """The nearest row above the first item row with two or more label words."""
    for li in range(first_item_line - 1, max(-1, first_item_line - 4), -1):
        if li < 0:
            break
        if sum(1 for w in lines[li].words if _labelish(w)) >= 2:
            return lines[li]
    return None


def _column_label(marked: list[Word], header: Line) -> str | None:
    """The header words standing over the marked words ("QTY", "ITEM CODE")."""
    x0, _, x1, _ = _box(marked)
    cx = (x0 + x1) / 2
    hws = sorted((w for w in header.words if _labelish(w)), key=lambda w: w.x)
    if not hws:
        return None
    best = min(hws, key=lambda w: abs((w.x + w.right) / 2 - cx) if not (w.x <= cx <= w.right) else -1)
    group = [best]
    i = hws.index(best)
    h = _h(hws)
    for j in range(i - 1, -1, -1):              # "ITEM" + "CODE" are one column under two words
        if group[0].x - hws[j].right < 0.8 * h:
            group.insert(0, hws[j])
        else:
            break
    for j in range(i + 1, len(hws)):
        if hws[j].x - group[-1].right < 0.8 * h:
            group.append(hws[j])
        else:
            break
    return " ".join(_tok(w.text) for w in group)


def learn(snapshot: dict, final: dict[str, str | None], supplier_name: str | None,
          marks: dict[str, list[int]] | None = None, item_marks: list[dict] | None = None) -> dict:
    """
    Learn from one saved invoice.
      final       field -> the value the user saved (corrected or confirmed)
      marks       field -> indices of the words the user pointed at (optional)
      item_marks  per item: part -> word indices (optional)
    Returns what was learned, for the API response.
    """
    store = get_store()
    lines, words = _snap_result(snapshot)
    pw = snapshot.get("page_width") or max((w.right for w, _ in words), default=1)
    ph = snapshot.get("page_height") or max((w.bottom for w, _ in words), default=1)
    line_of = {id(w): li for w, li in words}
    marks = {k: [i for i in v if isinstance(i, int) and 0 <= i < len(words)]
             for k, v in (marks or {}).items() if isinstance(v, list)}
    keys = identity_keys(supplier_name or final.get("supplier_name"), final.get("registration_no"),
                         final.get("sst"), final.get("tin"))
    item_lines = set(snapshot.get("item_lines") or [])
    fp = fingerprint(lines, item_lines)
    learned = {"labels": [], "fields": [], "columns": [], "template": None, "training_record": None}
    if not keys and len(fp) < FINGERPRINT_MIN_WORDS:
        return learned
    if not keys:
        keys = ["layout:" + hashlib.md5(" ".join(fp).encode()).hexdigest()[:12]]
    with store._lock:
        tpl = _template(store, keys, create=True)
        tpl["count"] += 1
        tpl.setdefault("columns", {})
        old_fp = tpl.get("fingerprint")
        tpl["fingerprint"] = sorted(set(old_fp) & set(fp)) if old_fp and \
            len(set(old_fp) & set(fp)) >= FINGERPRINT_MIN_WORDS else fp
        if supplier_name or final.get("supplier_name"):
            tpl["supplier_name"] = supplier_name or final.get("supplier_name")
        learned["template"] = {"keys": keys, "fixed_words": len(tpl["fingerprint"])}
        glob = store.data.setdefault("labels_global", {})
        skey = keys[0]

        # 1. bill amounts -> the label of the line they are printed on
        start = snapshot.get("summary_start") or 0
        cands = _money_lines(lines, start, item_lines)
        for field, family in SUMMARY_FAMILY.items():
            raw = final.get(field)
            try:
                value = abs(float(str(raw).replace(",", "").replace("RM", "").replace("$", "")))
            except (TypeError, ValueError):
                continue
            if marks.get(field):
                where = sorted({words[i][1] for i in marks[field]})
            elif value == 0:
                continue                      # 0.00 is printed on too many lines to say which
            else:
                where = _locate_amount(field, value, cands)
            for i in where or []:
                label = _items.line_label(lines[i].text)
                if not label:
                    continue
                e = tpl["labels"].setdefault(label, {"family": family, "count": 0})
                if e["family"] != family:
                    e.update({"family": family, "count": 0})      # a newer correction wins
                e["count"] += 1
                g = glob.setdefault(label, {})
                gf = g.setdefault(family, {"count": 0, "suppliers": []})
                gf["count"] += 1
                if skey not in gf["suppliers"]:
                    gf["suppliers"].append(skey)
                learned["labels"].append({"label": label, "family": family})

        # 2. header fields -> where they sit relative to a FIXED label.
        # First find every field's words: one field's value must never serve
        # as another field's label (the phone is not "under Estelle Darcy").
        value_words: dict[str, list[Word]] = {}
        for field in HEADER_FIELDS:
            v = final.get(field)
            if not v:
                continue
            if marks.get(field):
                val = [words[i][0] for i in sorted(marks[field])]
            else:
                val = _find_value_words(lines, field, v)
            if val:
                value_words[field] = val
        all_values = {id(w) for ws in value_words.values() for w in ws}
        fixed = set(fp)
        for val in value_words.values():                  # a label in front of any value is fixed too
            fixed |= {_tok(w.text) for w in (_left_anchor(val, words, all_values) or [])}
        for field, val in value_words.items():
            taken = {id(w) for f2, ws in value_words.items() if f2 != field for w in ws}
            rule = _rule_for(val, words, pw, ph, line_of, taken, fixed)
            e = _record_rule(tpl["fields"], field, rule)
            lead = _glued_lead(val[0].text, field, str(final.get(field)))
            if lead:
                e["lead"] = lead
            else:
                e.pop("lead", None)
            learned["fields"].append({"field": field, "rel": e["rel"], "anchor": " ".join(e["anchor"]),
                                      "pointed": bool(marks.get(field))})

        # 3. item table -> which column heading holds which part
        first_item = min(item_lines) if item_lines else None
        for it in item_marks or []:
            for part, idx in (it or {}).items():
                role = ITEM_PART_ROLE.get(part)
                idx = [i for i in idx or [] if isinstance(i, int) and 0 <= i < len(words)] \
                    if isinstance(idx, list) else []
                if not role or not idx:
                    continue
                marked = [words[i][0] for i in idx]
                row_line = min(words[i][1] for i in idx)
                header = _item_header(lines, min(first_item, row_line) if first_item is not None else row_line)
                label = _column_label(marked, header) if header is not None else None
                if label and tpl["columns"].get(role) != label:
                    tpl["columns"][role] = label
                    learned["columns"].append({"part": part, "column": label})
        store._save()

    if marks:
        try:
            learned["training_record"] = _save_training_record(snapshot, words, marks, item_marks or [])
        except Exception as e:                            # a record is a bonus; learning already happened
            learned["training_record"] = f"not saved: {str(e)[:80]}"
    return learned


def _save_training_record(snapshot: dict, words: list[tuple[Word, int]], marks: dict, item_marks: list) -> str:
    """The pointed words become a verified, human-labelled record for the layout model."""
    from kie.schema import FIELD_TO_ENTITY, bio, save_record
    ent = ["O"] * len(words)
    span = [-1] * len(words)
    sid = 0

    def put(idx: list[int], entity: str) -> None:
        nonlocal sid
        for i in sorted(idx):
            if 0 <= i < len(words):
                ent[i], span[i] = entity, sid
        sid += 1

    for field, idx in marks.items():
        if field in FIELD_TO_ENTITY and idx:
            put(idx, FIELD_TO_ENTITY[field])
    part_ent = {"description": "ITEM_DESC", "quantity": "ITEM_QTY", "unit_price": "ITEM_PRICE",
                "total_excluding_tax": "ITEM_AMOUNT", "discount_amount": "ITEM_DISCOUNT"}
    for it in item_marks:
        for part, idx in (it or {}).items():
            if part in part_ent and isinstance(idx, list) and idx:
                put([i for i in idx if isinstance(i, int)], part_ent[part])
    labels = ["O" if e == "O" else bio(e, i == 0 or ent[i - 1] != e or span[i - 1] != span[i])
              for i, e in enumerate(ent)]
    rec = {"id": f"own_corr_{snapshot['id']}", "source": "own", "image": None,
           "width": int(snapshot.get("page_width") or 1000), "height": int(snapshot.get("page_height") or 1000),
           "words": [{"text": w.text, "box": [int(w.x), int(w.y), int(w.right), int(w.bottom)]} for w, _ in words],
           "labels": labels, "verified": True, "meta": {"from": "correction"}}
    from . import persist
    if persist.using_database():                       # kept for retraining: python -m app.persist export
        persist.log_append("kie_own", rec)
    else:
        save_record(rec, _own_dir())
    return rec["id"]


# ── applying ────────────────────────────────────────────────────────────────
def learned_labels(keys: list[str], tpl: dict | None = None) -> dict[str, str]:
    """label -> family for one receipt: confirmed global labels, then this template's (which win)."""
    store = get_store()
    out: dict[str, str] = {}
    for label, fams in store.data.get("labels_global", {}).items():
        total = sum(f["count"] for f in fams.values())
        fam, e = max(fams.items(), key=lambda kv: kv[1]["count"])
        if (e["count"] >= GLOBAL_MIN_COUNT and len(e["suppliers"]) >= GLOBAL_MIN_SUPPLIERS
                and e["count"] / max(total, 1) >= GLOBAL_MIN_SHARE):
            out[label] = fam
    tpl = tpl if tpl is not None else _template(store, keys)
    if tpl:
        out.update({label: e["family"] for label, e in tpl.get("labels", {}).items()})
    return out


def _template_value(field: str, tail: str) -> str | None:
    from .extract import _model_value
    if field in ADDRESS_FIELDS:                          # lines read down, joined as the rules join them
        parts = [p.strip(" ,") for p in tail.split("\n") if p.strip(" ,")]
        return ", ".join(parts) or None
    tail = " ".join(tail.split("\n"))
    tail = tail.strip(" :.-#")
    if not tail:
        return None
    if field == "invoice_number":
        tok = tail.split()[0].strip(" :#")
        return tok if re.search(r"\d", tok) else None
    if field in ("supplier_phone", "buyer_phone"):
        from .extract import _phone_value
        return _phone_value(tail)                        # Malaysian as digits, any other as printed
    if field == "payment_mode":
        return tail
    return _model_value(field, tail)


def _read_rule(rule: dict, result: OcrResult) -> str | None:
    words = page_words(result)
    pw = result.page_width or max((w.right for w, _ in words), default=1)
    ph = result.page_height or max((w.bottom for w, _ in words), default=1)
    if rule["rel"] == "pos":
        # No label: the value starts where it started last time (relative to
        # the page), and runs to the right like any value.
        bx = rule["box"]
        hs = _h([w for w, _ in words])
        hv = (bx[3] - bx[1]) * ph / max(1, rule.get("lines", 1))
        sx, sy = bx[0] * pw, bx[1] * ph
        starts = [w for w, _ in words if abs(w.x - sx) <= 2 * hs and sy - 0.6 * hv <= w.y <= sy + 0.6 * hv]
        if not starts:
            return None
        first = min(starts, key=lambda w: (abs(w.y - sy), abs(w.x - sx)))
        return _read_down(first, [w for w, _ in words], max(hs, first.h * 0.6), rule.get("lines", 1))
    occ = _anchor_occurrences(rule["anchor"], words)
    if not occ:
        return None
    ax, ay = rule.get("apos") or [0.5, 0.5]
    anchor = min(occ, key=lambda ws: abs((_box(ws)[0] + _box(ws)[2]) / 2 / pw - ax)
                 + abs((_box(ws)[1] + _box(ws)[3]) / 2 / ph - ay))
    a = _box(anchor)
    h = _h(anchor)
    others = [w for w, _ in words if w not in anchor]
    if rule["rel"] == "left":
        row = [w for w in others if _same_row(w, anchor[-1]) and w.x >= a[2] - 1]
        start = [w for w in row if w.x <= a[2] + (rule.get("dx", 0) + 3) * h]
        if not start:
            return None
        return " ".join(w.text for w in _run_right(min(start, key=lambda w: w.x), row, h))
    # "above": the value starts under the heading, in its column
    want_x = a[0] + rule.get("dx", 0) * h
    want_y = a[3] + rule.get("dy", 0) * h
    below = [w for w in others if w.y >= a[3] - 0.3 * h and w.y <= want_y + 3 * h + h]
    starts = [w for w in below if abs(w.x - want_x) <= 2.5 * h]
    if "dxr" in rule:                                   # or ending where it ended (right-aligned)
        want_r = a[2] + rule["dxr"] * h
        starts += [w for w in below if abs(w.right - want_r) <= 2.5 * h and w not in starts]
    if not starts:
        return None
    hit = min(starts, key=lambda w: (round(abs(w.y - want_y) / h), abs(w.x - want_x)))
    first = _run_start(hit, [w for w in others if _same_row(w, hit)], h)
    return _read_down(first, others, h, rule.get("lines", 1))


def _read_down(first: Word, others: list[Word], h: float, n_lines: int) -> str:
    """The value starting at `first`: its run of words, then as many lines
    below it, aligned at the same left edge, as the value had when learned."""
    out_lines = []
    cur = first
    for _ in range(max(1, n_lines)):
        row = [w for w in others if _same_row(w, cur)]
        out_lines.append(" ".join(w.text for w in _run_right(cur, row, h)))
        nxt = [w for w in others if w.y > cur.bottom - 0.2 * h and w.y <= cur.bottom + 1.5 * h
               and abs(w.x - cur.x) <= 2.5 * h]
        if not nxt:
            break
        cur = min(nxt, key=lambda w: w.y)
    return "\n".join(out_lines)                        # _template_value joins: ", " for an address, " " otherwise


def apply_template(result: OcrResult, keys: list[str], field_map: dict, tpl: dict | None = None,
                   how: str = "") -> list[str]:
    """
    Read header fields where the template says they are. A value the user
    confirmed or corrected before beats the general rules: the rules' differing
    value is kept as a candidate. Returns the fields it set.
    """
    from .extract import FieldResult
    if tpl is None:
        tpl = _template(get_store(), keys)
    if not tpl:
        return []
    changed = []
    lines = result.lines
    for field, e in tpl.get("fields", {}).items():
        if field not in HEADER_FIELDS:
            continue                                       # e.g. a payment-mode rule saved by an older version
        if "rel" in e:
            try:
                tail = _read_rule(e, result)
            except Exception:
                tail = None
            lead = e.get("lead") or ""
            if tail and lead and tail.lower().startswith(lead.lower()):
                tail = tail[len(lead):]                    # "INVOICE//INV071124" -> "INV071124"
            v = _template_value(field, tail) if tail else None
        else:                                              # a rule learned before pointing existed
            v = _legacy_rule_value(field, e, lines)
        if not v:
            continue
        f = field_map.get(field)
        conf = 92.0 if e["count"] >= 2 else 86.0
        same_block = (field in ADDRESS_FIELDS and f is not None and f.value
                      and _norm_alnum(str(f.value).split(",")[0]) == _norm_alnum(v.split(",")[0]))
        if same_block or (f is not None and f.value and _norm_alnum(f.value) == _norm_alnum(v)):
            # Agreement. For an address starting on the same line as the rules'
            # one, the rules' block is kept: they read until the block ends,
            # the layout only as many lines as last time.
            f.confidence = max(f.confidence, conf)
            f.source = f.source if "template" in f.source else f"{f.source}+template"
        else:
            old = [f.value] + list(f.candidates) if f is not None and f.value else []
            field_map[field] = FieldResult(field, v, conf, "template", [v] + [c for c in old if c and c != v][:2])
            changed.append(field)
    if tpl.get("supplier_name") and "supplier_name" in field_map:
        f = field_map["supplier_name"]
        name = tpl["supplier_name"]
        if f.value != name and any(k.startswith(("reg:", "sst:", "tin:")) for k in keys):
            # Recognised by a printed ID: the confirmed name beats an OCR guess.
            f.candidates = [name] + [c for c in [f.value] + f.candidates if c and c != name][:2]
            f.value, f.source, f.confidence = name, "template", max(f.confidence, 90.0)
            changed.append("supplier_name")
    return changed


def _legacy_rule_value(field: str, e: dict, lines: list[Line]) -> str | None:
    label_words = e["label"].split()
    for i, ln in enumerate(lines):
        if e["where"] == "same":
            ws = ln.words
            norms = [re.sub(r"[^a-z]", "", w.text.lower()) for w in ws]
            hit = next((k for k in range(len(ws) - len(label_words) + 1)
                        if norms[k:k + len(label_words)] == label_words), None)
            if hit is None:
                continue
            tail = " ".join(w.text for w in ws[hit + len(label_words):])
        else:
            lab = _items.line_label(ln.text)
            if not lab or " ".join(lab.split()[-2:]) != e["label"] or i + 1 >= len(lines):
                continue
            tail = lines[i + 1].text
        v = _template_value(field, tail)
        if v:
            return v
    return None


def column_hints(tpl: dict | None) -> dict[str, str]:
    return dict((tpl or {}).get("columns") or {})


# ── admin ───────────────────────────────────────────────────────────────────
def stats() -> dict:
    store = get_store()
    glob = store.data.get("labels_global", {})
    return {"supplier_templates": len(store.data.get("layouts", {})),
            "global_labels_active": len(learned_labels([])),
            "global_labels_seen": len(glob)}


def list_labels() -> dict:
    store = get_store()
    return {"global": store.data.get("labels_global", {}),
            "active_global": learned_labels([]),
            "suppliers": {k: {"supplier_name": v.get("supplier_name"), "count": v.get("count"),
                              "labels": v.get("labels"), "fields": v.get("fields"),
                              "columns": v.get("columns"), "fixed_words": v.get("fingerprint")}
                          for k, v in store.data.get("layouts", {}).items()}}


def forget_label(label: str) -> bool:
    """Remove a learned bill label everywhere (an admin undo)."""
    store = get_store()
    label = _items.line_label(label)
    hit = False
    with store._lock:
        if store.data.get("labels_global", {}).pop(label, None) is not None:
            hit = True
        for tpl in store.data.get("layouts", {}).values():
            if tpl.get("labels", {}).pop(label, None) is not None:
                hit = True
        store._save()
    return hit


def forget_template(key: str) -> bool:
    """Remove a whole learned layout (by any of its keys: reg:…, name:…, layout:…)."""
    store = get_store()
    with store._lock:
        alias = store.data.setdefault("layout_alias", {})
        tid = alias.get(key, key)
        hit = store.data.get("layouts", {}).pop(tid, None) is not None
        for k in [k for k, v in alias.items() if v == tid]:
            alias.pop(k, None)
        store._save()
    return hit
