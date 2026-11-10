"""
Stage 6b — learning LAYOUTS from corrections (no retraining, no model).

memory.py already remembers an item's classification code and a supplier's
TIN / SST / phone. This module remembers WHERE each value sat, so a receipt
whose layout the rules misread is read correctly the next time:

  1. /extract keeps a SNAPSHOT of the lines it read (text + word boxes) and
     returns its `extraction_id`.
  2. When the user saves the invoice, Node sends that id back with the final
     values in POST /corrections.
  3. Each final value is found on the snapshot, and the LABEL beside it is
     learned:
       * bill amounts   the line's label -> its family
                        ("amount settled" -> total, "redeemed shopee coins" -> discount)
       * header fields  the words right before the value, or the line above it
                        ("receipt number" -> invoice number)
  4. Learned per SUPPLIER (a layout template, used from the very next receipt
     of that supplier) and GLOBALLY (a bill label confirmed at 3+ receipts of
     2+ different suppliers, applied to every receipt).

A supplier is recognised by its registration number, SST number or TIN when
the rules printed one — these do not change when the OCR misreads the name —
and by its normalised name otherwise.

Learning is deliberately conservative: an amount that appears on several
lines (495.75 as gross total, nett total and card payment) is not learned
from, because which of those lines the user meant cannot be known.

Snapshots hold receipt text. They are kept next to the learning store
(data/snapshots/), at most SNAPSHOT_MAX of them and for SNAPSHOT_DAYS days.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

from . import items as _items
from .memory import get_store, supplier_key
from .ocr import Line, OcrResult, Word

SNAPSHOT_MAX = int(os.getenv("SNAPSHOT_MAX", "1000"))
SNAPSHOT_DAYS = int(os.getenv("SNAPSHOT_DAYS", "30"))
GLOBAL_MIN_COUNT, GLOBAL_MIN_SUPPLIERS, GLOBAL_MIN_SHARE = 3, 2, 0.8

SUMMARY_FAMILY = {"subtotal": "subtotal", "discount_amount": "discount", "charge_amount": "charge",
                  "total_tax_amount": "tax", "rounding_amount": "rounding", "total_payable": "total",
                  "paid_amount": "payment", "change_amount": "change"}
HEADER_FIELDS = ("invoice_number", "issue_date", "issue_time", "buyer_name", "registration_no", "sst", "tin",
                 "supplier_phone", "payment_mode")


def _snap_dir() -> Path:
    return Path(os.getenv("SNAPSHOT_DIR", str(Path(get_store().path).parent / "snapshots")))


# ── snapshots ───────────────────────────────────────────────────────────────
def save_snapshot(result: OcrResult, payload: dict) -> str:
    sid = uuid.uuid4().hex
    d = _snap_dir()
    d.mkdir(parents=True, exist_ok=True)
    regions = payload.get("regions") or {}
    snap = {
        "id": sid, "t": int(time.time()), "page_width": result.page_width, "page_height": result.page_height,
        "lines": [[[w.text, w.x, w.y, w.w, w.h] for w in ln.words] for ln in result.lines],
        "summary_start": regions.get("summary_start_line"),
        "item_lines": sorted({i for ids in regions.get("item_lines") or [] for i in ids}),
        "values": {k: f.get("value") for k, f in payload.get("fields", {}).items()},
    }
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
    p = _snap_dir() / f"{sid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _lines_of(snap: dict) -> list[Line]:
    return [Line(words=[Word(t, 99.0, x, y, w, h) for t, x, y, w, h in ws]) for ws in snap["lines"]]


# ── identity ────────────────────────────────────────────────────────────────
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


def _template(store, keys: list[str], create: bool = False) -> dict | None:
    layouts = store.data.setdefault("layouts", {})
    alias = store.data.setdefault("layout_alias", {})
    primary = next((alias[k] for k in keys if k in alias), None)
    if primary is None:
        if not create or not keys:
            return None
        primary = keys[0]
    for k in keys:
        alias[k] = primary
    return layouts.setdefault(primary, {"labels": {}, "fields": {}, "count": 0}) if create else layouts.get(primary)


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


def _find_header(lines: list[Line], field: str, value: str) -> tuple[str, str] | None:
    """(label, where) for a header value: words right before it, or the line above."""
    forms = _value_forms(field, value)
    if not forms:
        return None
    for i, ln in enumerate(lines):
        norms = [_norm_alnum(w.text) for w in ln.words]
        joined, starts = "", []
        for n in norms:
            starts.append(len(joined))
            joined += n
        for f in forms:
            pos = joined.find(f)
            if pos < 0:
                continue
            k = max(j for j, s in enumerate(starts) if s <= pos)
            label = _items.line_label(" ".join(w.text for w in ln.words[:k]))
            if label:
                return " ".join(label.split()[-2:]), "same"
            if i > 0:
                above = _items.line_label(lines[i - 1].text)
                if above:
                    return " ".join(above.split()[-2:]), "above"
            return None
    return None


def learn(snapshot: dict, final: dict[str, str | None], supplier_name: str | None) -> dict:
    """
    Learn from one saved invoice. `final` = field -> the value the user saved
    (corrected or confirmed). Returns what was learned, for the API response.
    """
    store = get_store()
    lines = _lines_of(snapshot)
    keys = identity_keys(supplier_name or final.get("supplier_name"), final.get("registration_no"),
                         final.get("sst"), final.get("tin"))
    learned = {"labels": [], "fields": []}
    if not keys:
        return learned
    with store._lock:
        tpl = _template(store, keys, create=True)
        tpl["count"] += 1
        if supplier_name or final.get("supplier_name"):
            tpl["supplier_name"] = supplier_name or final.get("supplier_name")
        glob = store.data.setdefault("labels_global", {})
        skey = keys[0]

        start = snapshot.get("summary_start") or 0
        cands = _money_lines(lines, start, set(snapshot.get("item_lines") or []))
        for field, family in SUMMARY_FAMILY.items():
            raw = final.get(field)
            try:
                value = abs(float(raw))
            except (TypeError, ValueError):
                continue
            if value == 0:
                continue                  # 0.00 is printed on too many lines to say which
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

        for field in HEADER_FIELDS:
            v = final.get(field)
            if not v:
                continue
            hit = _find_header(lines, field, v)
            if not hit:
                continue
            label, where = hit
            e = tpl["fields"].setdefault(field, {"label": label, "where": where, "count": 0})
            if e["label"] != label or e["where"] != where:
                e.update({"label": label, "where": where, "count": 0})
            e["count"] += 1
            learned["fields"].append({"field": field, "label": label, "where": where})
        store._save()
    return learned


# ── applying ────────────────────────────────────────────────────────────────
def learned_labels(keys: list[str]) -> dict[str, str]:
    """label -> family for one receipt: confirmed global labels, then this supplier's (which win)."""
    store = get_store()
    out: dict[str, str] = {}
    for label, fams in store.data.get("labels_global", {}).items():
        total = sum(f["count"] for f in fams.values())
        fam, e = max(fams.items(), key=lambda kv: kv[1]["count"])
        if (e["count"] >= GLOBAL_MIN_COUNT and len(e["suppliers"]) >= GLOBAL_MIN_SUPPLIERS
                and e["count"] / max(total, 1) >= GLOBAL_MIN_SHARE):
            out[label] = fam
    tpl = _template(store, keys)
    if tpl:
        out.update({label: e["family"] for label, e in tpl.get("labels", {}).items()})
    return out


def _template_value(field: str, tail: str) -> str | None:
    from .extract import RE_MY_PHONE, _model_value
    tail = tail.strip(" :.-#")
    if not tail:
        return None
    if field == "invoice_number":
        tok = tail.split()[0].strip(" :#")
        return tok if re.search(r"\d", tok) else None
    if field == "supplier_phone":
        m = RE_MY_PHONE.search(tail)
        return re.sub(r"[-\s]", "", m.group(1)) if m else None
    return _model_value(field, tail)


def apply_template(result: OcrResult, keys: list[str], field_map: dict) -> list[str]:
    """
    Read header fields where this supplier's template says they are. A value
    the user confirmed or corrected before beats the general rules: rules'
    differing value is kept as a candidate. Returns the fields it set.
    """
    from .extract import FieldResult
    tpl = _template(get_store(), keys)
    if not tpl:
        return []
    changed = []
    lines = result.lines
    for field, e in tpl.get("fields", {}).items():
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
            if not v:
                continue
            f = field_map.get(field)
            conf = 92.0 if e["count"] >= 2 else 86.0
            if f is not None and f.value and _norm_alnum(f.value) == _norm_alnum(v):
                f.confidence = max(f.confidence, conf)
                f.source = f.source if "template" in f.source else f"{f.source}+template"
            else:
                old = [f.value] + list(f.candidates) if f is not None and f.value else []
                field_map[field] = FieldResult(field, v, conf, "template", [v] + [c for c in old if c and c != v][:2])
                changed.append(field)
            break
    if tpl.get("supplier_name") and "supplier_name" in field_map:
        f = field_map["supplier_name"]
        name = tpl["supplier_name"]
        if f.value != name and any(k.startswith(("reg:", "sst:", "tin:")) for k in keys):
            # Recognised by a printed ID: the confirmed name beats an OCR guess.
            f.candidates = [name] + [c for c in [f.value] + f.candidates if c and c != name][:2]
            f.value, f.source, f.confidence = name, "template", max(f.confidence, 90.0)
            changed.append("supplier_name")
    return changed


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
                              "labels": v.get("labels"), "fields": v.get("fields")}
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
