"""
Objective 3, part 2: field extraction and mapping accuracy.

    python -m evaluate.evaluate_fields --dir evaluate/data [--engine rapid|tesseract]

For each receipt_NN.jpg add receipt_NN.json holding the correct values:

    {
      "supplier_name": "SYARIKAT MAJU JAYA SDN BHD",
      "tin": "C2345678901",
      "invoice_number": "INV-2026-0085",
      "issue_date": "2026-08-15",
      "total_excluding_tax": "4099.00",
      "total_tax_amount": "245.94",
      "total_payable": "4345.00",
      "items": [
        {"description": "Consultation Fee", "quantity": 2, "unit_price": 350.00,
         "total_excluding_tax": 700.00, "classification_code": "022"}
      ]
    }

"items" is optional. When present the script also reports line-item
recall/precision (matched on description similarity + amount), and the
classification-code accuracy on matched items.

Reports, per field:
    precision = correct / extracted        (when it answers, is it right?)
    recall    = correct / present          (does it answer at all?)
    F1

Also reports the CONFIDENCE CALIBRATION table, which is the number that
actually matters for your system: if a field is marked >=90% confident, how
often is it truly correct? A system that says 95% and is right 60% of the
time is worse than useless — users stop checking.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from app.classify import get_model
from app.extract import extract_all
from app.ocr import resolve_engine, run_ocr
from app.preprocess import preprocess

MONEY_FIELDS = {"total_excluding_tax", "total_tax_amount", "total_payable", "rounding_amount", "subtotal",
                "discount_amount", "charge_amount", "total_including_tax"}


def _sim(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a.upper().replace(" ", ""), b.upper().replace(" ", "")).ratio()


def match_items(got: list[dict], truth: list[dict]) -> list[tuple[dict, dict]]:
    """Greedy match on description similarity, tie-broken by amount."""
    pairs, used = [], set()
    for t in truth:
        best, best_s = None, 0.0
        for i, g in enumerate(got):
            if i in used:
                continue
            s = _sim(g["description"], t["description"])
            if abs(float(g["total_excluding_tax"]) - float(t.get("total_excluding_tax", -1))) < 0.011:
                s += 0.3
            if s > best_s:
                best, best_s = i, s
        if best is not None and best_s >= 0.6:
            used.add(best)
            pairs.append((got[best], t))
    return pairs


def source_group(source: str) -> str:
    """rules / template (learned layout) / model (layout model) / llm / memory."""
    s = str(source or "")
    for name in ("template", "llm", "model", "memory"):
        if name in s:
            return name
    return "rules"


def matches(field: str, got, expected) -> bool:
    if got is None or expected is None:
        return got == expected
    g, e = str(got).strip(), str(expected).strip()
    if field in MONEY_FIELDS:
        try:
            return abs(float(g.replace(",", "")) - float(e.replace(",", ""))) < 0.01
        except ValueError:
            return False
    if field == "supplier_name":
        return g.upper().replace(" ", "") == e.upper().replace(" ", "")
    return g.upper() == e.upper()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="evaluate/data")
    ap.add_argument("--out", default="evaluate/field_results.json")
    ap.add_argument("--engine", default=None)
    args = ap.parse_args()
    engine = resolve_engine(args.engine)
    from app.kie_model import get_kie
    kie = get_kie()
    print(f"layout model: {'ON (' + getattr(kie, 'version', '?') + ')' if kie else 'off — rules only'}"
          f"   (KIE_DISABLE=1 forces rules only)\n")
    model = get_model()
    item_stats = {"truth": 0, "got": 0, "matched": 0, "amount_ok": 0, "qty_ok": 0, "code_ok": 0,
                  "amount_n": 0, "qty_n": 0, "code_n": 0}

    root = Path(args.dir)
    stats = defaultdict(lambda: {"correct": 0, "extracted": 0, "present": 0})
    bins = {"90-100": [0, 0], "75-89": [0, 0], "50-74": [0, 0], "0-49": [0, 0]}
    by_source: dict = defaultdict(lambda: {"90-100": [0, 0], "75-89": [0, 0], "50-74": [0, 0], "0-49": [0, 0]})
    per_file = []

    images = sorted(p for p in root.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_path in images:
        gt_path = img_path.with_suffix(".json")
        if not gt_path.exists():
            continue
        truth = json.loads(gt_path.read_text(encoding="utf-8"))
        img, _ = preprocess(img_path.read_bytes(), profile="tesseract" if engine == "tesseract" else "rapid")
        result = extract_all(run_ocr(img, engine=engine))
        truth_items = truth.pop("items", None)
        if truth_items is not None:
            supplier = result["fields"]["supplier_name"]["value"]
            got_items = result["items"]
            item_stats["truth"] += len(truth_items)
            item_stats["got"] += len(got_items)
            for g, t in match_items(got_items, truth_items):
                item_stats["matched"] += 1
                # Ground truth may legitimately omit a per-line amount: a hotel
                # folio prints tax-inclusive charges and a bill-level tax, and
                # the exact net per line is not recoverable from what is on the
                # page.  Scoring such a line either way would be inventing a
                # number, so it is left out of the amount denominator.
                if "total_excluding_tax" in t:
                    item_stats["amount_n"] += 1
                    if abs(float(g["total_excluding_tax"]) - float(t["total_excluding_tax"])) < 0.011:
                        item_stats["amount_ok"] += 1
                if "quantity" in t:
                    item_stats["qty_n"] += 1
                    if abs(float(g["quantity"]) - float(t["quantity"])) < 0.001:
                        item_stats["qty_ok"] += 1
                if "classification_code" in t:
                    item_stats["code_n"] += 1
                    pred = model.predict(g["description"], supplier_name=supplier, context=result["context"])
                    if pred["code"] == str(t["classification_code"]).zfill(3):
                        item_stats["code_ok"] += 1

        hits = 0
        for field, expected in truth.items():
            got = result["fields"].get(field, {}).get("value")
            conf = result["fields"].get(field, {}).get("confidence", 0)
            ok = matches(field, got, expected)

            stats[field]["present"] += 1
            if got is not None:
                stats[field]["extracted"] += 1
            if ok:
                stats[field]["correct"] += 1
                hits += 1

            key = ("90-100" if conf >= 90 else "75-89" if conf >= 75
                   else "50-74" if conf >= 50 else "0-49")
            bins[key][1] += 1
            if ok:
                bins[key][0] += 1
            if got is not None:
                src = source_group(result["fields"].get(field, {}).get("source", ""))
                by_source[src][key][1] += 1
                by_source[src][key][0] += ok

        per_file.append({"file": img_path.name, "correct": hits, "total": len(truth)})
        print(f"{img_path.name:28s} {hits}/{len(truth)}")

    if not per_file:
        print(f"No labelled images in {root}.")
        return

    print(f"\n{'FIELD':24s} {'P':>6} {'R':>6} {'F1':>6}   n")
    table = {}
    for field, s in sorted(stats.items()):
        p = s["correct"] / s["extracted"] if s["extracted"] else 0.0
        r = s["correct"] / s["present"] if s["present"] else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        table[field] = {"precision": round(p, 3), "recall": round(r, 3),
                        "f1": round(f1, 3), "n": s["present"]}
        print(f"{field:24s} {p:6.3f} {r:6.3f} {f1:6.3f}  {s['present']}")

    overall = sum(f["correct"] for f in per_file) / max(sum(f["total"] for f in per_file), 1)
    print(f"\nOverall field accuracy: {overall*100:.1f}%")

    if item_stats["truth"]:
        p = item_stats["matched"] / max(item_stats["got"], 1)
        r = item_stats["matched"] / item_stats["truth"]
        print(f"\nLINE ITEMS   precision {p:.3f}  recall {r:.3f}  "
              f"amount-exact {item_stats['amount_ok']}/{item_stats['amount_n']}  "
              f"qty-exact {item_stats['qty_ok']}/{item_stats['qty_n']}  "
              f"classification {item_stats['code_ok']}/{item_stats['code_n']}")
        table["_items"] = item_stats

    print("\nCONFIDENCE CALIBRATION")
    print(f"{'band':>10} {'correct':>8} {'total':>7} {'actual':>8}")
    calib = {}
    for band, (c, t) in bins.items():
        rate = c / t if t else 0.0
        calib[band] = {"correct": c, "total": t, "actual_accuracy": round(rate, 3)}
        print(f"{band:>10} {c:>8} {t:>7} {rate*100:>7.1f}%")
    print("\nBY SOURCE  (correct/total per confidence band; a source whose 75-89")
    print("           values are right less than ~75% of the time is over-confident)")
    print(f"{'source':>10} " + " ".join(f"{b:>10}" for b in bins))
    calib_src = {}
    for src, bb in sorted(by_source.items()):
        cells = " ".join(f"{c:>4}/{t:<4}  " if t else f"{'-':>10}" for c, t in bb.values())
        print(f"{src:>10} {cells}")
        calib_src[src] = {b: {"correct": c, "total": t} for b, (c, t) in bb.items()}
    print("\nThe 90-100 band should be >=90% actually correct. If it isn't, lower")
    print("the confidence you assign to that rule — an over-confident field is the")
    print("one users wave through and LHDN rejects.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"overall_accuracy": round(overall, 4), "per_field": table,
         "calibration": calib, "calibration_by_source": calib_src, "per_file": per_file}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()