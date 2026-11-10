"""
Evaluate the FULL classification stack (rules + supplier context + model +
Others gate) on real, labelled receipt lines — the number to quote for
classification in the report, because it is measured on the text the OCR
actually produces, not on synthetic phrases.

    python -m train.evaluate_classifier --data train/data/real_lines.csv

CSV columns: description, code, [supplier], [group]
Rows can be created two ways:
  * type them from the receipts you photograph (description exactly as the
    receipt prints it, code you decide from the LHDN list), or
  * export user corrections from the InvoSmart database:
        SELECT il.description, il.classification_code AS code, s.name AS supplier
        FROM invoice_lines il JOIN invoices i ON i.id = il.invoice_id
        JOIN suppliers s ON s.id = i.supplier_id
        WHERE il.classification_code IS NOT NULL;

The same file is also merged into training by train_classifier.py (3x
weight) — so evaluate BEFORE retraining on it, or keep a held-out split.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.classify import get_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train/data/real_lines.csv")
    args = ap.parse_args()
    p = Path(args.data)
    if not p.exists():
        print(f"{p} not found — add labelled real lines first (see docstring).")
        return
    df = pd.read_csv(p, dtype={"code": str}).dropna(subset=["description", "code"])
    df["code"] = df["code"].astype(str).str.zfill(3)
    if "supplier" not in df.columns:
        df["supplier"] = None
    model = get_model()

    total = correct = 0
    special_tp = special_fp = special_fn = 0
    by_source: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusions: Counter = Counter()
    misses = []
    for _, row in df.iterrows():
        pred = model.predict(str(row["description"]), supplier_name=row["supplier"] if pd.notna(row["supplier"]) else None)
        ok = pred["code"] == row["code"]
        total += 1
        correct += ok
        by_source[pred["source"]][0] += ok
        by_source[pred["source"]][1] += 1
        if row["code"] != "022" and pred["code"] != "022":
            special_tp += 1
        elif row["code"] != "022":
            special_fn += 1
        elif pred["code"] != "022":
            special_fp += 1
        if not ok:
            confusions[(row["code"], pred["code"])] += 1
            misses.append((row["description"], row["supplier"], row["code"], pred["code"], pred["source"], pred["reason"]))

    print(f"rows {total}   accuracy {correct / max(total, 1):.3f}")
    prec = special_tp / max(special_tp + special_fp, 1)
    rec = special_tp / max(special_tp + special_fn, 1)
    print(f"special-vs-others  precision {prec:.3f}  recall {rec:.3f}")
    print("by decision layer:")
    for src, (c, n) in sorted(by_source.items()):
        print(f"  {src:8s} {c}/{n}  ({c / n:.2f})")
    if confusions:
        print("most common confusions (true -> predicted):")
        for (t, p_), n in confusions.most_common(8):
            print(f"  {t} -> {p_}: {n}")
        print("\nmisses (description | supplier | true | predicted | layer | reason):")
        for m in misses[:40]:
            print("  " + " | ".join(str(x)[:38] for x in m))
        print("\nFix loop: a miss from 'rule'/'context' -> edit app/lexicon.py; from 'model'/'gate'"
              " -> add the line to real_lines.csv (and similar phrasings to train/seed_data.py), retrain.")


if __name__ == "__main__":
    main()
