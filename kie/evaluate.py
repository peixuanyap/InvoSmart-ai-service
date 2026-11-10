"""
How good is the layout model — on receipts it has never seen?

1. Entity level, on held-out labelled records (no OCR involved):

    python -m kie.evaluate --model models/kie --data kie/data/own_holdout kie/data/sroie_test

   Exact-span precision / recall / F1 per entity, per source.

2. Field level, the number for your report — rules alone vs rules + model on
   the same receipts and the same ground truth (evaluate/data):

    KIE_DISABLE=1 python -m evaluate.evaluate_fields      # rules only
    python -m evaluate.evaluate_fields                    # hybrid (models/kie installed)

   (Windows PowerShell: $env:KIE_DISABLE="1"; python -m evaluate.evaluate_fields)

Keep a group of receipts with NEW layouts out of training and out of rule
tuning — that group, not the training set, is the honest accuracy figure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kie.schema import load_records  # noqa: E402
from kie.train import entity_scores, predict_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/kie")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="write the scores as JSON here")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    recs = load_records(*args.data)
    preds = predict_records(model, tok, recs, device)
    report = {"all": entity_scores([r["labels"] for r in recs], preds)}
    for src in sorted({r["source"] for r in recs}):
        idx = [i for i, r in enumerate(recs) if r["source"] == src]
        report[src] = entity_scores([recs[i]["labels"] for i in idx], [preds[i] for i in idx])

    for name, sc in report.items():
        o = sc["overall"]
        print(f"\n{name}: P {o['precision']:.3f}  R {o['recall']:.3f}  F1 {o['f1']:.3f}  (spans {o['support']})")
        for e, v in sc["per_entity"].items():
            print(f"  {e:16s} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  (n={v['support']})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
