"""
What does the layout model see on one receipt, and what did the merge do?

    python debug_kie.py evaluate/data/receipt_08.png

Prints:
  1. the model's own answer: every value it found, with its probability;
  2. rules alone vs rules + model, field by field;
  3. the merge report (`kie` in /extract) and why each field was or was not
     changed: agree (+5), fill (rules empty, model >= 80 %), replace (rules
     < 75 % AND model >= 90 %), otherwise the rules' value stays.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app import kie_model
from app.extract import FILL_AT, MODEL_MONEY_FIELDS, MODEL_TEXT_FIELDS, OVERRIDE_AT, UNSURE_BELOW, \
    extract_all, prepare_result
from debug_llm import read_receipt


class _NoModel:
    version = "none"

    def predict_result(self, result):
        return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    args = ap.parse_args()

    model = kie_model.get_kie()
    if model is None:
        sys.exit("No layout model loaded: models/kie/config.json missing, or torch/transformers not installed.")
    print(f"Layout model {model.version} from {model.dir}")
    meta = model.meta.get("val", {}).get("per_entity", {})

    result = prepare_result(read_receipt(Path(args.path)))

    # 1. The model alone
    spans = model.predict_result(result)
    print("\n── What the model found " + "─" * 40)
    if not spans:
        print("  nothing: every word was labelled O (no field)")
    for ent, text, prob, _ in sorted(spans, key=lambda s: -s[2]):
        f1 = meta.get(ent, {}).get("f1")
        print(f"  {ent:16s} {prob:5.2f}  {text[:50]:50s} (val F1 {f1:.2f})" if f1 is not None
              else f"  {ent:16s} {prob:5.2f}  {text[:50]}")

    # 2. Rules alone vs rules + model
    kie_model.set_kie_model(_NoModel())
    rules = extract_all(result, already_prepared=True)["fields"]
    kie_model.set_kie_model(model)
    both = extract_all(result, already_prepared=True)
    kie_model.set_kie_model(None)

    print("\n── Rules alone vs rules + model " + "─" * 32)
    print(f"{'field':18s} {'rules (conf)':36s} {'with model (conf, source)':40s}")
    for field in list(MODEL_TEXT_FIELDS.values()) + list(MODEL_MONEY_FIELDS.values()):
        a, b = rules.get(field) or {}, both["fields"].get(field) or {}
        ra = f"{a.get('value') or '—'} ({a.get('confidence', 0):.0f})"
        rb = f"{b.get('value') or '—'} ({b.get('confidence', 0):.0f}, {b.get('source', '')})"
        mark = "  <- changed" if (a.get("value"), a.get("confidence")) != (b.get("value"), b.get("confidence")) else ""
        print(f"{field:18s} {ra[:35]:36s} {rb[:39]:40s}{mark}")

    print("\n── Merge report (the `kie` block in /extract) " + "─" * 18)
    for k, v in both["kie"].items():
        print(f"  {k:9s} {v}")
    print(f"\nRules: fill if the rules are empty and the model >= {FILL_AT:.0%}; replace only if the rules "
          f"< {UNSURE_BELOW:.0f}% AND the model >= {OVERRIDE_AT:.0%}; money is never replaced.")


if __name__ == "__main__":
    main()