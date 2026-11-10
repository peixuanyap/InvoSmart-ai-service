"""
Quick manual test on a single receipt — every stage of the pipeline, no
ground truth needed.

    python debug_single.py path/to/receipt.jpg
    python debug_single.py path/to/receipt.jpg --engine tesseract
    python debug_single.py path/to/receipt.jpg --no-image      (skip the popup)
    python debug_single.py path/to/receipt.jpg --json out.json (dump full payload)
"""
from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from app.classify import get_model
from app.compare_view import make_comparison_panel
from app.extract import extract_all
from app.ocr import resolve_engine, run_ocr
from app.preprocess import preprocess, preprocess_raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--engine", default=None, help="rapid | tesseract | auto")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    path = Path(args.path)
    raw_bytes = path.read_bytes()
    engine = resolve_engine(args.engine)
    profile = "tesseract" if engine == "tesseract" else "rapid"

    print("=" * 72)
    print(f"FILE: {path.name}    ENGINE: {engine}")
    print("=" * 72)

    raw_ocr = run_ocr(preprocess_raw(raw_bytes, profile), engine=engine)
    img, diag = preprocess(raw_bytes, profile=profile)
    ocr = run_ocr(img, engine=engine)
    print(f"[RAW ] conf {raw_ocr.mean_conf:5.1f}  words {len(raw_ocr.words):4d}  lines {len(raw_ocr.lines)}")
    print(f"[PREP] conf {ocr.mean_conf:5.1f}  words {len(ocr.words):4d}  lines {len(ocr.lines)}   {diag}")

    if not args.no_image:
        panel = path.with_name(f"{path.stem}_comparison.png")
        panel.write_bytes(make_comparison_panel(raw_bytes, profile=profile))
        print(f"[IMAGE] {panel}")
        webbrowser.open(panel.resolve().as_uri())

    print("\n" + "-" * 72 + "\nOCR TEXT (preprocessed)\n" + "-" * 72)
    print(ocr.raw_text)

    result = extract_all(ocr)
    model = get_model()
    supplier = result["fields"]["supplier_name"]["value"]

    print("\n" + "-" * 72 + "\nFIELDS\n" + "-" * 72)
    for key, f in result["fields"].items():
        flag = "   <-- review" if f["value"] is not None and f["confidence"] < 75 else ""
        print(f"  {key:22s} {str(f['value']):30s} conf={f['confidence']:5.1f} src={f['source']}{flag}")

    print("\n" + "-" * 72 + "\nLINE ITEMS\n" + "-" * 72)
    for it in result["items"]:
        pred = model.predict(it["description"], supplier_name=supplier, context=result["context"])
        print(f"  #{it['line_number']} {it['description'][:34]:34s} qty={it['quantity']:<5g} price={it['unit_price']:<8} "
              f"sub={it['subtotal']:<8} disc={it['discount_amount']:<6} net={it['total_excluding_tax']:<8} "
              f"tax={it['tax_amount']:<6}({it['tax_type_code']}@{it['tax_rate']}) conf={it['confidence']:.0f} "
              f"-> {pred['code']} {pred['confidence']:.0f}% [{pred['source']}] {it['flags']}")
    if result["unparsed_items"]:
        print("  UNPARSED:", result["unparsed_items"])

    print("\n" + "-" * 72 + "\nSUMMARY\n" + "-" * 72)
    for k, v in result["summary"].items():
        if k not in ("sources", "confidence"):
            print(f"  {k:22s} {v}")
    print("\nCHECKS")
    for c in result["checks"]:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")

    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\n[JSON] {args.json}")


if __name__ == "__main__":
    main()
