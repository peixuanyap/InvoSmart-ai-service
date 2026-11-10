"""
Objective 3, part 1: OCR accuracy — engines and preprocessing, measured.

    python -m evaluate.evaluate_ocr --dir evaluate/data
    python -m evaluate.evaluate_ocr --dir evaluate/data --ablation   # per-step on/off

Conditions reported per image (CER / WER against hand-typed ground truth):
    tesseract raw, tesseract preprocessed, rapid raw, rapid preprocessed
and, with --ablation, the rapid pipeline with each preprocessing step
switched off in turn (crop / deskew / shadows / denoise) so the report can
say exactly which step earned its place.

eval/data/ layout:
    receipt_01.jpg
    receipt_01.txt      <- ground truth, typed by hand, exactly as printed
    receipt_02.jpg
    receipt_02.txt

Typing ground truth is tedious. 20-30 receipts is enough for a credible
FYP result; do not fake it and do not evaluate on receipts you tuned the
rules against — keep a held-out set of ~10 you never look at until the end.

Reports CER and WER. CER is the standard OCR metric:
    CER = edit_distance(pred, truth) / len(truth)
Lower is better. Below 0.10 on clean receipts is a decent result for
Tesseract; phone photos of thermal paper commonly land 0.15-0.30.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from app.ocr import available_engines, run_ocr
from app.preprocess import preprocess, preprocess_raw


def levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalise(s: str) -> str:
    """Collapse whitespace and case. Do NOT strip punctuation — a lost decimal
    point is a real error and your metric should say so."""
    return re.sub(r"\s+", " ", s).strip().lower()


def cer(pred: str, truth: str) -> float:
    t = normalise(truth)
    return levenshtein(normalise(pred), t) / max(len(t), 1)


def wer(pred: str, truth: str) -> float:
    p, t = normalise(pred).split(), normalise(truth).split()
    if not t:
        return 0.0
    # word-level Levenshtein
    prev = list(range(len(t) + 1))
    for i, wp in enumerate(p, 1):
        cur = [i]
        for j, wt in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wp != wt)))
        prev = cur
    return prev[-1] / len(t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="evaluate/data")
    ap.add_argument("--out", default="evaluate/ocr_results.json")
    ap.add_argument("--ablation", action="store_true")
    args = ap.parse_args()

    root = Path(args.dir)
    images = sorted([p for p in root.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not images:
        print(f"No images in {root}. Add receipt_01.jpg + receipt_01.txt pairs.")
        return
    engines = available_engines()

    conditions: list[tuple[str, dict]] = []
    for eng in engines:
        prof = "tesseract" if eng == "tesseract" else "rapid"
        conditions.append((f"{eng}/raw", {"engine": eng, "raw": True, "profile": prof}))
        conditions.append((f"{eng}/preprocessed", {"engine": eng, "profile": prof}))
    if args.ablation and "rapid" in engines:
        for step in ("crop", "deskew", "shadows"):
            conditions.append((f"rapid/no_{step}", {"engine": "rapid", "profile": "rapid", step: False}))
        conditions.append(("rapid/no_denoise", {"engine": "rapid", "profile": "rapid", "denoise": "off"}))

    rows = []
    for img_path in images:
        gt_path = img_path.with_suffix(".txt")
        if not gt_path.exists():
            print(f"[skip] no ground truth for {img_path.name}")
            continue
        truth = gt_path.read_text(encoding="utf-8")
        raw_bytes = img_path.read_bytes()
        row = {"file": img_path.name}
        for name, cfg in conditions:
            cfg = dict(cfg)
            eng = cfg.pop("engine")
            prof = cfg.pop("profile")
            if cfg.pop("raw", False):
                img = preprocess_raw(raw_bytes, prof)
            else:
                img, _ = preprocess(raw_bytes, profile=prof, **cfg)
            text = run_ocr(img, engine=eng).raw_text
            row[name] = {"cer": round(cer(text, truth), 4), "wer": round(wer(text, truth), 4)}
        rows.append(row)
        print(img_path.name.ljust(28) + "  ".join(f"{n}={row[n]['cer']:.3f}" for n, _ in conditions))

    if not rows:
        return
    summary = {"n_images": len(rows), "conditions": {}}
    print("\nMEAN CER by condition (lower is better)")
    for name, _ in conditions:
        m_cer = float(np.mean([r[name]["cer"] for r in rows]))
        m_wer = float(np.mean([r[name]["wer"] for r in rows]))
        summary["conditions"][name] = {"mean_cer": round(m_cer, 4), "mean_wer": round(m_wer, 4)}
        print(f"  {name:22s} CER {m_cer:.4f}   WER {m_wer:.4f}")
    summary["per_image"] = rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
