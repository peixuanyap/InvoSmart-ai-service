"""
Does the LLM tie-breaker pick better classification codes than the classifier
alone?  Run on labelled real receipt lines, with Ollama running:

    set LLM_ENABLED=1
    set LLM_MODEL=gemma3:4b              (or the model you use)
    python -m train.evaluate_llm_codes --data train/data/real_lines.csv

CSV columns: description, code, [supplier]   (see evaluate_classifier.py)

Options:
    --batch N   items per LLM call (default 15, like one document's lines)
    --all       ask the LLM about EVERY line, not only the unsure ones —
                measures the LLM on its own (rules and memory still give the
                short list, but the LLM chooses every time)

Reports, for the classifier alone and with the tie-breaker:
    accuracy, special-vs-Others precision/recall,
    lines the LLM fixed / broke / left alone, and seconds per call.
Write the table into the report; keep the misses list to improve the rules.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import code_llm  # noqa: E402
from app import llm as _llm  # noqa: E402
from app.classify import get_model  # noqa: E402


def _special_scores(truth: list[str], pred: list[str]) -> tuple[float, float]:
    tp = sum(t != "022" and p != "022" for t, p in zip(truth, pred))
    fp = sum(t == "022" and p != "022" for t, p in zip(truth, pred))
    fn = sum(t != "022" and p == "022" for t, p in zip(truth, pred))
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train/data/real_lines.csv")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--all", action="store_true", help="ask the LLM about every line")
    args = ap.parse_args()

    p = Path(args.data)
    if not p.exists():
        print(f"{p} not found — add labelled real lines first (see evaluate_classifier.py).")
        return
    df = pd.read_csv(p, dtype={"code": str}).dropna(subset=["description", "code"])
    df["code"] = df["code"].astype(str).str.zfill(3)
    if "supplier" not in df.columns:
        df["supplier"] = None
    rows = [{"description": str(r.description), "supplier_name": r.supplier if pd.notna(r.supplier) else None,
             "truth": r.code} for r in df.itertuples()]

    client = _llm.get_llm()
    if client is None:
        print("The LLM is off: set LLM_ENABLED=1 (and LLM_MODEL) and start Ollama, then run again.")
        return
    model = get_model()
    if args.all:
        code_llm.needs_llm = lambda pred: pred.get("source") not in ("memory",)   # ask about every line

    alone, combined, sources, calls = [], [], [], []
    for start in range(0, len(rows), args.batch):
        chunk = rows[start:start + args.batch]
        items = [{"description": r["description"], "supplier_name": r["supplier_name"]} for r in chunk]
        before = [model.predict(r["description"], supplier_name=r["supplier_name"]) for r in chunk]
        t0 = time.perf_counter()
        out = code_llm.classify_batch(model, items)
        if out["llm"].get("used"):
            calls.append(time.perf_counter() - t0)
        elif out["llm"].get("error"):
            print("LLM error:", out["llm"]["error"])
        alone += [b["code"] for b in before]
        combined += [x["code"] for x in out["items"]]
        sources += [x["source"] for x in out["items"]]
        print(f"  {min(start + args.batch, len(rows))}/{len(rows)} lines", end="\r")

    truth = [r["truth"] for r in rows]
    n = len(truth)
    acc_a = sum(t == a for t, a in zip(truth, alone)) / n
    acc_c = sum(t == c for t, c in zip(truth, combined)) / n
    pa, ra = _special_scores(truth, alone)
    pc, rc = _special_scores(truth, combined)
    asked = sum(s == "llm" for s in sources)
    fixed = sum(a != t and c == t for t, a, c in zip(truth, alone, combined))
    broke = sum(a == t and c != t for t, a, c in zip(truth, alone, combined))

    print(f"\nlines {n}   LLM model: {getattr(client, 'model', '?')}   mode: {'every line' if args.all else 'tie-breaker'}")
    print(f"{'':28s}{'accuracy':>10s}{'special P':>11s}{'special R':>11s}")
    print(f"{'classifier alone':28s}{acc_a:>10.3f}{pa:>11.3f}{ra:>11.3f}")
    print(f"{'classifier + LLM':28s}{acc_c:>10.3f}{pc:>11.3f}{rc:>11.3f}")
    print(f"LLM decided {asked} lines: fixed {fixed}, broke {broke}")
    if calls:
        print(f"LLM calls {len(calls)}, {sum(calls) / len(calls):.1f} s per call on average")

    misses = [(r["description"], r["truth"], a, c) for r, a, c in zip(rows, alone, combined) if c != r["truth"]]
    if misses:
        print("\nstill wrong (description | true | classifier | with LLM):")
        for m in misses[:40]:
            print("  " + " | ".join(str(x)[:40] for x in m))


if __name__ == "__main__":
    main()
