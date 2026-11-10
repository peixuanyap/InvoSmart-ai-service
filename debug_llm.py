"""
Try the local LLM on one receipt and compare it with the rules.

    python debug_llm.py evaluate/data/receipt_08.png
    python debug_llm.py receipt.pdf --model llama3.2:1b
    python debug_llm.py receipt.jpg --show-prompt

Needs Ollama running with the model pulled (see LLM_SETUP.md):
    ollama pull llama3.2

What it prints:
  1. the OCR text the LLM is given;
  2. side by side for every field: what the RULES read, what the LLM answered,
     and whether the LLM's value is actually PRINTED on the receipt (the
     check that stops it inventing values);
  3. what the full pipeline does with the LLM switched on — which fields it
     filled, confirmed, disagreed with or rejected.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from app import llm
from app.extract import _model_value, extract_all


def read_receipt(path: Path):
    """Same path as /extract: PDF text layer if there is one, else OCR."""
    raw = path.read_bytes()
    if path.suffix.lower() == ".pdf":
        from app.main import _pdf_pages_to_png, _try_pdf_words
        from app.ocr import OcrResult, Word, group_into_lines
        spans = _try_pdf_words(raw)
        if spans:
            words = []
            for s in spans:
                toks = s["text"].split()
                total = sum(len(t) for t in toks) or 1
                cursor, width = s["x0"], s["x1"] - s["x0"]
                for t in toks:
                    w = width * len(t) / total
                    words.append(Word(t, 99.0, int(cursor), int(s["y0"]), max(int(w), 1),
                                      int(max(s["y1"] - s["y0"], 1))))
                    cursor += w
            lines = group_into_lines(words)
            return OcrResult(words, lines, 99.0, "\n".join(l.text for l in lines), "pdf_text_layer",
                             int(max(w.right for w in words)) + 10, int(max(w.bottom for w in words)) + 10)
        raw = _pdf_pages_to_png(raw)[0]
    from app.ocr import run_ocr
    from app.preprocess import preprocess
    img, _ = preprocess(raw, profile="rapid")
    return run_ocr(img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "llama3.2"))
    ap.add_argument("--url", default=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--show-prompt", action="store_true", help="print the full prompt sent to the LLM")
    args = ap.parse_args()

    client = llm.OllamaClient(url=args.url, model=args.model, timeout=300)
    st = client.status()
    if not st.get("reachable"):
        sys.exit(f"Ollama is not running at {args.url}. Start the Ollama app (or `ollama serve`) and try again.")
    if not st.get("model_downloaded"):
        sys.exit(f"Model '{args.model}' is not downloaded. Run:  ollama pull {args.model}")

    path = Path(args.path)
    print(f"Reading {path.name} …")
    result = read_receipt(path)
    lines = [l.text for l in result.lines]
    print(f"\n── OCR text given to the LLM ({len(lines)} lines) " + "─" * 30)
    for i, t in enumerate(lines, 1):
        print(f"{i:>3}: {t}")
    if args.show_prompt:
        print("\n── Prompt " + "─" * 50)
        print(llm.SYSTEM_PROMPT + "\n\n" + llm.build_prompt(lines))

    # 1. The rules alone
    rules = extract_all(result)["fields"]

    # 2. The LLM alone
    print(f"\nAsking {args.model} … (a 3B model on CPU takes about 5–60 s; the first call also loads the model)")
    t0 = time.perf_counter()
    answer = client.extract(lines)
    secs = time.perf_counter() - t0

    print(f"\n── Rules vs LLM ({secs:.1f} s) " + "─" * 40)
    print(f"{'field':20s} {'rules':32s} {'llm':32s} printed?")
    for f in list(llm.TEXT_FIELDS) + list(llm.MONEY_FIELDS):
        raw = answer.get(f)
        rv = (rules.get(f) or {}).get("value")
        if raw in (None, ""):
            lv, ok = "—", ""
        elif f in llm.MONEY_FIELDS:
            amt = llm._as_money(raw)
            lv = f"{amt:.2f}" if amt is not None else str(raw)
            ok = "yes" if amt is not None and llm.money_on_page(amt, result.words) else "NO - rejected"
        else:
            lv = _model_value(f, str(raw)) or str(raw)
            ok = "yes" if (llm.on_page(f, str(raw), lines) or llm.on_page(f, lv, lines)) else "NO - rejected"
        print(f"{f:20s} {str(rv or '—')[:31]:32s} {str(lv)[:31]:32s} {ok}")

    # 3. The full pipeline with the LLM on (what /extract returns)
    llm.set_llm(client)
    os.environ["LLM_MODE"] = "always"
    payload = extract_all(result)
    rep = payload["llm"]
    print("\n── Full pipeline with the LLM on " + "─" * 30)
    for k in ("filled", "agree", "disagree", "rejected"):
        print(f"{k:9s} {rep.get(k)}")
    print("\nFinal values:")
    for f in list(llm.TEXT_FIELDS) + list(llm.MONEY_FIELDS):
        v = payload["fields"].get(f) or {}
        if v.get("value") not in (None, ""):
            print(f"  {f:20s} {str(v['value'])[:40]:40s} {v['confidence']:5.1f}  {v['source']}")


if __name__ == "__main__":
    main()