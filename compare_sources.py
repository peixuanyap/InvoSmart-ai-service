"""
Side by side: what each part of the system reads on the same receipt.

    python compare_sources.py evaluate/data/receipt_08.png
    python compare_sources.py evaluate/data                    (every receipt in the folder)
    python compare_sources.py evaluate/data --html compare.html (also a colour report to open in a browser)

Each receipt is OCR'd ONCE; the same words then go through these set-ups:

  rules      the rules alone: no learned layouts, no layout model, no LLM
  +learned   rules + what corrections taught (your data/learning.json)
  +model     rules + the trained layout model (models/kie), if installed
  +llm       rules + the local LLM (Ollama), if it is running — asked every time
  final      everything on, exactly what /extract returns
  llm raw    the LLM's own answer before any checking (blank if not running)

If a receipt_NN.json with the correct values sits beside the image (as in
evaluate/data), every cell is marked right or wrong and each set-up gets an
accuracy score, which is the comparison for the report.
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import os
import sys
import tempfile
from pathlib import Path

from app import kie_model, llm, memory
from app.extract import extract_all

FIELDS = ["supplier_name", "registration_no", "sst", "tin", "supplier_phone", "supplier_address", "buyer_name", "buyer_phone", "buyer_address", "shipping_name",
          "shipping_address", "invoice_number",
          "issue_date", "issue_time", "currency", "payment_mode", "subtotal", "discount_amount",
          "charge_amount", "total_tax_amount", "rounding_amount", "total_payable"]
MONEY = {"subtotal", "discount_amount", "charge_amount", "total_tax_amount", "rounding_amount", "total_payable",
         "total_excluding_tax", "total_including_tax"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".pdf"}


class _NoModel:
    version = "off"

    def predict_result(self, result):
        return []


def read(path: Path):
    """The same reading path as /extract (PDF text layer if there is one, else OCR)."""
    from debug_llm import read_receipt
    return read_receipt(path)


def same(field: str, got, want) -> bool:
    if got in (None, "") or want in (None, ""):
        return got in (None, "") and want in (None, "")
    if field in MONEY:
        try:
            return abs(float(str(got).replace(",", "")) - float(str(want).replace(",", ""))) < 0.01
        except ValueError:
            return False
    if field == "supplier_name":
        return str(got).upper().replace(" ", "") == str(want).upper().replace(" ", "")
    return str(got).strip().upper() == str(want).strip().upper()


def run(result, *, learned: bool, model, llm_client, empty_store) -> dict:
    """extract_all with exactly the parts asked for switched on."""
    real_store = memory._store
    kie_model.set_kie_model(model if model is not None else _NoModel())
    llm.set_llm(llm_client)
    old_mode = os.environ.get("LLM_MODE")
    if llm_client is not None:
        os.environ["LLM_MODE"] = "always"
    if not learned:
        memory._store = empty_store
    try:
        return extract_all(copy.deepcopy(result))
    finally:
        memory._store = real_store
        kie_model.set_kie_model(None)
        llm.set_llm(None)
        if old_mode is None:
            os.environ.pop("LLM_MODE", None)
        else:
            os.environ["LLM_MODE"] = old_mode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a receipt, or a folder of receipts")
    ap.add_argument("--html", help="also write a colour report here (open it in a browser)")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM even if Ollama is running")
    args = ap.parse_args()
    try:                                                     # Windows consoles: show ✓ / ✗ instead of crashing
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    p = Path(args.path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT) if p.is_dir() else [p]
    if not files:
        sys.exit(f"No receipts in {p}")

    # Which parts are available on this machine
    os.environ.pop("KIE_DISABLE", None)
    model = kie_model.get_kie()
    client = None
    if not args.no_llm:
        c = llm.OllamaClient()
        st = c.status()
        if st.get("reachable") and st.get("model_downloaded"):
            client = c
    empty_store = memory.LearningStore(Path(tempfile.mkdtemp()) / "learning.json",
                                       Path(tempfile.mkdtemp()) / "corrections.jsonl")
    setups = [("rules", dict(learned=False, model=None, llm_client=None)),
              ("+learned", dict(learned=True, model=None, llm_client=None))]
    if model is not None:
        setups.append(("+model", dict(learned=False, model=model, llm_client=None)))
    if client is not None:
        setups.append(("+llm", dict(learned=False, model=None, llm_client=client)))
    setups.append(("final", dict(learned=True, model=model, llm_client=client)))
    print(f"layout model: {'ON (' + model.version + ')' if model else 'not installed'}   "
          f"LLM: {'ON (' + client.model + ')' if client else 'not running'}   learned layouts: "
          f"{len(memory.get_store().data.get('layouts', {}))}\n")

    score = {name: [0, 0] for name, _ in setups}
    report = []
    for f in files:
        truth_p = f.with_suffix(".json")
        truth = json.loads(truth_p.read_text(encoding="utf-8")) if truth_p.exists() else None
        print(f"=== {f.name} " + "=" * max(0, 60 - len(f.name)))
        result = read(f)
        outs = {name: run(result, empty_store=empty_store, **kw) for name, kw in setups}
        raw = {}
        if client is not None:
            try:
                img = llm.encode_images(result.image) if getattr(result, "image", None) is not None \
                    and client.vision() else []
                lines_ = [l.text for l in result.lines]
                raw = client.extract(lines_, image_b64=img) if img else client.extract(lines_)
            except Exception as e:                            # noqa: BLE001
                raw = {"_error": str(e)[:80]}
        fields = [k for k in FIELDS if truth is None or k in truth or
                  any(outs[n]["fields"].get(k, {}).get("value") not in (None, "") for n in outs)]
        cols = [n for n, _ in setups] + (["llm raw"] if client else []) + (["correct"] if truth else [])
        w = 22
        print(f"{'field':18s}" + "".join(f"{c:{w}s}" for c in cols))
        rows = []
        for k in fields:
            want = truth.get(k) if truth else None
            cells = []
            for n, _ in setups:
                fv = outs[n]["fields"].get(k, {})
                v = fv.get("value")
                ok = same(k, v, want) if truth and k in truth else None
                if ok is not None:
                    score[n][0] += ok
                    score[n][1] += 1
                cells.append((v, fv.get("confidence"), fv.get("source"), ok))
            if client:
                rv = raw.get(k)
                cells.append((rv, None, "llm raw", same(k, rv, want) if truth and k in truth else None))
            if truth:
                cells.append((want, None, "truth", None))
            mark = lambda c: "" if c[3] is None else (" ✓" if c[3] else " ✗")
            print(f"{k:18s}" + "".join(f"{(str(c[0]) if c[0] not in (None, '') else '—')[:w - 3] + mark(c):{w}s}"
                                       for c in cells))
            rows.append((k, cells))
        n_items = {n: len(outs[n]["items"]) for n, _ in setups}
        print(f"{'items read':18s}" + "".join(f"{str(n_items[n]):{w}s}" for n, _ in setups))
        print(f"{'readiness':18s}" + "".join(f"{str(_readiness(outs[n])):{w}s}" for n, _ in setups))
        print()
        report.append((f.name, cols, rows, n_items, {n: _readiness(outs[n]) for n, _ in setups}))

    if any(t for _, t in score.values()):
        print("ACCURACY (fields with a correct value in receipt_NN.json)")
        for n, (c, t) in score.items():
            print(f"  {n:10s} {c:>4}/{t:<4} {100 * c / t:5.1f}%" if t else f"  {n:10s} -")
    if args.html:
        Path(args.html).write_text(_html(report, score), encoding="utf-8")
        print(f"\nReport written to {args.html}")


def _readiness(payload: dict) -> int:
    from app.readiness import assess
    return assess(payload, None).score


def _html(report, score) -> str:
    esc = lambda s: html.escape("" if s in (None, "") else str(s))
    out = ["<!doctype html><meta charset=utf-8><title>InvoSmart: rules vs learned vs model vs LLM</title>",
           "<style>body{font:14px system-ui,sans-serif;margin:24px;color:#1f2933}table{border-collapse:collapse;"
           "margin:8px 0 28px}td,th{border:1px solid #d9dde3;padding:4px 8px;vertical-align:top}"
           "th{background:#f3f4f6;text-align:left}.ok{background:#e5f4ea}.bad{background:#fdeaea}"
           "small{color:#6b7480;display:block}h2{font-size:16px;margin:24px 0 4px}</style>",
           "<h1>Rules vs learned vs layout model vs LLM</h1>"]
    if any(t for _, t in score.values()):
        out.append("<table><tr><th>Set-up</th><th>Correct</th><th>Accuracy</th></tr>" + "".join(
            f"<tr><td>{esc(n)}</td><td>{c}/{t}</td><td>{100 * c / t:.1f}%</td></tr>" for n, (c, t) in score.items()
            if t) + "</table>")
    for name, cols, rows, n_items, ready in report:
        out.append(f"<h2>{esc(name)}</h2><table><tr><th>Field</th>" + "".join(f"<th>{esc(c)}</th>" for c in cols)
                   + "</tr>")
        for k, cells in rows:
            tds = []
            for v, conf, src, ok in cells:
                cls = "" if ok is None else ("ok" if ok else "bad")
                meta = f"<small>{conf:.0f}% · {esc(src)}</small>" if conf is not None and v not in (None, "") else ""
                tds.append(f"<td class='{cls}'>{esc(v) or '—'}{meta}</td>")
            out.append(f"<tr><th>{esc(k)}</th>{''.join(tds)}</tr>")
        out.append("<tr><th>items read</th>" + "".join(f"<td>{n_items.get(c, '')}</td>" for c in cols) + "</tr>")
        out.append("<tr><th>readiness</th>" + "".join(f"<td>{ready.get(c, '')}</td>" for c in cols) + "</tr></table>")
    return "\n".join(out)


if __name__ == "__main__":
    main()
