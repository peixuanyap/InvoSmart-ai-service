"""
Fine-tune the layout model on labelled receipts.

    python -m kie.train --data kie/data/sroie kie/data/cord/train kie/data/own \\
                        --val kie/data/cord/validation --out models/kie

Defaults: LiLT (SCUT-DLVCLab/lilt-roberta-en-base, MIT licence — usable in a
product), 12 epochs, lr 5e-5, batch 8, 512-token windows with 128 overlap.
`--model microsoft/layoutlm-base-uncased` (MIT) also works. LayoutLMv3's
weights are licensed for non-commercial use only, so it is not the default.

Which records are used:
  * every `verified` record (public datasets, anything checked in Label Studio);
  * auto-labelled own receipts only if they balanced (all checks passed) and
    scored at least --min-readiness (default 85) — a receipt the rules got
    wrong would teach the model the same mistake.
Own receipts are up-weighted (--own-weight, default 3) because they are the
layouts InvoSmart must read and there are far fewer of them.

Validation: --val folders if given, otherwise --val-frac of the records (own
receipts are split too, so the score reflects YOUR layouts). Reports
entity-level precision/recall/F1 — a span counts only if every word of it is
right — overall and per entity, and keeps the best epoch.

`--smoke` builds a tiny random model and a word-level tokenizer from the data
so the whole loop can be tested offline in a minute; the numbers it reports
mean nothing.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.kie_model import aggregate, encode, normalise_box  # noqa: E402
from kie.schema import ID2LABEL, LABEL2ID, LABELS, entity_of, load_records, spans  # noqa: E402


def usable(rec: dict, min_readiness: int) -> bool:
    if rec.get("verified"):
        return True
    auto = (rec.get("meta") or {}).get("auto") or {}
    return bool(auto.get("checks_ok")) and auto.get("readiness", 0) >= min_readiness


def entity_scores(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Exact-span precision / recall / F1, overall and per entity."""
    per: dict[str, list[int]] = {}
    for g, p in zip(gold, pred):
        gs, ps = set(spans(g)), set(spans(p))
        for e in {s[0] for s in gs | ps}:
            tp = len({s for s in gs if s[0] == e} & {s for s in ps if s[0] == e})
            c = per.setdefault(e, [0, 0, 0])
            c[0] += tp
            c[1] += sum(1 for s in ps if s[0] == e)
            c[2] += sum(1 for s in gs if s[0] == e)

    def prf(tp, np_, ng):
        p = tp / np_ if np_ else 0.0
        r = tp / ng if ng else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "support": ng}

    tot = [sum(v[i] for v in per.values()) for i in range(3)]
    return {"overall": prf(*tot), "per_entity": {e: prf(*v) for e, v in sorted(per.items())}}


def build_smoke_model(records: list[dict], out: Path, hidden: int = 64, layers: int = 2):
    """Tiny random LiLT + a word-level tokenizer made from the data (offline test only)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LiltConfig, LiltForTokenClassification, PreTrainedTokenizerFast
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for r in records:
        for w in r["words"]:
            vocab.setdefault(w["text"].lower(), len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.normalizer = None
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    from tokenizers import normalizers
    tk.normalizer = normalizers.Lowercase()
    from tokenizers.processors import TemplateProcessing
    tk.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", cls_token="<s>",
                                  sep_token="</s>", pad_token="<pad>", unk_token="<unk>")
    # LiLT splits its layout embedding (hidden / channel_shrink_ratio) into six
    # equal parts — x0, y0, x1, y1, width, height — so the width must divide by 24.
    hidden = max(48, (hidden + 23) // 24 * 24)
    cfg = LiltConfig(vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=layers,
                     num_attention_heads=next(h for h in (4, 3, 2, 1) if hidden % h == 0 and hidden // h >= 24), intermediate_size=hidden * 2, max_position_embeddings=MAX_POS, channel_shrink_ratio=4,
                     num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID, pad_token_id=1)
    return tok, LiltForTokenClassification(cfg)


MAX_POS = 514


def to_windows(records: list[dict], tokenizer, weight_own: int = 1) -> list[dict]:
    wins = []
    for r in records:
        boxes = [normalise_box(w["box"], r["width"], r["height"]) for w in r["words"]]
        ids = [LABEL2ID.get(l, 0) for l in r["labels"]]
        ws = encode(tokenizer, [w["text"] for w in r["words"]], boxes, ids)
        rep = weight_own if r.get("source") == "own" else 1
        for _ in range(rep):
            wins.extend(ws)
    return wins


def predict_records(model, tokenizer, records: list[dict], device) -> list[list[str]]:
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for r in records:
            boxes = [normalise_box(w["box"], r["width"], r["height"]) for w in r["words"]]
            wins = encode(tokenizer, [w["text"] for w in r["words"]], boxes)
            logits = []
            for w in wins:
                o = model(input_ids=torch.tensor([w["input_ids"]], device=device),
                          attention_mask=torch.tensor([w["attention_mask"]], device=device),
                          bbox=torch.tensor([w["bbox"]], device=device))
                logits.append(o.logits[0].float().cpu().numpy())
            probs = aggregate(wins, logits, len(r["words"]))
            out.append([ID2LABEL[int(i)] for i in probs.argmax(-1)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="folders of records to train on")
    ap.add_argument("--val", nargs="*", default=None, help="folders used only for validation")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--model", default="SCUT-DLVCLab/lilt-roberta-en-base")
    ap.add_argument("--out", default="models/kie")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--min-readiness", type=int, default=85)
    ap.add_argument("--own-weight", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--smoke", action="store_true", help="offline end-to-end test with a tiny random model")
    ap.add_argument("--scratch-hidden", type=int, default=96, help="--smoke model width (from-scratch experiments)")
    ap.add_argument("--scratch-layers", type=int, default=2)
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    recs = [r for r in load_records(*args.data) if usable(r, args.min_readiness)]
    if args.val:
        train_recs, val_recs = recs, [r for r in load_records(*args.val)]
    else:
        random.shuffle(recs)
        by_src: dict[str, list] = {}
        for r in recs:
            by_src.setdefault(r["source"], []).append(r)
        train_recs, val_recs = [], []
        for src, rs in by_src.items():
            k = max(1, int(round(len(rs) * args.val_frac))) if len(rs) > 1 else 0
            val_recs += rs[:k]
            train_recs += rs[k:]
    print(f"train {len(train_recs)} receipts, validate on {len(val_recs)} "
          f"({', '.join(f'{s}={sum(r['source'] == s for r in train_recs)}' for s in sorted({r['source'] for r in train_recs}))})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        tokenizer, model = build_smoke_model(train_recs + val_recs, Path(args.out), args.scratch_hidden,
                                             args.scratch_layers)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, add_prefix_space=True)
        model = AutoModelForTokenClassification.from_pretrained(
            args.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    model.to(device)

    wins = to_windows(train_recs, tokenizer, args.own_weight)
    keys = ("input_ids", "attention_mask", "bbox", "labels")
    tensors = {k: torch.tensor([w[k] for w in wins]) for k in keys}
    n = len(wins)
    steps = max(1, (n + args.batch - 1) // args.batch) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []
    gold = [r["labels"] for r in val_recs]
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        t0, total = time.time(), 0.0
        for s in range(0, n, args.batch):
            idx = perm[s:s + args.batch]
            batch = {k: v[idx].to(device) for k, v in tensors.items()}
            with torch.autocast("cuda", enabled=use_amp):
                loss = model(**batch).loss
            opt.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            total += loss.item() * len(idx)
        scores = entity_scores(gold, predict_records(model, tokenizer, val_recs, device)) if val_recs else \
            {"overall": {"f1": 0.0}}
        f1 = scores["overall"]["f1"]
        history.append({"epoch": epoch, "loss": round(total / n, 4), "val_f1": f1})
        print(f"epoch {epoch:2d}  loss {total / n:.4f}  val entity-F1 {f1:.4f}  ({time.time() - t0:.0f}s)")
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            (out / "kie_meta.json").write_text(json.dumps({
                "version": time.strftime("%Y%m%d-%H%M"), "base_model": "smoke" if args.smoke else args.model,
                "epoch": epoch, "val": scores, "train_receipts": len(train_recs),
                "val_receipts": len(val_recs), "labels": LABELS}, indent=1))
    (out / "kie_history.json").write_text(json.dumps(history, indent=1))
    meta = json.loads((out / "kie_meta.json").read_text())
    print(f"\nbest epoch {meta['epoch']}  entity-F1 {best_f1:.4f}  -> {out}")
    for e, v in meta["val"].get("per_entity", {}).items():
        print(f"  {e:16s} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  (n={v['support']})")


if __name__ == "__main__":
    main()
