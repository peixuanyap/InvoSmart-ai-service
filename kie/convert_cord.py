"""
CORD v2 (1,000 receipts with LINE ITEMS labelled) -> the KIE record format.

On Colab (Hugging Face):
    pip install datasets
    python -m kie.convert_cord --hf naver-clova-ix/cord-v2 --out kie/data/cord

From a downloaded copy (the original release's json/ + image/ folders):
    python -m kie.convert_cord --local CORD/train --out kie/data/cord

CORD labels every word with a category; only VALUE words become entities
(`is_key` words such as "TOTAL" stay "O" — the model must learn that the label
word sits next to the value, not that it is one):

    menu.nm -> ITEM_DESC        menu.cnt -> ITEM_QTY        menu.unitprice -> ITEM_PRICE
    menu.price -> ITEM_AMOUNT   menu.discountprice -> ITEM_DISCOUNT
    sub_total.subtotal_price -> SUBTOTAL     sub_total.discount_price -> DISCOUNT
    sub_total.service_price / othersvc_price -> CHARGE     sub_total.tax_price -> TAX
    total.total_price -> TOTAL_PAYABLE       total.cashprice / creditcardprice / emoneyprice -> PAID
    total.changeprice -> CHANGE

CORD is Indonesian (amounts like "45,500"); it teaches the item-table and
summary LAYOUT, which carries over. Licence: CC BY 4.0 (Clova AI).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kie.schema import bio, save_record  # noqa: E402

CATEGORY = {
    "menu.nm": "ITEM_DESC", "menu.cnt": "ITEM_QTY", "menu.unitprice": "ITEM_PRICE",
    "menu.price": "ITEM_AMOUNT", "menu.discountprice": "ITEM_DISCOUNT",
    "sub_total.subtotal_price": "SUBTOTAL", "sub_total.discount_price": "DISCOUNT",
    "sub_total.service_price": "CHARGE", "sub_total.othersvc_price": "CHARGE",
    "sub_total.tax_price": "TAX", "total.total_price": "TOTAL_PAYABLE",
    "total.cashprice": "PAID", "total.creditcardprice": "PAID", "total.emoneyprice": "PAID",
    "total.changeprice": "CHANGE",
}


def convert_ground_truth(gt: dict, rec_id: str) -> tuple[list[dict], list[str], int, int]:
    """CORD ground-truth dict -> (words, labels, width, height), in reading order."""
    size = (gt.get("meta") or {}).get("image_size") or {}
    W, H = int(size.get("width", 0)), int(size.get("height", 0))
    items = []
    for li, line in enumerate(gt.get("valid_line", [])):
        ent = CATEGORY.get(line.get("category", ""))
        for wi, w in enumerate(line.get("words", [])):
            q = w["quad"]
            xs = [q["x1"], q["x2"], q["x3"], q["x4"]]
            ys = [q["y1"], q["y2"], q["y3"], q["y4"]]
            text = str(w.get("text", "")).strip()
            if not text:
                continue
            e = None if w.get("is_key") else ent
            items.append({"text": text, "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                          "entity": e, "span": (li, line.get("group_id"), line.get("category")),
                          "row": w.get("row_id", li)})
    # Reading order: by visual row, then left to right.
    items.sort(key=lambda d: ((d["box"][1] + d["box"][3]) / 2 // max(8, (d["box"][3] - d["box"][1]) * 0.6),
                              d["box"][0]))
    labels = []
    for i, d in enumerate(items):
        if d["entity"] is None:
            labels.append("O")
            continue
        prev = items[i - 1] if i else None
        first = prev is None or prev["entity"] != d["entity"] or prev["span"] != d["span"]
        labels.append(bio(d["entity"], first))
    words = [{"text": d["text"], "box": d["box"]} for d in items]
    if not W or not H:
        W = max((w["box"][2] for w in words), default=1) + 10
        H = max((w["box"][3] for w in words), default=1) + 10
    return words, labels, W, H


def _write(rec_id: str, gt: dict, image_bytes: bytes | None, out: Path) -> dict:
    words, labels, W, H = convert_ground_truth(gt, rec_id)
    image_name = f"{rec_id}.png"
    if image_bytes:
        out.mkdir(parents=True, exist_ok=True)
        (out / image_name).write_bytes(image_bytes)
    rec = {"id": rec_id, "source": "cord", "image": image_name, "width": W, "height": H,
           "words": words, "labels": labels, "verified": True, "meta": {}}
    save_record(rec, out)
    return rec


def from_hf(name: str, out: Path) -> int:
    from datasets import load_dataset          # Colab: pip install datasets
    n = 0
    for split in ("train", "validation", "test"):
        ds = load_dataset(name, split=split)
        for k, row in enumerate(ds):
            gt = json.loads(row["ground_truth"])
            buf = io.BytesIO()
            row["image"].save(buf, format="PNG")
            _write(f"cord_{split}_{k:04d}", gt, buf.getvalue(), out / split)
            n += 1
    return n


def from_local(folder: Path, out: Path) -> int:
    n = 0
    for jp in sorted((folder / "json").glob("*.json")):
        gt = json.loads(jp.read_text(encoding="utf-8"))
        img = next((folder / "image" / f"{jp.stem}{ext}" for ext in (".png", ".jpg")
                    if (folder / "image" / f"{jp.stem}{ext}").exists()), None)
        _write(f"cord_{folder.name}_{jp.stem}", gt, img.read_bytes() if img else None, out)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf", help="Hugging Face dataset name, e.g. naver-clova-ix/cord-v2")
    g.add_argument("--local", help="folder with json/ and image/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    n = from_hf(args.hf, Path(args.out)) if args.hf else from_local(Path(args.local), Path(args.out))
    print(f"converted {n} receipts -> {args.out}")


if __name__ == "__main__":
    main()
