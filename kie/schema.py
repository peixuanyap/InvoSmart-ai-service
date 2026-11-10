"""
Key Information Extraction (KIE) — the label set and the one data format every
source is converted into.

A receipt is a list of WORDS, each with a box and a LABEL. The label says what
the word is part of, in BIO form: "B-TOTAL_PAYABLE" begins the amount payable,
"I-SUPPLIER_NAME" continues the supplier's name, "O" is anything else. A layout
model learns to predict these labels from the words, their positions and their
neighbours, which is what lets it read a layout no rule was written for.

One record (a .json file per receipt):

    {
      "id": "own_receipt_07",
      "source": "own" | "sroie" | "cord",
      "image": "receipt_07.png",          # file next to the json, same pixels the boxes refer to
      "width": 800, "height": 1045,
      "words":  [{"text": "THUNDER", "box": [12, 8, 98, 30]}, ...],   # pixel x0, y0, x1, y1
      "labels": ["B-SUPPLIER_NAME", ...],                              # one per word
      "verified": false,                  # true once a person has checked it in Label Studio
      "meta": {...}                       # where it came from, auto-label quality, etc.
    }
"""
from __future__ import annotations

import json
from pathlib import Path

# Field entities. Header and summary fields are the LHDN fields; the ITEM_*
# entities are the columns of a line item.
ENTITIES = [
    "SUPPLIER_NAME", "SUPPLIER_ADDRESS", "SUPPLIER_REG", "SUPPLIER_SST", "SUPPLIER_TIN", "SUPPLIER_PHONE",
    "INVOICE_NO", "ISSUE_DATE", "ISSUE_TIME", "BUYER_NAME", "PAYMENT_MODE",
    "ITEM_DESC", "ITEM_QTY", "ITEM_PRICE", "ITEM_AMOUNT", "ITEM_DISCOUNT",
    "SUBTOTAL", "DISCOUNT", "CHARGE", "TAX", "ROUNDING", "TOTAL_PAYABLE", "PAID", "CHANGE",
]

LABELS = ["O"] + [f"{p}-{e}" for e in ENTITIES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# Payload field key (extract.py / annotate.plan) -> entity.
FIELD_TO_ENTITY = {
    "supplier_name": "SUPPLIER_NAME", "registration_no": "SUPPLIER_REG", "sst": "SUPPLIER_SST",
    "tin": "SUPPLIER_TIN", "supplier_phone": "SUPPLIER_PHONE", "invoice_number": "INVOICE_NO",
    "issue_date": "ISSUE_DATE", "issue_time": "ISSUE_TIME", "buyer_name": "BUYER_NAME",
    "payment_mode": "PAYMENT_MODE", "subtotal": "SUBTOTAL", "discount_amount": "DISCOUNT",
    "charge_amount": "CHARGE", "total_tax_amount": "TAX", "rounding_amount": "ROUNDING",
    "total_payable": "TOTAL_PAYABLE", "paid_amount": "PAID", "change_amount": "CHANGE",
}
ENTITY_TO_FIELD = {e: f for f, e in FIELD_TO_ENTITY.items()}

# annotate.plan item part -> entity.
ITEM_PART_TO_ENTITY = {"desc": "ITEM_DESC", "qty": "ITEM_QTY", "price": "ITEM_PRICE",
                       "amount": "ITEM_AMOUNT", "discount": "ITEM_DISCOUNT"}


def bio(entity: str, first: bool) -> str:
    return f"{'B' if first else 'I'}-{entity}"


def entity_of(label: str) -> str | None:
    return None if label == "O" else label[2:]


def spans(labels: list[str]) -> list[tuple[str, int, int]]:
    """
    BIO labels -> entity spans (entity, first word, last word inclusive).
    An I- that does not continue the same entity starts a new span, which is
    how a model's slightly malformed output is still read sensibly.
    """
    out: list[tuple[str, int, int]] = []
    cur: list | None = None
    for i, lab in enumerate(labels):
        ent = entity_of(lab)
        if ent is None:
            if cur:
                out.append(tuple(cur))
            cur = None
            continue
        if lab.startswith("B-") or cur is None or cur[0] != ent or cur[2] != i - 1:
            if cur:
                out.append(tuple(cur))
            cur = [ent, i, i]
        else:
            cur[2] = i
    if cur:
        out.append(tuple(cur))
    return out


def normalise_box(box, width: int, height: int) -> list[int]:
    """Pixel box -> the 0-1000 grid layout models are trained on."""
    x0, y0, x1, y1 = box
    w, h = max(width, 1), max(height, 1)
    clamp = lambda v: max(0, min(1000, int(round(v))))
    return [clamp(1000 * x0 / w), clamp(1000 * y0 / h), clamp(1000 * x1 / w), clamp(1000 * y1 / h)]


def save_record(rec: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(rec["words"]) == len(rec["labels"]), rec["id"]
    p = out_dir / f"{rec['id']}.json"
    p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return p


def load_records(*dirs: str | Path) -> list[dict]:
    recs = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            if "words" in r and "labels" in r:
                r["_dir"] = str(Path(d))
                recs.append(r)
    return recs
