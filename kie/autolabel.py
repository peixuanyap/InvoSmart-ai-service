"""
Auto-label your own receipts with the CURRENT pipeline, so a person only has to
correct labels instead of drawing every one.

    python -m kie.autolabel --src evaluate/data --out kie/data/own
    python -m kie.autolabel --src my_receipts --out kie/data/own --labelstudio kie/data/own_ls.json

For each image it runs exactly what /extract runs (preprocess -> OCR ->
extract), then asks the overlay planner (annotate.plan) which words each value
was read from. Those words get that field's label; item names, quantities,
prices and amounts get the item labels; everything else is "O". The saved
image is the PREPROCESSED page, so every box lines up with it.

Auto-labels are only as good as the rules that made them, so each record
carries the receipt's readiness score and check results (`meta.auto`), and
training uses only receipts that balanced unless told otherwise. Anything
checked by a person in Label Studio is marked `verified` and always used.

    python -m kie.autolabel --import-ls export.json --out kie/data/own

reads a Label Studio export back and overwrites the labels with the human ones.

PRIVACY: the output holds real receipt text. Keep kie/data/ out of git.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.annotate import plan  # noqa: E402
from app.extract import extract_all, prepare_result  # noqa: E402
from app.items import ADDRESS_LIKE  # noqa: E402
from app.ocr import resolve_engine, run_ocr  # noqa: E402
from app.preprocess import preprocess  # noqa: E402
from app.readiness import assess as assess_readiness  # noqa: E402
from kie.schema import (ENTITIES, FIELD_TO_ENTITY, ITEM_PART_TO_ENTITY, LABELS, bio,  # noqa: E402
                        save_record)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
_RE_POSTCODE = re.compile(r"\b\d{5}\b")


def _inside(word, box, pad: int = 3) -> bool:
    cx, cy = word.x + word.w / 2.0, word.y + word.h / 2.0
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def label_result(result, payload: dict) -> tuple[list, list[str]]:
    """
    Words in reading order and one BIO label per word, from where the pipeline
    says each value came from. Exposed separately so tests can run it on a
    synthetic layout without an image or an OCR engine.
    """
    pl = plan(result, payload)
    words = [w for line in result.lines for w in line.words]
    index = {id(w): i for i, w in enumerate(words)}
    ent = ["O"] * len(words)
    span_id = [-1] * len(words)
    next_span = [0]

    def mark(box, entity: str, overwrite: bool) -> None:
        hits = [i for i, w in enumerate(words) if _inside(w, box)]
        if not hits:
            return
        sid = next_span[0]
        next_span[0] += 1
        for i in hits:
            if ent[i] == "O" or overwrite:
                ent[i] = entity
                span_id[i] = sid

    # Items first, then header/summary fields on top: a field box is drawn on
    # its own label line, an item part only inside its row.
    for it in pl["items"]:
        for part, entity in ITEM_PART_TO_ENTITY.items():
            for b in it["parts"].get(part, []):
                mark(b, entity, overwrite=False)
    for key, box in pl["fields"].items():
        entity = FIELD_TO_ENTITY.get(key)
        if entity is None:
            continue                       # currency / tax type / rate are codes, not spans
        mark(box, entity, overwrite=True)
        for b in pl.get("extra", {}).get(key, []):
            mark(b, entity, overwrite=True)

    _mark_supplier_address(result, words, index, ent, span_id, next_span)

    labels = []
    for i in range(len(words)):
        if ent[i] == "O":
            labels.append("O")
        else:
            first = i == 0 or span_id[i - 1] != span_id[i] or ent[i - 1] != ent[i]
            labels.append(bio(ent[i], first))
    return words, labels


def _mark_supplier_address(result, words, index, ent, span_id, next_span) -> None:
    """
    The pipeline does not extract the supplier's address, but the public
    datasets label it, so leaving it "O" here would teach the model two
    opposite things. Label the address block under the supplier name: the run
    of lines that look like an address (street keyword with a number, commas,
    a postcode), plus a short line that ends one ("CHERAS").
    """
    lines = result.lines
    sup_line = next((k for k, l in enumerate(lines)
                     if any(ent[index[id(w)]] == "SUPPLIER_NAME" for w in l.words)), None)
    if sup_line is None:
        return
    in_block = False
    for k in range(sup_line, min(sup_line + 7, len(lines))):
        line = lines[k]
        free = [w for w in line.words if ent[index[id(w)]] == "O"]
        if not free:
            continue
        text = " ".join(w.text for w in free)
        looks = bool(ADDRESS_LIKE.search(text) or _RE_POSTCODE.search(text))
        tail = in_block and len(free) <= 3 and not re.search(r"\d{6,}|:", text)
        if not (looks or tail):
            if in_block:
                break
            continue
        in_block = True
        sid = next_span[0]
        if not (k > sup_line and any(ent[index[id(w)]] == "SUPPLIER_ADDRESS" for w in lines[k - 1].words)):
            next_span[0] += 1          # the address is ONE entity across its lines
        else:
            sid = next_span[0] - 1
        for w in free:
            i = index[id(w)]
            ent[i] = "SUPPLIER_ADDRESS"
            span_id[i] = sid


def autolabel_image(path: Path, out_dir: Path, engine: str) -> dict:
    img, _ = preprocess(path.read_bytes(), profile="tesseract" if engine == "tesseract" else "rapid")
    result = prepare_result(run_ocr(img, engine=engine))
    payload = extract_all(result, already_prepared=True)
    words, labels = label_result(result, payload)
    readiness = assess_readiness(payload, None)
    h, w = img.shape[:2]
    rec_id = f"own_{path.stem}"
    image_name = f"{rec_id}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / image_name), img)
    rec = {
        "id": rec_id, "source": "own", "image": image_name, "width": int(w), "height": int(h),
        "words": [{"text": wd.text, "box": [int(wd.x), int(wd.y), int(wd.right), int(wd.bottom)]} for wd in words],
        "labels": labels, "verified": False,
        "meta": {"file": path.name, "engine": result.engine,
                 "auto": {"readiness": readiness.score,
                          "checks_ok": all(c["ok"] for c in payload["checks"]),
                          "n_labelled": sum(l != "O" for l in labels)}},
    }
    save_record(rec, out_dir)
    return rec


# ── Label Studio ────────────────────────────────────────────────────────────
LS_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
""" + "\n".join(f'    <Label value="{e}"/>' for e in ENTITIES) + """
  </RectangleLabels>
</View>
"""


def to_labelstudio(records: list[dict], image_url_prefix: str) -> list[dict]:
    """
    One Label Studio task per receipt, pre-annotated with one rectangle per
    labelled ENTITY span (not per word), so a reviewer drags a few boxes
    instead of hundreds.
    """
    from kie.schema import spans
    tasks = []
    for r in records:
        W, H = r["width"], r["height"]
        result = []
        for k, (ent, a, b) in enumerate(spans(r["labels"])):
            boxes = [r["words"][i]["box"] for i in range(a, b + 1)]
            # A span across lines becomes one rectangle per line, so it never
            # swallows the words between.
            rows: list[list] = []
            for bx in sorted(boxes, key=lambda b_: (b_[1] + b_[3]) / 2):
                cy, hh = (bx[1] + bx[3]) / 2, max(1, bx[3] - bx[1])
                if rows and abs(cy - (rows[-1][-1][1] + rows[-1][-1][3]) / 2) <= hh / 2:
                    rows[-1].append(bx)
                else:
                    rows.append([bx])
            for j, row in enumerate(rows):
                x0, y0 = min(b_[0] for b_ in row), min(b_[1] for b_ in row)
                x1, y1 = max(b_[2] for b_ in row), max(b_[3] for b_ in row)
                result.append({
                    "id": f"{r['id']}_{k}_{j}", "type": "rectanglelabels", "from_name": "label",
                    "to_name": "image", "original_width": W, "original_height": H,
                    "value": {"x": 100 * x0 / W, "y": 100 * y0 / H, "width": 100 * (x1 - x0) / W,
                              "height": 100 * (y1 - y0) / H, "rectanglelabels": [ent]}})
        tasks.append({"data": {"image": f"{image_url_prefix}{r['image']}", "kie_id": r["id"]},
                      "predictions": [{"model_version": "invosmart-rules", "result": result}]})
    return tasks


def import_labelstudio(export_path: Path, out_dir: Path) -> int:
    """Overwrite each record's labels with the rectangles a person drew/kept."""
    tasks = json.loads(export_path.read_text(encoding="utf-8"))
    n = 0
    for t in tasks:
        rid = (t.get("data") or {}).get("kie_id")
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        p = out_dir / f"{rid}.json"
        if not rid or not anns or not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        W, H = rec["width"], rec["height"]
        ent = ["O"] * len(rec["words"])
        span_of = [-1] * len(rec["words"])
        rects = [x for x in anns[-1]["result"] if x.get("type") == "rectanglelabels"]
        for k, x in enumerate(rects):
            v = x["value"]
            box = (v["x"] * W / 100, v["y"] * H / 100, (v["x"] + v["width"]) * W / 100,
                   (v["y"] + v["height"]) * H / 100)
            for i, wd in enumerate(rec["words"]):
                cx = (wd["box"][0] + wd["box"][2]) / 2
                cy = (wd["box"][1] + wd["box"][3]) / 2
                if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                    ent[i] = v["rectanglelabels"][0]
                    span_of[i] = k
        rec["labels"] = [("O" if e == "O" else bio(e, i == 0 or ent[i - 1] != e or span_of[i - 1] != span_of[i]))
                         for i, e in enumerate(ent)]
        assert all(l in LABELS for l in rec["labels"])
        rec["verified"] = True
        save_record(rec, out_dir)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="folder of receipt images")
    ap.add_argument("--out", required=True, help="output folder (keep it out of git)")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--labelstudio", help="also write Label Studio tasks to this json")
    ap.add_argument("--image-url-prefix", default="/data/local-files/?d=own/",
                    help="how Label Studio reaches the saved images")
    ap.add_argument("--import-ls", help="read a Label Studio export back into --out")
    args = ap.parse_args()
    out = Path(args.out)

    if args.import_ls:
        print(f"updated {import_labelstudio(Path(args.import_ls), out)} records from Label Studio")
        return
    if not args.src:
        ap.error("--src is required unless --import-ls is given")
    engine = resolve_engine(args.engine)
    recs = []
    for p in sorted(Path(args.src).iterdir()):
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        r = autolabel_image(p, out, engine)
        a = r["meta"]["auto"]
        print(f"{p.name:28s} words={len(r['words']):4d} labelled={a['n_labelled']:4d} "
              f"readiness={a['readiness']:3d} checks_ok={a['checks_ok']}")
        recs.append(r)
    if args.labelstudio:
        Path(args.labelstudio).write_text(json.dumps(to_labelstudio(recs, args.image_url_prefix), indent=1),
                                          encoding="utf-8")
        (out / "labelstudio_config.xml").write_text(LS_CONFIG, encoding="utf-8")
        print(f"Label Studio tasks -> {args.labelstudio}; labelling config -> {out / 'labelstudio_config.xml'}")


if __name__ == "__main__":
    main()
