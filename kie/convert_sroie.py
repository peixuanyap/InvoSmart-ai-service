"""
ICDAR-2019 SROIE (scanned MALAYSIAN receipts) -> the KIE record format.

    git clone --depth 1 https://github.com/zzzDavid/ICDAR-2019-SROIE.git
    python -m kie.convert_sroie --sroie ICDAR-2019-SROIE/data --out kie/data/sroie

The repo's `data/` folder (626 receipts, annotation errors of the original
release corrected) holds, per receipt:
    img/NNN.jpg      the scan
    box/NNN.csv      x1,y1,...,x4,y4,TEXT   one OCR line per row
    key/NNN.json     {"company", "date", "address", "total"}

SROIE labels the four answers as STRINGS, not as positions, so this finds
which words hold each one:
  company, address  lines whose words (fuzzily, OCR is noisy) belong to the
                    answer, in the header, in reading order;
  date              the shortest run of words that spells the date;
  total             the amount equal to the total on a TOTAL line (not
                    SUB-TOTAL / TOTAL QTY / ROUNDING), bottom-most such line;
                    else the bottom-most equal amount.
Receipts where an answer cannot be found keep that field as "O" and are listed
in meta.missing, so training is never taught a wrong position.

Licence: SROIE is released for research use by the ICDAR 2019 organisers.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kie.schema import bio, save_record  # noqa: E402

ENTITY = {"company": "SUPPLIER_NAME", "address": "SUPPLIER_ADDRESS", "date": "ISSUE_DATE",
          "total": "TOTAL_PAYABLE"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tokens(s: str) -> list[str]:
    return [t for t in (_norm(x) for x in re.split(r"[\s,]+", s)) if t]


def read_boxes(path: Path) -> list[dict]:
    """One dict per OCR line: its text, its box, and its words with boxes."""
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.split(",", 8)
        if len(parts) < 9 or not parts[8].strip():
            continue
        try:
            xs = [int(float(v)) for v in parts[0:8:2]]
            ys = [int(float(v)) for v in parts[1:8:2]]
        except ValueError:
            continue
        text = parts[8].strip()
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        toks = text.split()
        unit = (x1 - x0) / max(sum(len(t) for t in toks) + len(toks) - 1, 1)
        cur, words = float(x0), []
        for t in toks:
            w = unit * len(t)
            words.append({"text": t, "box": [int(cur), y0, int(cur + w), y1]})
            cur += w + unit
        lines.append({"text": text, "box": [x0, y0, x1, y1], "words": words})
    lines.sort(key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0]))
    return lines


def _word_in(token: str, answer_tokens: list[str]) -> bool:
    """A word of the answer, allowing OCR noise ("BND" for "BHD") and a split
    word ("TIME LESS" for "TIMELESS")."""
    if not token:
        return False
    for a in answer_tokens:
        if token == a or (len(token) >= 3 and token in a) or difflib.SequenceMatcher(None, token, a).ratio() >= 0.8:
            return True
    return False


def _line_part(line: dict, answer_tokens: list[str]) -> list[int]:
    """
    The words of this line that belong to the answer, if they form one
    contiguous run covering most of the line or a good part of the answer.
    "KING'S CONFECTIONERY S/B 273500-U" -> the first three words.
    """
    flags = [_word_in(_norm(w["text"]), answer_tokens) for w in line["words"]]
    best: list[int] = []
    cur: list[int] = []
    for j, f in enumerate(flags):
        if f:
            cur.append(j)
            if len(cur) > len(best):
                best = list(cur)
        else:
            cur = []
    if not best:
        return []
    share_line = len(best) / len(flags)
    share_answer = len(best) / max(len(answer_tokens), 1)
    return best if share_line >= 0.75 or share_answer >= 0.5 else []


def _find_block(lines: list[dict], answer: str, start: int, limit: int, taken: set) -> list[tuple[int, list[int]]]:
    """
    The run of consecutive lines that spells `answer` best. Every candidate
    run is scored by how closely its text matches the whole answer, so a
    slogan sharing a word with the company ("NANDO'S, PERI-PERI CHICKEN")
    loses to the line that IS the company.
    """
    at = _tokens(answer)
    target = _norm(answer)
    parts = {k: _line_part(lines[k], at) for k in range(start, min(limit, len(lines))) if k not in taken}
    best, best_score = [], 0.0
    ks = sorted(parts)
    for i, k0 in enumerate(ks):
        if not parts[k0]:
            continue
        run = []
        for k in ks[i:]:
            if not parts[k] or (run and k != run[-1][0] + 1):
                break
            run.append((k, parts[k]))
            text = _norm(" ".join(lines[kk]["words"][j]["text"] for kk, js in run for j in js))
            score = difflib.SequenceMatcher(None, text, target).ratio()
            if score > best_score:
                best, best_score = list(run), score
    return best if best_score >= 0.6 else []


def _date_words(lines: list[dict], date: str) -> tuple[int, list[int]] | None:
    target = _norm(date)
    for k, l in enumerate(lines):
        if target not in _norm(l["text"]):
            continue
        ws = l["words"]
        best = None
        for a in range(len(ws)):
            acc = ""
            for b in range(a, len(ws)):
                acc += _norm(ws[b]["text"])
                if target in acc:
                    if best is None or b - a < best[1] - best[0]:
                        best = (a, b)
                    break
        if best:
            return k, list(range(best[0], best[1] + 1))
    return None


_RE_NOT_TOTAL = re.compile(r"sub\s*-?\s*total|total\s*(qty|quantity|item|excl|exclusive|before|gst\s*\d|sales\s*\(excl)|"
                           r"round|rounding|discount|saving|change|cash|tender", re.I)


def _total_word(lines: list[dict], total: str) -> tuple[int, int] | None:
    try:
        target = float(re.sub(r"[^\d.]", "", total))
    except ValueError:
        return None
    hits = []
    for k, l in enumerate(lines):
        for j, w in enumerate(l["words"]):
            m = re.search(r"\d[\d,]*\.\d{2}", w["text"])
            if m and abs(float(m.group(0).replace(",", "")) - target) < 0.005:
                hits.append((k, j))
    if not hits:
        return None

    def row_text(k: int) -> str:
        # a label is often its own OCR line on the same row as the amount
        cy = (lines[k]["box"][1] + lines[k]["box"][3]) / 2
        h = lines[k]["box"][3] - lines[k]["box"][1]
        return " ".join(l["text"] for l in lines if abs((l["box"][1] + l["box"][3]) / 2 - cy) <= max(h, 8) * 0.6)

    strong = re.compile(r"grand\s*total|total\s*amount|nett?\s*total|total\s*\(?rm\)?|total\s*incl|amount\s*due", re.I)
    labelled = []
    for k, j in hits:
        rt = row_text(k)
        if strong.search(rt) or (re.search(r"total|jumlah", rt, re.I) and not _RE_NOT_TOTAL.search(rt)):
            labelled.append((k, j))
    pick = labelled or hits
    return max(pick, key=lambda kj: (lines[kj[0]]["box"][1], kj[1]))


def convert_one(stem: str, sroie: Path, out: Path) -> dict | None:
    box_p, key_p, img_p = sroie / "box" / f"{stem}.csv", sroie / "key" / f"{stem}.json", sroie / "img" / f"{stem}.jpg"
    if not (box_p.exists() and key_p.exists() and img_p.exists()):
        return None
    key = json.loads(key_p.read_text(encoding="utf-8", errors="ignore"))
    lines = read_boxes(box_p)
    flat = [(k, j) for k, l in enumerate(lines) for j in range(len(l["words"]))]
    pos = {kj: i for i, kj in enumerate(flat)}
    ent = ["O"] * len(flat)
    span = [-1] * len(flat)
    missing = []

    def mark(word_ids: list[int], entity: str, sid: int) -> None:
        for i in word_ids:
            ent[i] = entity
            span[i] = sid

    taken: set = set()
    head_limit = max(8, int(len(lines) * 0.45))
    comp = _find_block(lines, key.get("company", ""), 0, head_limit, taken) if key.get("company") else []
    if comp:
        mark([pos[(k, j)] for k, js in comp for j in js], ENTITY["company"], 0)
        taken |= {k for k, _ in comp}
    elif key.get("company"):
        missing.append("company")
    addr = _find_block(lines, key.get("address", ""), (comp[-1][0] + 1) if comp else 0, head_limit + 4, taken) \
        if key.get("address") else []
    if addr:
        mark([pos[(k, j)] for k, js in addr for j in js], ENTITY["address"], 1)
        taken |= {k for k, _ in addr}
    elif key.get("address"):
        missing.append("address")
    dw = _date_words(lines, key["date"]) if key.get("date") else None
    if dw:
        mark([pos[(dw[0], j)] for j in dw[1]], ENTITY["date"], 2)
    elif key.get("date"):
        missing.append("date")
    tw = _total_word(lines, key["total"]) if key.get("total") else None
    if tw:
        mark([pos[tw]], ENTITY["total"], 3)
    elif key.get("total"):
        missing.append("total")

    words = [lines[k]["words"][j] for k, j in flat]
    labels = [("O" if e == "O" else bio(e, i == 0 or ent[i - 1] != e or span[i - 1] != span[i]))
              for i, e in enumerate(ent)]
    out.mkdir(parents=True, exist_ok=True)
    image_name = f"sroie_{stem}.jpg"
    shutil.copyfile(img_p, out / image_name)
    import cv2
    h, w = cv2.imread(str(img_p)).shape[:2]
    rec = {"id": f"sroie_{stem}", "source": "sroie", "image": image_name, "width": int(w), "height": int(h),
           "words": words, "labels": labels, "verified": True,
           "meta": {"missing": missing, "key": key}}
    save_record(rec, out)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sroie", required=True, help="the repo's data/ folder (img/, box/, key/)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sroie, out = Path(args.sroie), Path(args.out)
    stems = sorted(p.stem for p in (sroie / "key").glob("*.json"))
    found = {k: 0 for k in ENTITY}
    n = 0
    for s in stems:
        r = convert_one(s, sroie, out)
        if not r:
            continue
        n += 1
        for k in ENTITY:
            if k not in r["meta"]["missing"] and r["meta"]["key"].get(k):
                found[k] += 1
    print(f"converted {n} receipts -> {out}")
    for k, v in found.items():
        print(f"  {k:8s} located in {v}/{n} ({100 * v / max(n, 1):.1f}%)")


if __name__ == "__main__":
    main()
