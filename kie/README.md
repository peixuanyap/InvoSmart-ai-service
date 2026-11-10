# kie/ — the layout model (Key Information Extraction)

The rules in `app/` read fields with hand-written logic. This folder trains a
**layout model** that learns where fields sit from labelled receipts, so it can
read layouts no rule was written for. The service merges both (`_apply_kie` in
`app/extract.py`); with no trained model installed it runs on rules alone.

| Step | Where | Command |
| --- | --- | --- |
| 1. Auto-label your receipts | your PC | `python -m kie.autolabel --src <folder of receipts> --out kie/data/own --labelstudio kie/data/own_ls.json` |
| 2. Check / fix the labels | Label Studio | import `own_ls.json`, labelling config `kie/data/own/labelstudio_config.xml`; export JSON |
| 3. Read the fixes back | your PC | `python -m kie.autolabel --import-ls export.json --out kie/data/own` |
| 4. Train | Google Colab (T4 GPU) | open `kie/train_colab.ipynb`, run all cells |
| 5. Install the model | your PC | unzip `kie_model.zip` into `models/kie/`, restart the service |
| 6. Compare | your PC | `KIE_DISABLE=1 python -m evaluate.evaluate_fields` vs `python -m evaluate.evaluate_fields` |

Files:

- `schema.py` — the 24 entities (BIO labels) and the record format every source is converted to.
- `autolabel.py` — labels your receipts using the current pipeline's own overlay mapping; Label Studio export/import.
- `convert_sroie.py` — ICDAR-2019 SROIE, 626 Malaysian receipts (company, address, date, total).
- `convert_cord.py` — CORD v2, 1,000 receipts with line items and summary amounts.
- `train.py` — fine-tunes LiLT (MIT licence) with overlapping 512-token windows; reports entity-level F1; `--smoke` runs offline.
- `evaluate.py` — entity-level scores on held-out records.
- `../app/kie_model.py` — loads `models/kie` at runtime; shared encoder so training and serving match.

Install for training/serving: `pip install -r requirements-kie.txt`.

**Keep out of git** (add to `.gitignore`): `kie/data/` (real receipt text and images) and
`models/kie/` (~500 MB; keep it on Drive or a release instead).

**How the merge decides** (text fields — supplier, buyer, invoice no., date, IDs, payment mode):
agree → confidence +5 · rules empty and model ≥ 80 % → model fills it · rules unsure (< 75 %)
and model ≥ 90 % → model replaces it · otherwise keep the rules' value, add the model's as a
candidate, cap confidence at 70 (goes to review). Money: the arithmetic checks stay in charge; a
model that reads a different amount payable adds a failed check, it never replaces the total.
