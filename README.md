# InvoSmart AI Service

Reads a receipt or invoice (photo, screenshot or PDF) and returns the fields
an LHDN e-invoice needs: supplier, TIN, registration and SST numbers, invoice
number, date, buyer, line items, tax, discounts and totals. Every field comes
back with a confidence score and a readiness score for the whole document.
Python + FastAPI, fully local, with no paid API.

## How a receipt is read

| Step | File | What it does |
|---|---|---|
| 1 | `app/quality.py` | Rejects a photo too blurred to read; detects screenshots |
| 2 | `app/preprocess.py` | Crops to the paper, straightens it, removes shadows (photos only) |
| 3 | `app/ocr.py` | RapidOCR (Tesseract as fallback); rebuilds lines and columns |
| 4 | `app/emphasis.py` | Bold / large text, used as a tie-break for the supplier name and the total |
| 5 | `app/extract.py`, `app/items.py` | Rules: header fields, line items, totals, arithmetic checks |
| 6 | `app/memory.py` | Supplier memory: a confirmed TIN, SST and so on are filled in next time |
| 7 | `app/learning.py` | Learns a layout from the user's corrections: where each value sits, bill labels, item columns |
| 8 | `app/kie_model.py` | Layout model (LiLT), if one is trained into `models/kie` |
| 9 | `app/llm.py` | Local LLM (Ollama + Llama 3.2), only if switched on; fills gaps only |
| 10 | `app/classify.py` | LHDN classification code per item |
| 11 | `app/readiness.py` | 0–100 readiness score and what to fix first |

Steps 7–9 can never overwrite a value with something that is not printed on
the page. Money is always decided by the arithmetic checks.

## 1. Install (Windows, once)

Use **Python 3.12** (onnxruntime has no wheels yet for the newest versions).

```
cd ai-service
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell blocks `activate`, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Train the item classifier once (about 1 minute):

```
python -m train.seed_data
python -m train.train_classifier
```

## 2. Run on localhost

```
uvicorn app.main:app --reload --port 8001
```

| Open | What it is |
|---|---|
| http://127.0.0.1:8001/health | Status: classifier, OCR engines, LLM |
| http://127.0.0.1:8001/docs | Swagger: try every endpoint from the browser |
| http://127.0.0.1:8001/debug/view | Drag-and-drop page: preprocessing before and after |
| http://127.0.0.1:8001/debug/review | Review page: correct by pointing at the receipt, and watch the layout be learned |

### Try a receipt

In Swagger (`/docs`):

1. Open `POST /extract` and choose **Try it out**.
2. Choose a receipt file and select **Execute**.
3. Read the JSON response:

| Key | Meaning |
|---|---|
| `fields` | Each value with `confidence` and `source` (`printed`, `anchor`, `template`, `model`, `llm`…) |
| `items`, `summary`, `checks` | Line items, totals, and whether the arithmetic adds up |
| `readiness` | Score, verdict and `fix_first` |
| `emphasis` | Bold / large text found, and how it was measured |
| `learning` | Labels and template fields learned from earlier corrections that were used |
| `kie`, `llm` | What the layout model and the LLM did, if they ran |
| `extraction_id` | Keep this; send it back with the corrections |

To see where each value was read, open `POST /debug/annotate` and upload the
same file. It returns the page with every value boxed.

From the command line instead:

```
curl -F "file=@samples/watsons.png" http://127.0.0.1:8001/extract
curl -F "file=@samples/watsons.png" http://127.0.0.1:8001/debug/annotate -o overlay.png
```

### Try learning a layout: the review page

Open **http://127.0.0.1:8001/debug/review**.

1. Choose a receipt the system reads wrongly and click **Read receipt**. The
   banner says "New layout: nothing learned for it yet".
2. For each wrong value, click **Point** on its row (or click into it), then
   click the words on the receipt, or drag a box around them. Mark a row that
   is not a real item with **Not an item**.
3. Click **Save corrections**. The result lists what was learned: where each
   field sits (beside its label, under a heading, or at a position), the
   bill labels, the item columns, and the training record saved for the
   layout model.
4. Read **another document with the same layout**, with different values or
   even a different supplier. The banner says "Learned layout recognised" and
   the values come out right (source `template`, 86% after one correction,
   92% after two).

**What has been learned** shows the store. `POST /learning/forget` with
`{"label": "grand sum"}` removes one bill label; `POST /learning/forget-template`
with `{"key": "name:contoso traders"}` removes a whole learned layout.

The learning is stored in `data/learning.json`, snapshots in
`data/snapshots/` (kept 30 days), and training records in `kie/data/own/`.
Delete them to start from nothing. Learning is shared by every company
using the service. The request formats for your own review screen are in
`REVIEW_API.md`.

## 3. Switch on the local LLM (optional)

See `LLM_SETUP.md`. In short: install Ollama from https://ollama.com/download,
run `ollama pull llama3.2`, then start the service with:

```
$env:LLM_ENABLED="1"
uvicorn app.main:app --reload --port 8001
```

`/health` should then show `"llm": {"reachable": true, "model_downloaded": true, …}`.

## 4. The layout model (optional)

Without a trained model the service runs on rules (and the LLM, if it is
on). To train one, follow `kie/README.md` (Google Colab, free GPU), then
copy the trained folder to `models/kie/` and restart. `/extract` then reports
`"kie": {"used": true, …}`.

## 5. Test

```
python -m pytest -q
```

All tests should pass. They need no Ollama, no trained model and no real
receipts: fakes stand in for the model and the LLM. A few end-to-end tests
skip when the sample images are missing.

| Test file | Covers |
|---|---|
| `test_items.py`, `test_ecommerce.py` | Rules for each receipt layout met so far |
| `test_quality_readiness.py`, `test_overlay.py` | Photo quality gate, readiness score, overlay |
| `test_emphasis.py` | Bold and text size |
| `test_learning.py`, `test_layout_learning.py` | Learning from corrections: labels, positions, fingerprint, item columns, training records |
| `test_purchase_order.py` | Purchase-order rules: SUPPLIER block, PO No, US dates, currency |
| `test_kie.py` | Layout-model data pipeline and merge (training smoke test needs torch) |
| `test_llm.py` | LLM fallback: fills only printed values, never overwrites, Ollama down |
| `test_api.py`, `test_classify.py` | API endpoints, classification |

Field accuracy on real receipts (the number for the report):

```
python -m evaluate.evaluate_fields
```

It reads every `receipt_NN.(png|jpg|jpeg)` in `evaluate/data` that has a
`receipt_NN.json` of correct values beside it (see `evaluate/data/README.md`),
and prints per-receipt and per-field accuracy plus the confidence
calibration. To compare with the LLM on:

```
$env:LLM_ENABLED="1"; $env:LLM_MODE="always"; python -m evaluate.evaluate_fields
```

## Privacy

Real receipts carry personal data. `samples/`, `evaluate/data/`,
`data/learning.json`, `data/snapshots/`, `kie/data/` and `models/kie/` are
all in `.gitignore`. Keep them local; never push them to GitHub.

## Connecting from Node

Set `AI_SERVICE_URL=http://127.0.0.1:8001` in the backend's `.env`. Node
calls the following endpoints:

| Endpoint | When |
|---|---|
| `POST /extract` | On upload; store the returned `extraction_id` with the draft invoice |
| `POST /corrections` | On save, with `extraction_id` and every field's `{extracted, corrected}` |
| `POST /classify` | When the user edits an item description |
