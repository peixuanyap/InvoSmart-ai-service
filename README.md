# InvoSmart AI Service

Reads a receipt or invoice (photo, screenshot or PDF) and returns the fields
an LHDN e-invoice needs: supplier, TIN, registration and SST numbers, invoice
number, date, buyer, line items, tax, discounts and totals. Every field comes
back with a confidence score and a readiness score for the whole document.
Python + FastAPI. It runs fully on your PC with no paid API; an LLM (Ollama on
your PC, or Google's Gemini) is optional and chosen per upload.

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
| 9 | `app/llm.py`, `app/llm_gemini.py` | LLM (Ollama or Gemini), only if picked on the upload page; fills missing fields and settles unsure ones |
| 10 | `app/classify.py` | LHDN classification code per item |
| 11 | `app/readiness.py` | 0–100 readiness score and what to fix first |

Steps 7–9 can never overwrite a value with something that is not printed on
the page. Money is always decided by the arithmetic checks.

## 1. Install (Windows, once)

Use **Python 3.12 or newer** (the deployed image uses 3.14).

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
uvicorn app.main:app --reload --port 8001 --env-file .env
```

`--env-file .env` loads the settings in this folder's `.env` file (create it;
it is in `.gitignore`). Leave the option out if there is no `.env`. The
service does not read `.env` by itself. Write values without quotes:

```
GEMINI_API_KEY=AIza...
GEMINI_MODELS=gemini-3.8-flash,gemini-3.5-flash-lite
```

| Setting | Default | What |
|---|---|---|
| `GEMINI_API_KEY`, `GEMINI_MODELS` | none | Lets the upload page offer Gemini (`LLM_SETUP.md`) |
| `LLM_ENABLED`, `LLM_PROVIDER` | off | Only what the upload page's switch starts on |
| `LLM_DEBUG` | off | `1` prints what is sent to the LLM. Your own PC only: it prints invoice text |
| `OCR_ENGINE` | `auto` | `rapid` (RapidOCR), `tesseract`, or `auto` (RapidOCR, Tesseract as fallback) |
| `AI_SERVICE_TOKEN` | none | Deployed only: every call must carry it in `X-AI-Token` (`/health` stays open) |
| `AI_DATABASE_URL` | none | Deployed only: keep the learning in PostgreSQL instead of `data/` |

Locally leave the last two unset: nothing is checked and learning stays in
files, as before.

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
Delete them to start from nothing. When deployed with `AI_DATABASE_URL`, all
three are kept in PostgreSQL instead (tables `ai_kv`, `ai_log`, `ai_snapshot`).
Learning is shared by every company using the service. The request formats for your own review screen are in
`REVIEW_API.md`.

## 3. An LLM (optional)

See `LLM_SETUP.md`. The upload page has a switch, **Off / Ollama / Gemini**;
each upload uses the one picked. An option can be picked when this service can
use it (`GET /llm/options` says why one is greyed out):

- **Ollama** (on your PC): install it from https://ollama.com/download, run
  `ollama pull llama3.2`, and keep the Ollama app running.
- **Gemini**: put `GEMINI_API_KEY` and `GEMINI_MODELS` in `.env` (above).
  Sample or fictional invoices only: on the free tier Google may use what is sent.

`/health` shows the default LLM and, for Gemini, each model's state and a
`key_hint` to confirm the right key was loaded.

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
| `test_llm.py`, `test_llm_weighing.py` | LLM step: only printed values, weighing LLM against rules, Ollama down |
| `test_llm_gemini.py`, `test_llm_choice.py`, `test_llm_settings.py` | Gemini (fallback between models, quota), the per-upload switch, settings |
| `test_simple_invoice.py`, `test_address.py`, `test_glued_dates.py`, `test_label_colon.py` | Template invoices, addresses, dates glued to labels, labels with a lone colon |
| `test_deploy.py` | The shared secret; learning kept in PostgreSQL (needs `AI_TEST_DATABASE_URL`, skipped otherwise) |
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
`data/learning.json`, `data/snapshots/`, `kie/data/`, `models/kie/` and `.env`
are all in `.gitignore`. Keep them local; never push them to GitHub.

## Connecting from Node

Set `AI_SERVICE_URL=http://127.0.0.1:8001` in the backend's `.env`. When
deployed, the backend also sends `X-AI-Token` (its `AI_SERVICE_TOKEN`, the
same value as this service's). Node calls the following endpoints:

| Endpoint | When |
|---|---|
| `GET /llm/options` | When the upload page opens: which LLM choices are available |
| `POST /extract?llm=off\|ollama\|gemini` | On upload; store the returned `extraction_id` with the draft invoice |
| `POST /corrections` | On save, with `extraction_id` and every field's `{extracted, corrected}` |
| `POST /classify` | When the user edits an item description |

## Deploying (Google Cloud Run)

The full guide, with the backend and database, is `DEPLOYMENT.md` in the
InvoSmart repository (step 3). In short:

- **`Dockerfile`** builds the image: Python 3.14, `requirements-deploy.txt`
  (pinned versions, no training packages), only `app/`, `kie/schema.py` and
  the item classifier. The layout model is left out (`KIE_DISABLE=1`) and
  RapidOCR is used. `.dockerignore` keeps receipts, learned data, the venv and
  `.env` out of the image.
- **Cloud Run**: deploy from this repository with the Dockerfile; 2 GiB
  memory (OCR peaks at about 0.6–0.9 GB per read), 1 CPU, **maximum 1
  instance** (the learning is one record; two instances would overwrite each
  other), timeout 180 s, concurrency 2.
- **Settings**: `AI_SERVICE_TOKEN` (the same secret as the backend's),
  `AI_DATABASE_URL` (the Supabase connection string, so learning survives
  restarts), optionally `GEMINI_API_KEY` and `GEMINI_MODELS`. Never
  `LLM_DEBUG`.
- Check: `/health` answers; `/llm/options` without the token answers
  `{"detail":"Not allowed"}`.

Every push to `main` rebuilds and redeploys it.

To copy the learning out of the database as files (for retraining on your PC):

```
pip install "psycopg[binary]"          # once; only needed for this
$env:AI_DATABASE_URL="<connection string>"
python -m app.persist export learning-backup
```
