# LLM step (Ollama on your PC, or Gemini)

The AI service can ask a local language model for fields that the rules, the
supplier memory, the learned templates and the layout model all missed. It is
**off by default**. The code is `app/llm.py`; the tests are `tests/test_llm.py`.

## What it does, and what it may not do

- **Runs locally with Ollama** (your PC, or a server that can hold a model): invoice
  data stays on that machine. **Gemini** sends it to Google (see the Gemini section).
- **Fills gaps.** A field the rules left empty is filled at 80 when the value is
  printed beside a label for that field, 70 when it is not (source `llm`).
- **Confirms.** When the LLM agrees with the rules, the confidence goes up by 5,
  and to at least 80 when a label backs it.
- **Weighs disagreements by evidence**, not by the rules' own score (the LLM's
  value has already been proven printed on the page):

  | Situation | Kept | Confidence |
  |---|---|---|
  | The rules' value was **taught by you** (supplier memory, a learned layout) | rules | unchanged |
  | The rules' value **cannot be the field** (an email or a label word as a name) | LLM | 80 labelled / 72 |
  | Only the LLM's value is **printed beside its label** ("Bill to", "Ref Code") | LLM | 78 if the rules were unsure, else 72 |
  | Only the rules' value is beside its label | rules | unchanged |
  | Both labelled, or neither | rules | at most 74 |

  Every real disagreement ends below the review line (75), so the user is asked to
  check it; the other reading stays a choice in the review.
- **Checks shape.** A value that cannot be its field is never used: an email,
  website or phone number as a name, a label ("Invoice No") as a name, letters as a
  phone number, a malformed TIN. A rules value like that is flagged (35) even with
  the LLM off (`llm.misfits`).
- **Never invents.** Every value must be printed on the receipt, or it is
  rejected and listed in `llm.rejected`.
- **Never decides money.** Amounts must pass the arithmetic checks. A
  different total that *is* printed becomes the failed check
  `llm_agrees_total_payable`, and the receipt goes to review.
- **Fallback only.** By default it runs only when a key field is missing,
  unsure or a check failed. A clean receipt does not wait for it.

## Install (Windows, once)

1. Download and install Ollama from https://ollama.com/download. It runs in
   the background.
2. Download the model (about 2 GB):

   ```
   ollama pull llama3.2
   ```

3. Check that it works:

   ```
   ollama run llama3.2 "Say hello"
   ```

Ollama is MIT-licensed. Llama 3.2 is under the Llama 3.2 Community License,
which is free for commercial use; show "Built with Llama" in the app or the
report.

## Switch it on

PowerShell, in the `ai-service` folder:

```
$env:LLM_ENABLED="1"
uvicorn app.main:app --reload --port 8001
```

Then open http://127.0.0.1:8001/health. The response should show:

```
"llm": {"reachable": true, "model": "llama3.2", "model_downloaded": true, "enabled": true}
```

| Variable | Default | Meaning |
|---|---|---|
| `LLM_ENABLED` | off | `1` to use the LLM |
| `LLM_MODEL` | `llama3.2` | Any Ollama model, e.g. `llama3.2:1b` (faster, weaker) |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama runs (another machine on the network is fine) |
| `LLM_TIMEOUT` | `90` | Seconds per receipt |
| `LLM_MODE` | `fallback` | `always` asks the LLM on every receipt (slower; useful to compare) |

## What `/extract` returns

```
"llm": {"used": true, "model": "llama3.2", "ms": 8400,
        "filled": ["invoice_number"], "agree": ["supplier_name", "total_payable"],
        "disagree": [], "rejected": [{"field": "tin", "value": "C99999999090",
                                      "why": "not printed on the page"}]}
```

- `"used": false, "skipped": …`: every key field was already read
  confidently.
- `"used": false, "error": "Ollama not reachable…"`: Ollama is not running.
  Extraction carries on without it.

## Measuring it for the report

```
python -m evaluate.evaluate_fields                                # rules only (LLM off)
$env:LLM_ENABLED="1"; $env:LLM_MODE="always"; python -m evaluate.evaluate_fields
```

Compare the field accuracy, the `ms` per receipt, and how many values were
`rejected`. That count shows how often the model invented a value and the
check caught it.

## Sending the page image (vision models)

`llama3.2` is a text model: it cannot receive a picture, so it is given the OCR
text. To let the LLM look at the page itself, use a model that can see. The
service asks Ollama what the model can do and sends the image automatically.

```
ollama pull gemma3:4b            (about 3.3 GB; or: qwen2.5vl:7b, llama3.2-vision)
```

PowerShell, before starting the server:

```
$env:LLM_ENABLED="1"
$env:LLM_MODEL="gemma3:4b"
$env:LLM_TIMEOUT="300"           # a vision model on CPU can take 1-3 minutes per page
uvicorn app.main:app --port 8001
```

Try it on one receipt first:

```
python debug_llm.py samples\invoicetest_v2.jpg --model gemma3:4b
python debug_llm.py samples\invoicetest_v2.jpg --model gemma3:4b --text-only     (same model, no image)
```

The script says whether it sent "the page IMAGE and the OCR text" or "the OCR
TEXT only". In the `/extract` response, `llm.image_sent` says the same.

| Setting | Meaning |
|---|---|
| `LLM_VISION=auto` (default) | send the image when Ollama reports the model has the `vision` capability |
| `LLM_VISION=1` | always send it (older Ollama versions that do not report capabilities) |
| `LLM_VISION=0` | text only, even with a vision model |
| `LLM_MAX_PAGES=3` (default) | most pages sent from a multi-page PDF, each as its own picture: the first pages and the last (the totals) |

What is sent: the cleaned page (the same picture the OCR read), resized so its
longest side is at most 1280 px, as a base64 JPEG in Ollama's `images` list.
A PDF is turned into pictures first (Ollama cannot read a PDF): a digital PDF
is rendered page by page, a scanned PDF's cleaned pages are used. Each page is
a separate picture; a tall strip of stacked pages would be unreadable once
shrunk. `llm.images_sent` in the `/extract` response says how many went.

What does not change: a value is accepted only if it is printed on the page
(found in the OCR text), and money is decided by the arithmetic. The image
helps the model choose the right printed text for each field; it cannot add
text the OCR did not find.


## Gemini instead of Ollama (for a deployed server)

The deployed ai-service (Google Cloud Run) has no room to run a model, so Ollama
cannot be deployed there. Google's Gemini API runs the model on Google's servers
instead: the ai-service only sends it the receipt over HTTPS. Everything above
still applies: it runs last, only for fields that are missing or unsure, a value
is accepted only if it is printed on the page, and money is decided by the
arithmetic.

**Privacy first.** On Google's free tier, what is sent may be used to improve
Google's products and may be read by human reviewers. Use it only with sample or
fictional invoices (the demo, the viva), never with a real company's documents:
they carry names, MyKad numbers and TINs (PDPA). With billing switched on (paid
tier), Google does not use the content to improve its products.

1. Create an API key in Google AI Studio (aistudio.google.com, "Get API key").
   Note the model names it lists for your key and their free limits.
2. Set these. Easiest on your PC: put them in this folder's `.env` (no quotes) and
   start with `uvicorn app.main:app --reload --port 8001 --env-file .env`.
   PowerShell shown below; on Cloud Run, add them under **Variables & secrets**:

```
$env:LLM_ENABLED="1"
$env:LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="<your key>"
$env:GEMINI_MODELS="gemini-3.8-flash,gemini-3.5-flash-lite"
uvicorn app.main:app --reload --port 8001
```

3. Open http://127.0.0.1:8001/health. It shows each model as `ready` or
   `resting` (with why and until when), never the key.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `gemini` to use Google's Gemini API |
| `GEMINI_API_KEY` | (none) | The key from AI Studio. Keep it out of Git and out of the code |
| `GEMINI_MODELS` | (none) | Models to try in order, comma-separated (the names AI Studio lists) |
| `LLM_SEND_IMAGE` | `1` | `0` sends the OCR text only, not the page picture |
| `GEMINI_URL` | Google's v1beta API | Only changed by the tests |

**When a model runs out.** Each model has its own free quota. The ai-service
tries the models in the order given; when one answers "out of quota" (HTTP 429)
or "busy" (503), the next one is tried, and the tired model rests so later
receipts skip it:

| Google's answer | The model rests |
|---|---|
| per-minute limit | for the delay Google gives (else 60 s) |
| daily limit | until Google's reset at midnight Pacific time (3 or 4 pm in Malaysia) |
| busy (503) | 30 s |
| model not found (404) | 6 hours (check the name in `GEMINI_MODELS`) |

A wrong or blocked key (401/403) stops at once, since another model would get the
same answer. When no model can answer, the receipt is read without the LLM, as
with `LLM_ENABLED=0`, and `llm.error` in the `/extract` response says why.

One key and one project only: using several keys or projects to get around the
free limits is against Google's terms.


## Choosing per document (the switch on the upload page)

The upload page has an **AI reading** switch: Off / Ollama / Gemini. Each upload
uses the one picked (`/extract?llm=off|ollama|gemini`); `LLM_ENABLED` and
`LLM_PROVIDER` only decide what the switch starts on.

A choice can be picked only when this server can use it, which
`GET /llm/options` reports (the backend's `GET /api/ai/llm-options`):

| Option | Can be picked when | Otherwise the page says |
|---|---|---|
| Off | always | |
| Ollama | Ollama is running and `LLM_MODEL` is downloaded | "Ollama is not running on this server" |
| Gemini | `GEMINI_API_KEY` and `GEMINI_MODELS` are set, and a model is not resting | "No Gemini API key is set" / "out of quota until …" |

So on Cloud Run (no Ollama), set only the Gemini settings: Off and Gemini are offered,
Ollama is greyed out. Picking Gemini shows a reminder that the document goes to
Google. The review step says which LLM read the document, which fields it filled
(tagged **AI**), and offers **Read again with** another choice.


## Seeing what the LLM is sent (`LLM_DEBUG=1`)

Add `LLM_DEBUG=1` to the ai-service settings (or `$env:LLM_DEBUG="1"`) and restart.
Every read then prints its LLM steps in the ai-service terminal, lines starting `[LLM]`:

```
[LLM] ── choice: gemini (from the upload page)
[LLM] asked because buyer_name is missing; client: GeminiClient
[LLM] text sent (7 OCR lines):  ...the numbered OCR lines and the list of keys asked for...
[LLM] pictures sent: 118 KB
[LLM] gemini gemini-3.8-flash: POST .../models/gemini-3.8-flash:generateContent (with JSON schema, timeout 90 s)
[LLM] gemini gemini-3.8-flash: HTTP 429 You exceeded your current quota.
[LLM] gemini gemini-3.5-flash-lite: answered
[LLM] raw answer (2140 ms): {"buyer_name": "...", ...}
[LLM] filled:   [{'field': 'buyer_name', ...}]
[LLM] rejected: [{'field': ..., 'why': 'not printed on the page'}]
[LLM] ── result: used
```

It prints invoice text, so use it on your own machine only, never on Cloud Run. The API key is
never printed (it travels in a request header). Without `LLM_DEBUG` nothing is printed.

Other ways to see whether the LLM is on:

| Where | Shows |
|---|---|
| The review step | which LLM read the document, the fields it filled (tagged **AI**), or why it was not needed |
| `GET /llm/options` | what the upload page's switch may offer now, and why an option is greyed out |
| `GET /health` | the server's DEFAULT (`LLM_ENABLED` / `LLM_PROVIDER`), and for Gemini each model's state and a `key_hint` such as `AIza…x7 (39 characters)` to spot a wrongly pasted key |

**Quotes.** Write settings without quotes in Command Prompt (`set GEMINI_MODELS=a,b`);
`set X="a,b"` keeps the quotes as part of the value. The ai-service now strips them
anyway, but `key_hint` showing a `"` means the key was pasted with quotes.

