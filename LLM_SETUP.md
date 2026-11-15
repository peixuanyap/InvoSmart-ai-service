# Local LLM fallback (Ollama + Llama 3.2)

The AI service can ask a local language model for fields that the rules, the
supplier memory, the learned templates and the layout model all missed. It is
**off by default**. The code is `app/llm.py`; the tests are `tests/test_llm.py`.

## What it does, and what it may not do

- **Runs locally.** It runs on the same machine as the AI service (your PC
  while developing, the InvoSmart server once deployed). Invoice data is
  never sent to an outside AI company, and there is no per-request fee.
- **Only fills gaps.** A field the rules left empty is filled at confidence
  70 with source `llm`, which is below the review line, so the user always
  checks it.
- **Confirms.** When the LLM agrees with the rules, the confidence goes up
  by 5.
- **Never overwrites.** A value the rules read stays. If the LLM disagrees,
  its value is added as a candidate.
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
