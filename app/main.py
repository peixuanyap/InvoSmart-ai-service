"""
InvoSmart AI microservice.

    venv\Scripts\activate
    
    uvicorn app.main:app --reload --reload-dir app --port 8001
    uvicorn app.main:app --reload --port 8001
    uvicorn app.main:app --reload --port 8001 --env-file .env

Contract with the Node backend: this service is STATELESS and knows nothing
about your database, users or LHDN credentials. It takes bytes in, returns a
scored extraction out. Node owns auth, persistence and the MyInvois call.
Keep it that way — it makes the AI service independently testable, which is
what lets you produce clean evaluation numbers for Objective 3.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from .annotate import make_annotated_overlay
from .classify import get_model
from .compare_view import make_comparison_panel
from .extract import extract_all
from . import learning
from . import llm as _llm
from .memory import get_store
from .emphasis import PDF_BOLD_WEIGHT, pdf_span_is_bold
from .ocr import Line, OcrResult, Word, available_engines, group_into_lines, resolve_engine, run_ocr
from .preprocess import preprocess, preprocess_raw
from .quality import assess as assess_quality
from .readiness import assess as assess_readiness

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "10"))
# Seconds one /extract may take in total; keep it below the backend's
# AI_SERVICE_TIMEOUT_MS (120 s) so an answer always arrives in time.
EXTRACT_BUDGET_S = float(os.getenv("EXTRACT_BUDGET_S", "100"))

app = FastAPI(title="InvoSmart AI Service", version="2.0")


# ── Only the InvoSmart backend may call this service ───────────────────────
# Deployed (Cloud Run) the service has a public address. With AI_SERVICE_TOKEN
# set, every request must carry the same value in the X-AI-Token header (the
# backend sends it); only /health stays open, for the platform's checks.
# Unset (your PC): nothing is checked, as before.
_OPEN_PATHS = {"/health"}


@app.middleware("http")
async def _require_token(request, call_next):
    import hmac
    token = os.getenv("AI_SERVICE_TOKEN", "").strip()
    if token and request.url.path not in _OPEN_PATHS and request.method != "OPTIONS":
        given = request.headers.get("x-ai-token", "")
        if not hmac.compare_digest(given.encode(), token.encode()):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Not allowed"}, status_code=401)
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:4200"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp", "application/pdf"}


@app.get("/health")
def health() -> dict:
    m = get_model()
    from . import llm
    return {"status": "ok", "classifier_loaded": m.is_loaded, "codes": len(m.codes),
            "ocr_engines": available_engines(), "ocr_default": resolve_engine(),
            # LLM fallback: off unless LLM_ENABLED=1; when on, the chosen provider's
            # state (Ollama: running / model downloaded; Gemini: each model ready or resting).
            # The SERVER's default; each upload may still pick another (GET /llm/options).
            "llm": llm.default_client().status() | {"enabled": True, "provider": llm.provider()}
                   if llm.default_client() is not None else {"enabled": False}}


@app.get("/llm/options")
def llm_options() -> dict:
    """Which LLMs the upload page may offer, and why one cannot be picked."""
    return _llm.options()


@app.post("/debug/compare")
async def debug_compare(file: UploadFile = File(...)) -> Response:
    """
    Returns a PNG image directly (not JSON) — original vs preprocessed,
    side by side. Open http://127.0.0.1:8001/debug/view in a browser for a
    drag-and-drop page that calls this automatically; this raw endpoint is
    for calling directly (curl, Postman, or Swagger's /docs "try it out",
    which renders image/png responses inline).
    """
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 10 MB")
    try:
        png_bytes = await run_in_threadpool(make_comparison_panel, raw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(content=png_bytes, media_type="image/png")


@app.post("/quality")
async def quality_check(file: UploadFile = File(...)) -> dict:
    """
    Score an image WITHOUT reading it — blur, exposure, contrast, resolution.

    Costs a few milliseconds against ~30 s for a full extraction, so the
    front end can call it the moment a photo is chosen and ask for a better
    one while the user still has the receipt in front of them.
    """
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 10 MB")
    if file.content_type == "application/pdf":
        return {"label": "not_applicable", "usable": True, "warnings": [], "advice": []}
    try:
        return (await run_in_threadpool(assess_quality, raw)).dict()
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/debug/annotate")
async def debug_annotate(file: UploadFile = File(...), engine: str | None = None) -> Response:
    """
    Returns a PNG: the preprocessed page with every extracted value boxed and
    labelled, line items banded, and a legend. Runs the same path as /extract,
    so the picture cannot disagree with the JSON.
    """
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 10 MB")
    eng = resolve_engine(engine)
    try:
        png_bytes = await run_in_threadpool(
            make_annotated_overlay, raw, profile="tesseract" if eng == "tesseract" else "rapid", engine=eng)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(content=png_bytes, media_type="image/png")


@app.get("/debug/view", response_class=HTMLResponse)
def debug_view() -> str:
    """
    A drag-and-drop page with zero dependencies (no Node, no Angular) —
    just this FastAPI service. Open http://127.0.0.1:8001/debug/view,
    drop any receipt image, see the before/after comparison instantly.
    """
    return """
<!DOCTYPE html>
<html>
<head>
  <title>InvoSmart — preprocessing comparison</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem; background: #f5f5f5; }
    h1 { font-size: 1.3rem; }
    #drop {
      border: 3px dashed #999; border-radius: 12px; padding: 3rem;
      text-align: center; color: #666; background: white; cursor: pointer;
      transition: border-color 0.2s;
    }
    #drop.hover { border-color: #4a7fff; color: #4a7fff; }
    #result { margin-top: 1.5rem; }
    #result img { max-width: 100%; border: 1px solid #ddd; border-radius: 8px; }
    #status { margin-top: 0.75rem; color: #666; font-size: 0.9rem; }
    input[type=file] { display: none; }
    #tabs { margin-bottom: 1rem; }
    .tab {
      font: inherit; padding: 0.5rem 0.9rem; margin-right: 0.4rem; cursor: pointer;
      border: 1px solid #ccc; background: #fff; border-radius: 8px; color: #333;
    }
    .tab.active { background: #1f4e79; border-color: #1f4e79; color: #fff; }
    pre { background: #fff; border: 1px solid #ddd; border-radius: 8px;
          padding: 1rem; overflow-x: auto; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>InvoSmart — what the OCR engine actually sees</h1>
  <div id="tabs">
    <button class="tab active" data-mode="compare">Before / after preprocessing</button>
    <button class="tab" data-mode="annotate">Where each value came from</button>
    <button class="tab" data-mode="quality">Photo quality only</button>
  </div>
  <div id="drop">
    Drop a receipt image here, or click to choose a file
    <input type="file" id="fileInput" accept="image/*">
  </div>
  <div id="status"></div>
  <div id="result"></div>

  <script>
    const drop = document.getElementById('drop');
    const fileInput = document.getElementById('fileInput');
    const status = document.getElementById('status');
    const result = document.getElementById('result');
    let mode = 'compare';
    let lastFile = null;

    document.querySelectorAll('.tab').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        mode = btn.dataset.mode;
        if (lastFile) handleFile(lastFile);
      });
    });

    drop.addEventListener('click', () => fileInput.click());
    drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('hover'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('hover'));
    drop.addEventListener('drop', e => {
      e.preventDefault();
      drop.classList.remove('hover');
      if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) handleFile(fileInput.files[0]);
    });

    const ENDPOINTS = {
      compare:  '/debug/compare',
      annotate: '/debug/annotate',
      quality:  '/quality'
    };

    async function handleFile(file) {
      lastFile = file;
      status.textContent = (mode === 'quality' ? 'Checking ' : 'Processing ') + file.name + '...';
      result.innerHTML = '';
      const form = new FormData();
      form.append('file', file);
      try {
        const res = await fetch(ENDPOINTS[mode], { method: 'POST', body: form });
        if (!res.ok) {
          const text = await res.text();
          status.textContent = 'Error: ' + res.status + ' ' + text;
          return;
        }
        if (mode === 'quality') {
          const data = await res.json();
          result.innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
        } else {
          const blob = await res.blob();
          result.innerHTML = '<img src="' + URL.createObjectURL(blob) + '">';
        }
        status.textContent = 'Done — ' + file.name;
      } catch (err) {
        status.textContent = 'Error: ' + err;
      }
    }
  </script>
</body>
</html>
"""


@app.post("/extract")
async def extract(file: UploadFile = File(...), classify: bool = True,
                  engine: str | None = None, force: bool = False, page: bool = False,
                  llm: str | None = None) -> dict:
    """
    engine: "rapid" (default when installed), "tesseract", or "auto".
    llm:    "off", "ollama" or "gemini": the LLM for this read (the switch on
            the upload page). Left out: the server's default (LLM_ENABLED).
    force:  run the pipeline even on an image the quality gate rejected.
    page:   also return the page for a review screen: the cleaned page image,
            every word with its box (the ids /corrections refers to), and which
            words each value was read from.
    """
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 10 MB")
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Unsupported type {file.content_type}")
    if llm is not None and llm not in _llm.CHOICES:
        raise HTTPException(400, f"llm must be one of {', '.join(_llm.CHOICES)}")
    # Reading a receipt takes seconds of CPU. Done here, on the event loop, it
    # would hold up every other request until it finished (a quality check sent
    # alongside would time out), so it runs on a worker thread.
    return await run_in_threadpool(_extract_then_forget_choice, raw, file.content_type, classify,
                                   engine, force, page, llm)


def _extract_then_forget_choice(*args) -> dict:
    """The worker thread is reused for other requests (/health, /classify ...):
    the choice made for this read must not still be set when they run."""
    try:
        return _extract_sync(*args)
    finally:
        _llm.set_choice(None)


def _extract_sync(raw: bytes, content_type: str, classify: bool, engine: str | None,
                  force: bool, page: bool, llm: str | None = None) -> dict:
    t0 = time.perf_counter()
    # This read's LLM, set on this worker thread on EVERY request (None = the
    # server's default), so a previous request's choice never carries over.
    _llm.set_choice(llm)
    # The backend waits AI_SERVICE_TIMEOUT_MS (120 s by default). The LLM step
    # gets only what is left of EXTRACT_BUDGET_S, so a slow model can never
    # turn a finished read into a timeout: past the budget it is skipped.
    _llm.set_deadline(t0 + EXTRACT_BUDGET_S)

    # Judge the photograph before spending 30 s reading it.  A blurred photo
    # produces missing fields that look exactly like fields the receipt never
    # printed, and the user cannot tell the two apart — so say so up front,
    # while they still have the receipt in their hand.
    quality = None
    if content_type != "application/pdf":
        try:
            quality = assess_quality(raw).dict()
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not quality["usable"] and not force:
            return {
                "source": "quality_gate",
                "accepted": False,
                "quality": quality,
                "readiness": {"score": 0, "verdict": "needs_review",
                              "headline": "Please take another photo",
                              "reasons": quality["warnings"], "fix_first": []},
                "timings_ms": {"total": round((time.perf_counter() - t0) * 1000)},
            }

    eng = resolve_engine(engine)
    if content_type == "application/pdf":
        text_result = _try_pdf_words(raw)
        if text_result:
            # A digitally generated PDF already contains perfect text. Running
            # OCR on it would only introduce errors. Always check first.
            return _finalise_from_pdf_words(text_result, classify, t0, source="pdf_text_layer",
                                            page_raw=raw if page else None, pdf_raw=raw)
        pages = _pdf_pages_to_png(raw)
        # Scanned multi-page PDF: OCR every page and stack them vertically so
        # the item table / totals logic sees one long receipt.
        t_pre = time.perf_counter()
        parts, diags, images = [], [], []
        for png in pages:
            image, diag = preprocess(png, profile="tesseract" if eng == "tesseract" else "rapid")
            parts.append(run_ocr(image, engine=eng))
            diags.append(diag)
            images.append(image)
        ocr = _stack_pages(parts)
        image = _stack_images(images, gap=50) if page else None
        ocr.image = images                    # for a vision LLM: each page its own picture (llm.pick_pages)
        diag = {"pages": len(pages), "per_page": diags}
        t_ocr = time.perf_counter()
    else:
        image, diag = preprocess(raw, profile="tesseract" if eng == "tesseract" else "rapid")
        t_pre = time.perf_counter()
        ocr = run_ocr(image, engine=eng)
        ocr.image = image                     # for a vision LLM (llm.py); unused otherwise
        t_ocr = time.perf_counter()

    payload = extract_all(ocr, keep_snapshot=True)
    if classify:
        _attach_classification(payload)

    return {
        "source": "ocr",
        "accepted": True,
        "engine": ocr.engine,
        "quality": quality,
        "preprocessing": diag,
        "ocr": {
            "mean_confidence": round(ocr.mean_conf, 2),
            "word_count": len(ocr.words),
            "line_count": len(ocr.lines),
            "raw_text": ocr.raw_text,
        },
        **_payload_body(payload, page_image=image if page else None, with_page=page),
        "timings_ms": {
            "preprocess": round((t_pre - t0) * 1000),
            "ocr": round((t_ocr - t_pre) * 1000),
            "total": round((time.perf_counter() - t0) * 1000),
        },
        "needs_review": _needs_review(payload),
        "readiness": assess_readiness(payload, quality).dict(),
    }


def _image_data_url(img, max_width: int = 1600) -> tuple[str, float]:
    """(JPEG data URL, scale from page coordinates to image pixels)."""
    import base64

    import cv2
    h, w = img.shape[:2]
    scale = 1.0
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), scale


def _stack_images(images: list, gap: int):
    """Pages one under another, as _stack_pages lays out their words."""
    import numpy as np
    width = max(i.shape[1] for i in images)
    rows = []
    for k, img in enumerate(images):
        if img.ndim == 2:
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        pad = np.full((img.shape[0], width - img.shape[1], 3), 255, np.uint8)
        rows.append(np.hstack([img, pad]) if pad.shape[1] else img)
        if k + 1 < len(images):
            rows.append(np.full((gap, width, 3), 255, np.uint8))
    return np.vstack(rows)


def _payload_body(payload: dict, page_image=None, page_scale: float = 1.0, with_page: bool = False) -> dict:
    page = None
    if with_page:
        page = dict(payload.get("page") or {})
        if page_image is not None:
            page["image"], s = _image_data_url(page_image)
            page["image_scale"] = round(page_scale * s, 6)      # multiply a word box by this to get pixels
        page["field_words"] = payload.get("field_words") or {}
        page["item_words"] = payload.get("item_words") or []
    return {
        "fields": payload["fields"],
        "items": payload["items"],
        "summary": payload["summary"],
        "checks": payload["checks"],
        "context": payload["context"],
        "kie": payload.get("kie", {"used": False}),
        "emphasis": payload.get("emphasis", {}),
        "llm": payload.get("llm", {"used": False}),
        "unparsed_items": payload.get("unparsed_items", []),
        # Send this back in POST /corrections so the layout is learned.
        "extraction_id": payload.get("extraction_id"),
        "learning": payload.get("learning", {}),
        # supplier / buyer / shipping address split into LHDN's parts (address.py)
        "addresses": payload.get("addresses", {}),
        # LHDN document type the context suggests (e.g. 004 consolidated), or
        # null for an ordinary invoice: {"code", "description", "reason"}.
        "document_code_hint": payload.get("document_code_hint"),
        **({"page": page} if page is not None else {}),
    }


@app.post("/classify")
def classify_line(payload: dict) -> dict:
    """
    Called when a user edits an item description and wants a fresh suggestion.
    Body: {"description": "...", "supplier_name": "...", "context": {...}}
    """
    payload = payload or {}
    return get_model().predict(payload.get("description", ""), payload.get("supplier_name"),
                               payload.get("context"))


@app.post("/classify/batch")
def classify_batch(payload: dict) -> dict:
    """
    Codes for all the item lines of one document, with the local LLM as a
    tie-breaker for the lines the classifier was unsure about (code_llm.py).
    Called after the review step, so it never slows down reading the receipt.
    Body: {"items": [{"description": "..."}], "supplier_name": "...",
           "context": {...}, "use_llm": true}
    Returns {"items": [prediction, ...] in the same order, "llm": {...report}}.
    """
    from .code_llm import classify_batch as _batch
    payload = payload or {}
    items = payload.get("items")
    if not isinstance(items, list):
        raise HTTPException(400, "items must be a list")
    return _batch(get_model(), items, payload.get("supplier_name"), payload.get("context"),
                  use_llm=payload.get("use_llm", True) is not False)


@app.post("/similar")
def similar(payload: dict) -> dict:
    """
    Ranks candidate texts by similarity to a query (similar.py), for the
    backend's suggestions: past line items for a typed description
    (kind "item"), or saved clients for a name read off a receipt (kind
    "name"). Stateless: the candidates come from the backend and are not kept.
    Body: {"query": "...", "candidates": ["...", ...], "kind": "item"|"name", "top_k": 8}
    Returns {"matches": [{"index", "score"}], "method": "..."}.
    """
    from .similar import rank
    payload = payload or {}
    cands = payload.get("candidates")
    if not isinstance(cands, list):
        raise HTTPException(400, "candidates must be a list")
    kind = payload.get("kind") if payload.get("kind") in ("item", "name") else "item"
    return rank(str(payload.get("query") or ""), cands, kind, int(payload.get("top_k") or 8))


@app.post("/explain")
def explain(payload: dict) -> dict:
    """
    Plain-language explanations of LHDN rejection reasons the backend's own
    table does not cover (explain.py). Only the error text and field path are
    sent, never the invoice.
    Body: {"errors": [{"id": 0, "text": "...", "path": "document.Invoice..."}],
           "document_type": "01"}
    Returns {"items": [{"id", "title", "what", "fix": [...]}], "llm": {...report}}.
    """
    from .explain import explain_errors
    payload = payload or {}
    errors = payload.get("errors")
    if not isinstance(errors, list):
        raise HTTPException(400, "errors must be a list")
    return explain_errors(errors, payload.get("document_type"))


# ── Learning from corrections ────────────────────────────────────────────────
@app.post("/corrections")
def corrections(payload: dict) -> dict:
    """
    Called by the Node backend when a user SAVES an invoice whose extracted
    values were edited (or confirmed).  Body:
    {
      "document_id": "inv_123",                   optional
      "supplier_name": "Caring Pharmacy Sdn Bhd", confirmed supplier name
      "fields": {"tin": {"extracted": null, "corrected": "C1234567890"}, ...},
      "items":  [{"description": "TIDACT GEL 20G", "corrected_description": null,
                  "extracted_code": "022", "corrected_code": "022"}, ...]
    }
    Effects (immediate, no retrain needed): the code is remembered for that
    description (+supplier), the supplier profile learns TIN / registration /
    SST / phone, and the correction is logged for the next retrain.
    """
    if not isinstance(payload, dict):
        raise HTTPException(400, "JSON object expected")
    result = get_store().record(payload)
    # Layout learning: needs the extraction_id /extract returned. Every field's
    # FINAL value counts — corrected, or confirmed unchanged.
    learned = {"labels": [], "fields": []}
    snap = learning.load_snapshot(payload.get("extraction_id"))
    if snap is not None:
        final, marks = {}, {}
        for key, v in (payload.get("fields") or {}).items():
            if isinstance(v, dict):
                changed = v.get("corrected") not in (None, "")
                final[key] = v.get("corrected") if changed else v.get("extracted")
                # The words the user pointed at. A value confirmed unchanged
                # without pointing keeps the words it was read from.
                if isinstance(v.get("words"), list) and v["words"]:
                    marks[key] = v["words"]
                elif not changed and (snap.get("field_words") or {}).get(key):
                    marks[key] = snap["field_words"][key]
            else:
                final[key] = v
        item_marks = [it.get("words") for it in (payload.get("items") or [])
                      if isinstance(it, dict) and isinstance(it.get("words"), dict)]
        learned = learning.learn(snap, final, payload.get("supplier_name"), marks, item_marks)
    return {"status": "ok", **result, "layout_learned": learned,
            "layout_learning": "ok" if snap is not None else "skipped: no or expired extraction_id",
            "stats": {**get_store().stats(), **learning.stats()}}


@app.get("/corrections/export")
def corrections_export() -> Response:
    """CSV of every corrected/confirmed line (description, code, supplier, group)
    — drop it in train/data/real_lines.csv or call POST /retrain."""
    return Response(content=get_store().export_real_lines(), media_type="text/csv")


@app.get("/learning/stats")
def learning_stats() -> dict:
    return {**get_store().stats(), **learning.stats()}


@app.get("/learning/labels")
def learning_labels() -> dict:
    """What has been learned: global bill labels (and which are active), and each supplier's template."""
    return learning.list_labels()


@app.post("/learning/forget")
def learning_forget(payload: dict) -> dict:
    """Undo a learned bill label everywhere. Body: {"label": "Amount Settled"}."""
    label = (payload or {}).get("label")
    if not label:
        raise HTTPException(400, "label required")
    return {"removed": learning.forget_label(label)}


@app.post("/learning/forget-template")
def learning_forget_template(payload: dict) -> dict:
    """Undo a whole learned layout. Body: {"key": "reg:201901000001"} — any key
    listed by GET /learning/labels (reg:…, sst:…, tin:…, name:…, layout:…)."""
    key = (payload or {}).get("key")
    if not key:
        raise HTTPException(400, "key required")
    return {"removed": learning.forget_template(key)}


@app.get("/debug/review", response_class=HTMLResponse)
def debug_review() -> str:
    """
    Review and correct a receipt by pointing at it — the click-to-correct
    screen, served by this service alone (no Node, no Angular) so the
    learning can be tried and demonstrated: upload, fix a value by clicking
    the words it is printed in, save, then upload the next receipt with the
    same layout and watch it come out right.
    """
    return (Path(__file__).resolve().parent / "static" / "review.html").read_text(encoding="utf-8")


_retrain_state = {"running": False, "last_result": None, "last_error": None, "finished_at": None}


def _retrain_job() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        real = os.path.join(root, "train", "data", "real_lines.csv")
        os.makedirs(os.path.dirname(real), exist_ok=True)
        with open(real, "w", encoding="utf-8", newline="") as f:
            f.write(get_store().export_real_lines())
        out = subprocess.run([sys.executable, "-m", "train.train_classifier"], cwd=root,
                             capture_output=True, text=True, timeout=1800)
        _retrain_state["last_result"] = out.stdout[-4000:]
        _retrain_state["last_error"] = out.stderr[-2000:] if out.returncode else None
        if out.returncode == 0:
            get_model()._load()          # hot-swap the new model
    except Exception as e:               # pragma: no cover
        _retrain_state["last_error"] = str(e)
    finally:
        _retrain_state["running"] = False
        _retrain_state["finished_at"] = time.time()


@app.post("/retrain")
def retrain() -> dict:
    """Export corrections -> real_lines.csv, retrain the classifier in the
    background, hot-reload it when done.  Poll GET /retrain/status."""
    if _retrain_state["running"]:
        return {"status": "already_running"}
    _retrain_state.update({"running": True, "last_error": None})
    threading.Thread(target=_retrain_job, daemon=True).start()
    return {"status": "started"}


@app.get("/retrain/status")
def retrain_status() -> dict:
    return _retrain_state


def _attach_classification(payload: dict) -> None:
    model = get_model()
    supplier = (payload["fields"].get("supplier_name") or {}).get("value")
    ctx = payload.get("context", {})
    for item in payload["items"]:
        pred = model.predict(item["description"], supplier_name=supplier, context=ctx)
        item["classification_code"] = pred["code"]
        item["classification_confidence"] = pred["confidence"]
        item["classification_alternatives"] = pred["alternatives"]
        item["classification_source"] = pred["source"]
        item["classification_reason"] = pred["reason"]
    hint = model.document_code_hint(ctx)
    if hint:
        payload["document_code_hint"] = hint


def _needs_review(payload: dict) -> list[str]:
    """
    Anything under 75 goes to the user with a warning badge.
    Never auto-submit a low-confidence field to LHDN — a rejected document
    costs the SME more time than the typing you saved them.
    """
    flags = []
    optional = {"buyer_name", "buyer_phone", "supplier_address", "buyer_address", "shipping_name",
                "shipping_address", "registration_no", "sst", "tin", "supplier_phone", "discount_amount",
                "charge_amount", "tax_rate", "issue_time"}
    for key, f in payload["fields"].items():
        if key in optional and f["value"] is None:
            continue
        if f["value"] is None or f["confidence"] < 75:
            flags.append(key)
    for item in payload["items"]:
        if item["confidence"] < 75 or item.get("classification_confidence", 0) < 60:
            flags.append(f"item_{item['line_number']}")
    for c in payload.get("checks", []):
        if not c["ok"]:
            flags.append(f"check:{c['name']}")
    if payload.get("unparsed_items"):
        flags.append("unparsed_items")
    return flags


def _try_pdf_words(raw: bytes) -> list[dict] | None:
    """
    Extract words with REAL bounding boxes and font sizes via PyMuPDF.

    We use PyMuPDF here, not pdfplumber, for one specific reason found by
    testing against a real Stripe-generated invoice: some embedded/subset
    fonts (this document uses "Inter") have a broken ToUnicode CMap for
    certain glyphs — commonly the hyphen. pdfplumber returns those glyphs as
    a null character ("\\x00"), which silently corrupts values like an
    invoice number ("NRQESL4F\\x000006" instead of "NRQESL4F-0006") or a date
    range ("Sep 1\\x00Oct 1" instead of "Sep 1–Oct 1"). PyMuPDF decodes the
    same glyphs correctly. If you ever see a stray \\x00 in extracted PDF
    text, this is almost always the cause — a font mapping issue, not a bug
    in the regex reading it.

    Real font sizes also matter for extraction, not just correctness: the
    supplier-name heuristic in extract.py is "tallest text in the top of the
    page", and that heuristic can only work at all if the sizes are real.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None

    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception:
        return None

    spans = []
    y_off = 0.0
    for pno in range(min(len(doc), MAX_PDF_PAGES)):
        page = doc[pno]
        try:
            d = page.get_text("dict")
        except Exception:
            continue
        for block in d.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if not text.strip():
                        continue
                    x0, y0, x1, y1 = span["bbox"]
                    spans.append({
                        "text": text, "size": span.get("size", 10.0), "bold": pdf_span_is_bold(span),
                        "x0": x0, "y0": y0 + y_off, "x1": x1, "y1": y1 + y_off,
                    })
        y_off += page.rect.height + 20

    return spans if len(spans) > 5 else None


def _pdf_pages_to_png(raw: bytes) -> list[bytes]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise HTTPException(400, "Scanned PDF support requires PyMuPDF")
    doc = fitz.open(stream=raw, filetype="pdf")
    return [doc[i].get_pixmap(dpi=300).tobytes("png") for i in range(min(len(doc), MAX_PDF_PAGES))]


def _stack_pages(parts: list[OcrResult]) -> OcrResult:
    """Concatenate per-page OCR results into one page by offsetting y."""
    words: list[Word] = []
    y_off, width = 0, 0
    for r in parts:
        for w in r.words:
            words.append(Word(w.text, w.conf, w.x, w.y + y_off, w.w, w.h, w.frag, w.weight))
        y_off += (r.page_height or 0) + 50
        width = max(width, r.page_width)
    lines = group_into_lines(words)
    conf = sum(w.conf for w in words) / len(words) if words else 0.0
    return OcrResult(words=words, lines=lines, mean_conf=conf, raw_text="\n".join(l.text for l in lines),
                     engine=parts[0].engine if parts else "unknown", page_width=width, page_height=y_off,
                     weight_source="image_stroke" if parts and all(r.weight_source == "image_stroke" for r in parts)
                     else "none")


def _render_pdf_pages(raw: bytes, zoom: float = 2.0) -> list:
    """Each PDF page as its own picture (BGR array), at `zoom` pixels per point."""
    import fitz  # PyMuPDF
    import numpy as np
    doc = fitz.open(stream=raw, filetype="pdf")
    imgs = []
    for pno in range(min(len(doc), MAX_PDF_PAGES)):
        pix = doc[pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        imgs.append(arr[:, :, ::-1].copy() if pix.n >= 3 else arr)
    return imgs


def _render_pdf(raw: bytes, zoom: float = 2.0):
    """The PDF's pages as ONE image for the review page, laid out as
    _try_pdf_words lays out their words (20 pt between pages). The LLM gets the
    pages separately (_render_pdf_pages)."""
    return _stack_images(_render_pdf_pages(raw, zoom), gap=int(20 * zoom))


def _finalise_from_pdf_words(spans: list[dict], classify: bool, t0: float, source: str,
                             page_raw: bytes | None = None, pdf_raw: bytes | None = None) -> dict:
    """
    Build real Word/Line objects from PyMuPDF spans — same data structures
    the OCR path uses, so every downstream rule (anchors, position heuristics,
    reconciliation) runs unmodified. The only difference from the OCR path is
    where the words came from.
    """
    words: list[Word] = []
    for s in spans:
        # A PDF "span" is often several words glued together ("Invoice number").
        # Split on whitespace and distribute the span's width proportionally
        # by character count, so each resulting Word still has a sane bbox.
        tokens = s["text"].split()
        if not tokens:
            continue
        total_chars = sum(len(t) for t in tokens) or 1
        width = s["x1"] - s["x0"]
        cursor = s["x0"]
        for tok in tokens:
            w_frac = width * (len(tok) / total_chars)
            words.append(Word(
                text=tok, conf=99.0,
                x=int(cursor), y=int(s["y0"]),
                w=max(int(w_frac), 1), h=int(max(s["y1"] - s["y0"], 1)),
                # The font says whether it is bold: exact, unlike a photo.
                weight=PDF_BOLD_WEIGHT if s.get("bold") else 1.0,
            ))
            cursor += w_frac

    lines = group_into_lines(words)
    raw_text = "\n".join(l.text for l in lines)
    pw = int(max((w.right for w in words), default=0)) + 10
    ph = int(max((w.bottom for w in words), default=0)) + 10
    ocr = OcrResult(words=words, lines=lines, mean_conf=99.0, raw_text=raw_text,
                    engine="pdf_text_layer", page_width=pw, page_height=ph, weight_source="pdf_font")
    if pdf_raw and _llm.wants_image():        # a vision LLM is on: give it the rendered pages
        try:
            ocr.image = _render_pdf_pages(pdf_raw, zoom=1.5)
        except Exception:
            pass

    payload = extract_all(ocr, keep_snapshot=True)
    if classify:
        _attach_classification(payload)
    return {
        "source": source,
        "accepted": True,
        "engine": "pdf_text_layer",
        # A digital PDF has no photograph to judge, so there is no quality
        # report — not a missing one, an inapplicable one.
        "quality": None,
        "preprocessing": {"skipped": "PDF text layer read via PyMuPDF (real geometry, not OCR)"},
        "ocr": {"mean_confidence": 99.0, "word_count": len(words),
                "line_count": len(lines), "raw_text": raw_text},
        **_payload_body(payload, page_image=_render_pdf(page_raw) if page_raw else None, page_scale=2.0,
                        with_page=page_raw is not None),
        "timings_ms": {"total": round((time.perf_counter() - t0) * 1000)},
        "needs_review": _needs_review(payload),
        "readiness": assess_readiness(payload, None).dict(),
    }