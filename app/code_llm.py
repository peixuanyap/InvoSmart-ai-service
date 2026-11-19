"""
LLM tie-breaker for LHDN classification codes.

The classifier (classify.py) decides first: memory of the user's own choices,
keyword rules and supplier context are certain and are never second-guessed.
Only when the decision came from the small TF-IDF model — and it picked a
special code, or the Others gate fired, or it is unsure of 022 — is the
local LLM asked.

Why it can never put an invented code on an invoice:
  1. It is given a SHORT LIST per item: the model's top codes plus 022 Others,
     each with its LHDN description. The answer must be one of those codes;
     anything else is ignored and the classifier's answer stands.
  2. All unsure items of a document go in ONE call, text only, temperature 0,
     JSON in a fixed schema.
  3. It runs after the review step (POST /classify/batch), not inside
     /extract, so it never slows down or times out reading a receipt.
  4. Its confidence is not the LLM's (Ollama reports none): agreeing with the
     model's own best code raises it; overriding the model is shown at 75,
     the "check" level, so the user looks at it.

Settings:
    LLM_ENABLED          the same switch as the receipt-reading LLM (llm.py)
    CODE_LLM_BELOW       model confidence below which the LLM is asked (default 80)
    CODE_LLM_TIMEOUT     seconds for the one call per document (default 60)
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error

from . import llm as _llm
from .lexicon import SCENARIO_CODES, normalise, supplier_prior

log = logging.getLogger("invosmart.code_llm")

ASK_BELOW = float(os.getenv("CODE_LLM_BELOW", "80"))
TIMEOUT = float(os.getenv("CODE_LLM_TIMEOUT", "60"))
MAX_CANDIDATES = 6
MAX_ITEMS = 40
AGREE_CONF_MIN = 85.0      # LLM confirms the model's own best code
OVERRIDE_CONF = 75.0       # LLM picks another code from the list: shown as "check"

SYSTEM_PROMPT = (
    "You choose the LHDN (Malaysia) e-Invoice classification code for invoice line items. "
    "Most ordinary goods and services are 022 'Others'. Choose a special code ONLY when the item "
    "clearly IS that category (for example a laptop is 'Computer, smartphone or tablet', but a laptop "
    "bag or phone case is not; a kindergarten fee is 'Child care centres and kindergartens fees'). "
    "Item descriptions can be abbreviated, in English or Malay, and may contain OCR mistakes. "
    "For each item, pick exactly one code FROM ITS OWN LIST and give a short reason (under 15 words). "
    "If unsure, choose 022."
)


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "code": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["id", "code", "reason"],
                },
            }
        },
        "required": ["items"],
    }


def needs_llm(pred: dict) -> bool:
    """
    Ask the LLM only where the small model decided:
      - the Others gate fired (the model leaned to a special code, unsure);
      - the model chose a SPECIAL code: a wrong one marks the line for a tax
        treatment it does not have, and an unseen word ("Prototype" -> 031
        Research and development) can look confident to a TF-IDF model;
      - the model chose 022 Others, but below CODE_LLM_BELOW.
    Memory, keyword rules and supplier context are never second-guessed.
    """
    src = pred.get("source")
    if src in ("memory", "rule", "context"):
        return False
    if src == "gate":
        return True
    if str(pred.get("code")) != "022":
        return True
    return float(pred.get("confidence") or 0) < ASK_BELOW


def candidates(model, description: str, supplier: str | None, pred: dict) -> list[str]:
    """The short list: the classifier's answer, its alternatives, the model's top codes, and 022."""
    out: list[str] = []

    def add(c):
        c = str(c or "").zfill(3)
        if c and c not in out and c not in SCENARIO_CODES and c in model.codes:
            out.append(c)

    add(pred.get("code"))
    for a in pred.get("alternatives") or []:
        add(a.get("code"))
    ranked = model._model_ranked(normalise(description), supplier_prior(supplier)) or []
    for c, _ in ranked:
        if len(out) >= MAX_CANDIDATES - 1:
            break
        add(c)
    add("022")
    return out[:MAX_CANDIDATES]


def build_prompt(asks: list[dict], codes: dict[str, str]) -> str:
    blocks = []
    for a in asks:
        lst = "\n".join(f"    {c}: {codes.get(c, '')}" for c in a["candidates"])
        sup = f"\n  supplier: {a['supplier']}" if a.get("supplier") else ""
        blocks.append(f"id {a['id']}:\n  item: {a['description']}{sup}\n  choose from:\n{lst}")
    return ("Items:\n\n" + "\n\n".join(blocks)
            + '\n\nReturn JSON: {"items": [{"id": <id>, "code": "<one code from that item\'s list>", '
              '"reason": "<short reason>"}]}')


def _model_best(model, description: str, supplier: str | None) -> str | None:
    ranked = model._model_ranked(normalise(description), supplier_prior(supplier)) or []
    return ranked[0][0] if ranked else None


def classify_batch(model, items: list[dict], supplier_name: str | None = None,
                   context: dict | None = None, use_llm: bool = True) -> dict:
    """
    items: [{"description": str, "supplier_name"?: str}]
    Returns {"items": [prediction, ...] (same order), "llm": report}.
    A prediction has the /classify shape; when the LLM decided, source = "llm".
    """
    items = list(items or [])[:MAX_ITEMS]
    preds, asks = [], []
    for i, it in enumerate(items):
        desc = str((it or {}).get("description") or "").strip()
        sup = (it or {}).get("supplier_name") or supplier_name
        p = model.predict(desc, supplier_name=sup, context=context)
        preds.append(p)
        if desc and needs_llm(p):
            asks.append({"id": i, "description": desc[:200], "supplier": sup,
                         "candidates": candidates(model, desc, sup, p)})

    report: dict = {"used": False, "asked": len(asks), "changed": 0}
    if not asks:
        report["skipped"] = "every code was decided by memory, a rule or a confident model"
        return {"items": preds, "llm": report}
    if not use_llm:
        report["skipped"] = "not requested"
        return {"items": preds, "llm": report}
    client = _llm.get_llm()
    if client is None:
        report["skipped"] = "LLM is off (LLM_ENABLED=0)"
        return {"items": preds, "llm": report}

    t0 = time.perf_counter()
    try:
        answer = client.chat_json(SYSTEM_PROMPT, build_prompt(asks, model.codes), _schema(), timeout=TIMEOUT)
    except TimeoutError:
        report["error"] = f"the LLM took longer than {round(TIMEOUT)} s — kept the classifier's codes"
        return {"items": preds, "llm": report}
    except urllib.error.URLError as e:
        report["error"] = (f"the LLM took longer than {round(TIMEOUT)} s — kept the classifier's codes"
                           if isinstance(e.reason, TimeoutError) else f"Ollama not reachable: {str(e)[:150]}")
        return {"items": preds, "llm": report}
    except Exception as e:  # a bad answer must never break invoice creation
        log.warning("code LLM failed: %s", e)
        report["error"] = f"LLM failed: {str(e)[:150]}"
        return {"items": preds, "llm": report}
    report["used"] = True
    report["model"] = getattr(client, "model", None)
    report["ms"] = round((time.perf_counter() - t0) * 1000)

    by_id = {a["id"]: a for a in asks}
    rejected = []
    for row in (answer or {}).get("items") or []:
        try:
            i = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        a = by_id.get(i)
        if a is None:
            continue
        code = str(row.get("code") or "").strip().split(" ")[0].split(":")[0].zfill(3)
        if code not in a["candidates"]:
            rejected.append({"id": i, "code": code})       # not on its list: ignored
            continue
        reason = " ".join(str(row.get("reason") or "").split())[:160]
        before = preds[i]
        best = _model_best(model, a["description"], a["supplier"])
        if code == before["code"] or code == best:
            conf = max(float(before["confidence"]), AGREE_CONF_MIN)
        else:
            conf = OVERRIDE_CONF
        alts = [{"code": before["code"], "confidence": before["confidence"],
                 "description": model.codes.get(before["code"], "")}] if code != before["code"] else []
        alts += [x for x in before.get("alternatives") or [] if x.get("code") not in (code, before["code"])]
        preds[i] = {
            "code": code,
            "confidence": round(conf, 1),
            "description": model.codes.get(code, ""),
            "source": "llm",
            "reason": f"LLM: {reason}" if reason else "LLM chose from the classifier's short list",
            "alternatives": alts[:3],
            **({"document_code_hint": before["document_code_hint"]} if before.get("document_code_hint") else {}),
            "classifier": {"code": before["code"], "confidence": before["confidence"], "source": before["source"]},
        }
        if code != before["code"]:
            report["changed"] += 1
    if rejected:
        report["rejected"] = rejected
    return {"items": preds, "llm": report}
