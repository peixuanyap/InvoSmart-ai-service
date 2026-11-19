"""
Optional cloud LLM fallback: Google's Gemini API, for a deployment that cannot
run Ollama (a small server has no room for a local model).

Same place in the pipeline and same safety rules as the local LLM (see
llm.py): it runs LAST, only when a field is missing or unsure, and a value it
returns is used only if the OCR also found it on the page. Only the transport
changes, so this client has exactly OllamaClient's methods.

PRIVACY. On Google's free tier, what is sent may be used to improve Google's
products and may be read by human reviewers. Use the free tier only with
sample or fictional invoices, never with a real company's documents (names,
MyKad numbers, TINs: PDPA). LLM_SEND_IMAGE=0 sends the OCR text only, not
the page picture; the text still holds the same details.

Settings (environment variables, besides LLM_ENABLED=1):
    LLM_PROVIDER     "gemini" to use this client (default "ollama")
    GEMINI_API_KEY   the key from Google AI Studio (never logged or returned)
    GEMINI_MODELS    models to try in order, comma-separated, e.g.
                     "gemini-3.8-flash,gemini-3.5-flash-lite". Use the names
                     AI Studio lists for your key.
    GEMINI_URL       default https://generativelanguage.googleapis.com/v1beta
    LLM_SEND_IMAGE   "1" (default) also send the page picture; "0" text only
    LLM_TIMEOUT      seconds per call (default 90); never more than the
                     receipt's remaining time budget (llm.time_left)

Several models, one after another. Each model has its own quota. When the
first is out of quota (HTTP 429) or busy (503), the next is tried, and the
tired model RESTS so later receipts do not hit it again:
    per-minute limit      rests for the delay Google gives (else 60 s)
    daily limit           rests until Google's reset, midnight Pacific time
    busy (503)            rests 30 s
    model not found (404) rests 6 h (a wrong name in GEMINI_MODELS)
A wrong or blocked key (401/403) or a bad request (400) stops at once: another
model would get the same answer. If no model can answer, the receipt is read
without the LLM, exactly as with LLM_ENABLED=0.

One key, one project: rotating several keys or projects to get around the
free limits is against Google's terms, so this client takes a single key.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

log = logging.getLogger("invosmart.llm.gemini")

DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta"
MINUTE_REST_S = 60
BUSY_REST_S = 30
NOT_FOUND_REST_S = 6 * 3600


class GeminiError(RuntimeError):
    """No model could answer (all resting, refused, or the key is wrong)."""


def _env(name: str, default: str = "") -> str:
    from .llm import env
    return env(name, default)


def _models_from_env() -> list[str]:
    raw = _env("GEMINI_MODELS") or _env("LLM_MODEL") or ""
    return [m.strip().strip("\"'").strip() for m in raw.split(",") if m.strip().strip("\"'").strip()]


def next_pacific_midnight(now: float | None = None) -> float:
    """Epoch seconds of the next midnight in US Pacific time, when Google resets daily quotas."""
    now = time.time() if now is None else now
    try:
        from zoneinfo import ZoneInfo          # needs the tz database (tzdata on Windows)
        tz = ZoneInfo("America/Los_Angeles")
    except Exception:
        tz = timezone(timedelta(hours=-8))     # standard time; at worst an hour late in summer
    local = datetime.fromtimestamp(now, tz)
    midnight = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.timestamp()


def _seconds(text: str | None) -> float | None:
    """Google's "retryDelay": "37s" / "1.5s" → 37.0 / 1.5."""
    if not text:
        return None
    try:
        return float(str(text).rstrip("s"))
    except ValueError:
        return None


def rest_after_quota(error_body: dict, now: float | None = None) -> tuple[float, str]:
    """
    How long a model rests after a 429, from Google's error details:
    a daily quota → until midnight Pacific; otherwise Google's retry delay.
    Returns (until_epoch, reason).
    """
    now = time.time() if now is None else now
    details = ((error_body or {}).get("error") or {}).get("details") or []
    daily, delay = False, None
    for d in details:
        kind = str(d.get("@type", ""))
        if kind.endswith("QuotaFailure"):
            for v in d.get("violations") or []:
                qid = f"{v.get('quotaId', '')} {v.get('quotaMetric', '')}".lower()
                if "perday" in qid or "per_day" in qid or "requestsperday" in qid:
                    daily = True
        elif kind.endswith("RetryInfo"):
            delay = _seconds(d.get("retryDelay"))
    message = str(((error_body or {}).get("error") or {}).get("message", "")).lower()
    if "per day" in message or "daily" in message:
        daily = True
    if daily:
        return next_pacific_midnight(now), "daily quota used up"
    return now + (delay if delay and delay > 0 else MINUTE_REST_S), "rate limit"


class GeminiClient:
    """Gemini over plain HTTPS (standard library only), with ordered model fallback."""

    # Shared by every client in the process: one request's 429 rests the
    # model for the next request too (get_llm() makes a new client each time).
    _resting: dict[str, tuple[float, str]] = {}
    _lock = threading.Lock()

    def __init__(self, models: list[str] | None = None, api_key: str | None = None,
                 url: str | None = None, timeout: float | None = None, opener=None):
        self.models = models or _models_from_env()
        self._key = api_key if api_key is not None else _env("GEMINI_API_KEY")
        self.url = (url or _env("GEMINI_URL", DEFAULT_URL) or DEFAULT_URL).rstrip("/")
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT", "90"))
        self._open = opener or urllib.request.urlopen     # tests pass a fake
        self.last_model: str | None = None                # which model answered last

    # ── interface shared with OllamaClient ──────────────────────────────────
    def vision(self) -> bool:
        """Gemini models read pictures; LLM_SEND_IMAGE=0 (or LLM_VISION=0) sends text only."""
        if os.getenv("LLM_SEND_IMAGE", "1").lower() in ("0", "false", "no"):
            return False
        return os.getenv("LLM_VISION", "auto").lower() not in ("0", "false", "no")

    def extract(self, lines: list[str], image_b64: str | list[str] | None = None,
                timeout: float | None = None) -> dict:
        from .llm import SYSTEM_PROMPT, VISION_PROMPT, build_prompt, _schema
        images = [image_b64] if isinstance(image_b64, str) else list(image_b64 or [])
        if not self.vision():
            images = []
        text = build_prompt(lines)
        if len(images) > 1:
            text = f"The {len(images)} pictures are pages of ONE document, in order.\n\n" + text
        parts = [{"text": text}] + [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in images]
        return self._generate(VISION_PROMPT if images else SYSTEM_PROMPT, parts, _schema(), timeout)

    def chat_json(self, system: str, user: str, schema: dict, timeout: float | None = None) -> dict:
        return self._generate(system, [{"text": user}], schema, timeout)

    def status(self) -> dict:
        """For /health: the models in order and whether each is resting. Never the key."""
        now = time.time()
        models = []
        for m in self.models:
            rest = self._resting.get(m)
            if rest and rest[0] > now:
                until = datetime.fromtimestamp(rest[0]).strftime("%d %b %H:%M")
                models.append({"model": m, "state": "resting", "reason": rest[1], "until": until})
            else:
                models.append({"model": m, "state": "ready"})
        return {
            "provider": "gemini",
            "key_set": bool(self._key),
            # Enough to spot a pasted wrong key, never enough to use it.
            "key_hint": (f"{self._key[:4]}…{self._key[-2:]} ({len(self._key)} characters)" if self._key else None),
            "models": models,
            "reachable": bool(self._key and self.models),
            "last_model": self.last_model,
            "sends_image": self.vision(),
        }

    # ── the call, with fallback ─────────────────────────────────────────────
    def _rest(self, model: str, until: float, reason: str) -> None:
        with self._lock:
            self._resting[model] = (until, reason)
        log.warning("Gemini model %s rests until %s (%s)", model,
                    datetime.fromtimestamp(until).strftime("%d %b %H:%M"), reason)

    def _ready(self, model: str) -> bool:
        rest = self._resting.get(model)
        return not rest or rest[0] <= time.time()

    def _remaining(self, timeout: float | None) -> float:
        from .llm import time_left
        t = float(timeout or self.timeout)
        left = time_left()
        return t if left is None else max(0.0, min(t, left))

    def _post(self, model: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            f"{self.url}/models/{model}:generateContent",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key},
            method="POST",
        )
        with self._open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    @staticmethod
    def _body(system: str, parts: list[dict], schema: dict | None) -> dict:
        config = {"temperature": 0, "responseMimeType": "application/json"}
        if schema:
            config["responseJsonSchema"] = schema
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": config,
        }

    @staticmethod
    def _answer(reply: dict) -> dict:
        cands = reply.get("candidates") or []
        if not cands:
            reason = (reply.get("promptFeedback") or {}).get("blockReason")
            raise GeminiError(f"no answer{f' (blocked: {reason})' if reason else ''}")
        text = "".join(p.get("text", "") for p in ((cands[0].get("content") or {}).get("parts") or []))
        text = text.strip()
        if text.startswith("```"):                         # a fenced answer: strip the fence
            text = text.strip("`").removeprefix("json").strip()
        data = json.loads(text or "{}")
        return data if isinstance(data, dict) else {}

    def _generate(self, system: str, parts: list[dict], schema: dict | None, timeout: float | None) -> dict:
        if not self._key:
            raise GeminiError("GEMINI_API_KEY is not set")
        if not self.models:
            raise GeminiError("GEMINI_MODELS is empty")

        from .llm import trace
        tried = []
        for model in self.models:
            if not self._ready(model):
                trace("gemini %s: skipped, resting (%s)", model, self._resting.get(model, (0, "?"))[1])
                continue
            budget = self._remaining(timeout)
            if budget < 1:
                break                                       # the receipt's time is up
            use_schema = schema
            for _attempt in range(2):                      # second try only without the schema
                try:
                    trace("gemini %s: POST %s/models/%s:generateContent (%s, timeout %.0f s)", model,
                          self.url, model, "with JSON schema" if use_schema else "plain JSON", budget)
                    reply = self._post(model, self._body(system, parts, use_schema), budget)
                    answer = self._answer(reply)
                    self.last_model = model
                    trace("gemini %s: answered", model)
                    return answer
                except urllib.error.HTTPError as e:
                    try:
                        err = json.loads(e.read().decode() or "{}")
                    except Exception:
                        err = {}
                    msg = str((err.get("error") or {}).get("message", ""))[:160]
                    trace("gemini %s: HTTP %s %s", model, e.code, msg)
                    if e.code == 400 and use_schema is not None and "schema" in msg.lower():
                        use_schema = None                   # this model rejects the schema: plain JSON mode
                        continue
                    if e.code == 429:
                        self._rest(model, *rest_after_quota(err))
                    elif e.code in (500, 502, 503, 504):
                        self._rest(model, time.time() + BUSY_REST_S, f"busy ({e.code})")
                    elif e.code == 404:
                        self._rest(model, time.time() + NOT_FOUND_REST_S, "model not found")
                    else:                                   # 400 / 401 / 403: no other model will do better
                        raise GeminiError(f"Gemini refused the request ({e.code}): {msg}") from None
                    tried.append(f"{model}: {e.code}")
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    tried.append(f"{model}: {type(e).__name__}")
                    break                                   # network trouble: try the next model
                except (json.JSONDecodeError, GeminiError) as e:
                    tried.append(f"{model}: {e}"[:80])
                    break
        raise GeminiError("no Gemini model could answer" + (f" ({'; '.join(tried)})" if tried else
                                                            " (all resting until their quota resets)"))
