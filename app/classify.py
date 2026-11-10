"""
Stage 5 — LHDN classification code per line item.

Decision order (each layer only runs if the previous one did not decide):

  0. SCOPE      Scenario codes (self-billed, consolidated, e-commerce,
                consignment, petroleum, foreign income) are never predicted
                from item text — they come from document context.
  1. RULES      Bilingual keyword rules with negative guards (lexicon.py).
                A rule is a *certain* signal ("takaful", "wheelchair",
                "badminton court"); it beats any probabilistic guess.
  2. CONTEXT    Supplier-aware rules: "Consultation" at a KLINIK is 020,
                at a law firm it is 022.
  3. MODEL      TF-IDF (word + char n-grams) -> logistic regression, with
                the supplier prior multiplied into the class probabilities.
  4. GATE       If the model is not confident that the item is a special
                category, answer 022 Others — with the model's best special
                code offered as an alternative so the reviewer can flip it
                in one click.
  (0. MEMORY    Before all of these: a code the user confirmed or corrected
                for this exact description — see memory.py.)

The output always includes `alternatives` and `source` so the review UI can
show WHY a code was suggested — that explainability is the point of using
rules + a linear model rather than a black box.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np

from .lexicon import SCENARIO_CODES, context_rule_match, guarded_codes, normalise, rule_match, supplier_prior
from .memory import get_store

log = logging.getLogger("invosmart.classify")

_HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("CLASSIFIER_PATH", _HERE.parent / "models" / "classification_clf.joblib"))
CODES_PATH = Path(os.getenv("CODES_PATH", _HERE / "data" / "classification-codes.json"))

# Below this probability a "special" prediction is downgraded to 022 Others.
SPECIAL_GATE = float(os.getenv("CLASSIFY_GATE", "0.55"))


class ClassificationModel:
    def __init__(self) -> None:
        self.pipeline = None
        self.codes: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if CODES_PATH.exists():
            raw = json.loads(CODES_PATH.read_text(encoding="utf-8"))
            self.codes = {c["Code"]: " ".join(c["Description"].split()) for c in raw}
        if MODEL_PATH.exists():
            try:
                self.pipeline = joblib.load(MODEL_PATH)
            except Exception as e:                       # pragma: no cover
                log.warning("classifier not loaded: %s", e)

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    # ── public ───────────────────────────────────────────────────────────
    def predict(self, description: str, supplier_name: str | None = None,
                context: dict | None = None, top_k: int = 3) -> dict:
        """
        Returns {code, confidence, description, source, reason, alternatives:[{code,confidence,description}]}.
        Never raises — a failed classification must not break invoice creation.
        """
        text = (description or "").strip()
        if not text:
            return self._answer("022", 25.0, "default", "empty description", [])

        norm = normalise(text)
        prior = supplier_prior(supplier_name)
        doc_hint = self.document_code_hint(context or {})

        # 0. memory — a code the user has confirmed or corrected for this exact
        #    description (supplier-specific first, then global) wins outright.
        try:
            mem = get_store().lookup_code(text, supplier_name)
        except Exception:                                # pragma: no cover
            mem = None
        if mem:
            alts = self._model_alternatives(norm, prior, exclude=mem["code"])
            conf = 97.0 if mem["scoped"] or mem["count"] > 1 else 93.0
            return self._answer(mem["code"], conf, "memory",
                                f"user-confirmed code for this description ({mem['count']}x)", alts, doc_hint)

        # 1. deterministic rules
        hit = rule_match(norm)
        if hit:
            code, conf, pat = hit
            alts = self._model_alternatives(norm, prior, exclude=code)
            return self._answer(code, conf, "rule", f"keyword rule: /{pat[:60]}…/", alts, doc_hint)

        # 2. supplier-context rules
        hit = context_rule_match(norm, prior)
        if hit:
            code, conf, pat = hit
            alts = self._model_alternatives(norm, prior, exclude=code)
            return self._answer(code, conf, "context", f"supplier looks like a {code} business and item matches /{pat[:40]}…/",
                                alts, doc_hint)

        # 3. model
        ranked = self._model_ranked(norm, prior)
        if ranked is None:
            return self._answer("022", 30.0, "default", "model not loaded", [], doc_hint)

        best_code, best_p = ranked[0]
        alternatives = [self._alt(c, p) for c, p in ranked[1:top_k]]

        # 4. Others gate — also applied when a negative guard says the text is
        #    an accessory/look-alike of the predicted category ("iPhone case").
        guarded = guarded_codes(norm)
        if best_code in guarded:
            alts = [self._alt(best_code, best_p)] + [a for a in alternatives if a["code"] != "022"][: top_k - 1]
            return self._answer("022", round((1.0 - best_p * 0.5) * 85, 1), "gate",
                                f"looks like an accessory / look-alike of {best_code}, not the category itself", alts, doc_hint)
        if best_code != "022" and best_p < SPECIAL_GATE:
            p_others = next((p for c, p in ranked if c == "022"), 0.0)
            alts = [self._alt(best_code, best_p)] + [a for a in alternatives if a["code"] != "022"][: top_k - 1]
            conf = round(max(p_others, 1.0 - best_p) * 85, 1)
            return self._answer("022", conf, "gate",
                                f"model favoured {best_code} but only at {best_p*100:.0f}% (< {SPECIAL_GATE*100:.0f}% gate)",
                                alts, doc_hint)

        # Confidence is the calibrated probability scaled to ≤ 95 so a wrong
        # code never looks more certain than a keyword rule.  For 022 the
        # question is "how sure are we it is NOT a special category" — the
        # strongest special candidate's probability is the honest measure,
        # because class-balanced training spreads mass thinly across the 31
        # special classes and understates p(022) itself.
        if best_code == "022":
            second_p = ranked[1][1] if len(ranked) > 1 else 0.0
            best_p = max(best_p, 1.0 - second_p)
        return self._answer(best_code, round(float(best_p) * 95, 1), "model",
                            "TF-IDF + logistic regression" + (" with supplier prior" if prior else ""),
                            alternatives, doc_hint)

    @staticmethod
    def document_code_hint(context: dict) -> dict | None:
        """
        Scenario codes are decided per DOCUMENT.  Return a hint the UI can
        apply to every line when the user confirms the document type.
        """
        if context.get("is_self_billed"):
            return {"code": "036", "reason": "document is self-billed (choose 033-037/045 by scenario)"}
        if context.get("is_consolidated"):
            return {"code": "004", "reason": "consolidated e-Invoice"}
        if context.get("mentions_ecommerce"):
            return {"code": "008", "reason": "e-commerce transaction (008 to buyer / 009 self-billed to seller)"}
        return None

    # ── internals ────────────────────────────────────────────────────────
    def _model_ranked(self, norm: str, prior: dict[str, float]) -> list[tuple[str, float]] | None:
        if not self.is_loaded:
            return None
        try:
            probs = self.pipeline.predict_proba([norm])[0]
            classes = list(self.pipeline.classes_)
        except Exception as e:                           # pragma: no cover
            log.warning("classifier predict failed: %s", e)
            return None
        if prior:
            probs = np.array([p * prior.get(c, 1.0) for c, p in zip(classes, probs)])
            probs = probs / probs.sum()
        ranked = sorted(zip(classes, probs), key=lambda kv: kv[1], reverse=True)
        return [(c, float(p)) for c, p in ranked if c not in SCENARIO_CODES]

    def _model_alternatives(self, norm: str, prior: dict[str, float], exclude: str) -> list[dict]:
        ranked = self._model_ranked(norm, prior) or []
        return [self._alt(c, p) for c, p in ranked if c != exclude][:2]

    def _alt(self, code: str, p: float) -> dict:
        return {"code": code, "confidence": round(p * 95, 1), "description": self.codes.get(code, "")}

    def _answer(self, code: str, conf: float, source: str, reason: str, alternatives: list[dict],
                doc_hint: dict | None = None) -> dict:
        out = {
            "code": code,
            "confidence": round(float(conf), 1),
            "description": self.codes.get(code, ""),
            "source": source,
            "reason": reason,
            "alternatives": alternatives,
        }
        if doc_hint:
            out["document_code_hint"] = doc_hint
        return out


_model: ClassificationModel | None = None


def get_model() -> ClassificationModel:
    global _model
    if _model is None:
        _model = ClassificationModel()
    return _model
