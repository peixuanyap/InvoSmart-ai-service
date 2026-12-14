"""
Text similarity for suggestions (POST /similar).

The Node backend sends a short query and a list of candidate texts from the
company's own records; this service only ranks them and keeps nothing.

  kind="item"  a line description typed on the invoice form against the
               company's past line items. Uses the trained classifier's own
               text features (the word 1–2-gram and character 2–5-gram
               TF-IDF learned from item descriptions, see
               train/train_classifier.py) after the same bilingual
               normalisation, so "14in Dell notebook" lands near "DELL
               LATITUDE LAPTOP", plus a character TF-IDF fitted on the
               candidates themselves for names the training data never saw.
  kind="name"  a party's name read off a receipt (or typed on the Add Client
               form) against the company's clients. Legal suffixes and
               punctuation are removed first ("PUBLIC BANK BHD." ≈ "Public
               Bank Berhad"); then character n-gram TF-IDF, which tolerates
               typos and abbreviations, blended with word overlap.

Scores are cosine similarities in 0–1. Nothing here is stored.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .lexicon import normalise

MAX_CANDIDATES = 500

_LEGAL = re.compile(
    r"\b(sdn\.?\s*bhd\.?|sendirian\s+berhad|berhad|bhd\.?|plc|pte\.?\s*ltd\.?|ltd\.?|limited|inc\.?|corp\.?|"
    r"corporation|co\.?|company|llp|plt|enterprise|ent\.?|trading|m\)|\(m\))\b",
    re.I,
)


def normalise_name(text: str) -> str:
    t = (text or "").lower().replace("&", " and ")
    t = _LEGAL.sub(" ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _cosine_local(query: str, cands: list[str], ngram=(2, 4)) -> np.ndarray:
    """Character n-gram TF-IDF fitted on this request's texts only."""
    texts = [query] + cands
    if not any(t.strip() for t in texts):
        return np.zeros(len(cands))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True)
    try:
        m = vec.fit_transform(texts)
    except ValueError:                                   # empty vocabulary
        return np.zeros(len(cands))
    m = normalize(m)
    return (m[1:] @ m[0].T).toarray().ravel()


def _cosine_model(query: str, cands: list[str]) -> np.ndarray | None:
    """Cosine in the trained classifier's feature space, if it is loaded."""
    from .classify import get_model
    model = get_model()
    if not model.is_loaded:
        return None
    try:
        features = model.pipeline.named_steps["features"]
        m = normalize(features.transform([query] + cands))
        return (m[1:] @ m[0].T).toarray().ravel()
    except Exception:                                    # pragma: no cover - a broken model must not break suggestions
        return None


def _category_similarity(query: str, cands: list[str]) -> np.ndarray | None:
    """
    How alike the classifier thinks the texts' LHDN categories are: cosine of
    its class-probability vectors. This is what links "notebook" to "laptop"
    (both 003) when they share no words. It is only used when the query is
    confidently in a specific category: "Others" (022) holds unrelated
    things, so being in it says nothing about two items being alike.
    """
    from .classify import get_model
    model = get_model()
    if not model.is_loaded:
        return None
    try:
        pipe = model.pipeline
        probs = pipe.predict_proba([query] + cands)
        classes = list(pipe.classes_)
        q = probs[0]
        best = classes[int(np.argmax(q))]
        if best == "022" or float(np.max(q)) < 0.5:
            return None
        m = normalize(probs)
        sims = m[1:] @ m[0]
        same = np.array([classes[int(np.argmax(p))] == best for p in probs[1:]])
        return np.where(same, sims, 0.0)
    except Exception:                                    # pragma: no cover
        return None


def _word_overlap(a: str, b: str) -> float:
    x, y = set(a.split()), set(b.split())
    if not x or not y:
        return 0.0
    return len(x & y) / min(len(x), len(y))


def rank(query: str, candidates: list[str], kind: str = "item", top_k: int = 8, min_score: float = 0.3) -> dict:
    cands = [str(c or "") for c in list(candidates or [])[:MAX_CANDIDATES]]
    q = str(query or "").strip()
    if not q or not cands:
        return {"matches": [], "method": "none"}

    if kind == "name":
        qn = normalise_name(q)
        cn = [normalise_name(c) for c in cands]
        char = _cosine_local(qn, cn, ngram=(2, 4))
        words = np.array([_word_overlap(qn, c) for c in cn])
        scores = 0.7 * char + 0.3 * words
        method = "char n-gram TF-IDF + word overlap (names)"
    else:
        qn = normalise(q)
        cn = [normalise(c) for c in cands]
        local = _cosine_local(qn, cn, ngram=(2, 5))
        learned = _cosine_model(qn, cn)
        if learned is None:
            scores, method = local, "char n-gram TF-IDF"
        else:
            scores = 0.6 * learned + 0.4 * local
            method = "classifier TF-IDF features + char n-gram TF-IDF"
            category = _category_similarity(qn, cn)
            if category is not None:
                # Same specific category, different words ("notebook" / "laptop"):
                # the category carries most of the score; shared words still
                # rank the closer item first.
                scores = np.maximum(scores, 0.35 * scores + 0.65 * category)
                method += " + classifier category"

    order = np.argsort(-scores)
    matches = [{"index": int(i), "score": round(float(scores[i]), 3)}
               for i in order[: max(1, int(top_k))] if scores[i] >= min_score]
    return {"matches": matches, "method": method}
