"""
Word-boundary recovery for OCR text that lost its spaces.

PP-OCR's recogniser (and Tesseract on bold thermal fonts) sometimes emits
"DESLYINTENSIVEHYDRATINGAQUAGEL" for "DESLY INTENSIVE HYDRATING AQUA GEL".
Neither engine gives reliable per-character geometry to recover the gaps
from the image (CTC positions are approximate; thermal fonts have word gaps
as narrow as letter gaps), so the recovery is LINGUISTIC: a dynamic-
programming segmentation over a frequency-ranked vocabulary (Zipf cost),
the same idea as the `wordninja` package, with a receipt-specific
vocabulary (product words, units, Malay, brands) ranked above general
English so "MOISTURISER", "CLEANSER", "AYAM" are preferred over
accidental English fragments.

Only long alphabetic runs are touched; unknown fragments are kept glued
rather than chopped into 2-letter nonsense, so a brand name such as
"DESLY" or "PROTECLITE" survives as one token.
"""
from __future__ import annotations

import gzip
import math
import re
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).resolve().parent / "data"
_WORDS_GZ = _DATA / "english_words.txt.gz"      # 125k English words by frequency (from wordninja, MIT)
_EXTRA = _DATA / "receipt_words.txt"            # one word per line, highest priority first

MIN_RUN = 7          # only runs of at least this many letters are segmented
MAX_WORD = 20

_RE_RUN = re.compile(r"[A-Za-z]{%d,}" % MIN_RUN)


@lru_cache(maxsize=1)
def _model() -> tuple[dict[str, float], set[str]]:
    words: list[str] = []
    if _EXTRA.exists():
        words += [w.strip().lower() for w in _EXTRA.read_text(encoding="utf-8").splitlines()
                  if w.strip() and not w.startswith("#")]
    n_extra = len(words)
    if _WORDS_GZ.exists():
        with gzip.open(_WORDS_GZ, "rt", encoding="utf-8") as f:
            words += [w.strip().lower() for w in f if w.strip()]
    cost: dict[str, float] = {}
    total = max(len(words), 1)
    for rank, w in enumerate(words, start=1):
        if w in cost:
            continue
        # Zipf: cost grows with rank; receipt vocabulary gets a flat, low cost.
        cost[w] = 1.5 * math.log(rank * math.log(total)) if rank > n_extra else math.log(2.0)
    return cost, set(words[:n_extra])


def segment(run: str) -> list[str]:
    """Best segmentation of a lowercase alphabetic run into vocabulary words."""
    cost, extra = _model()
    n = len(run)
    unknown = 22.0                                   # an OOV chunk: cheaper than 2+ rare words, dearer than 2 common ones
    best = [(0.0, 0)] + [(float("inf"), 0)] * n     # (cost, start index of last word)
    for i in range(1, n + 1):
        for j in range(max(0, i - MAX_WORD), i):
            w = run[j:i]
            c = cost.get(w)
            if c is None:
                # out-of-vocabulary chunk: allowed, but expensive and only if
                # reasonably long (≥ 4) — this keeps brand names in one piece
                # instead of scattering 1-2 letter "words".
                if len(w) < 4:
                    continue
                c = unknown + 1.5 * len(w)
            elif len(w) <= 2:
                continue          # never split into 1-2 letter fragments ("de", "ly")
            elif len(w) == 3 and w not in extra:
                c += 6.0          # "pro"+"tec"+"lite" must not beat one brand chunk
            total = best[j][0] + c
            if total < best[i][0]:
                best[i] = (total, j)
    if best[n][0] == float("inf"):
        return [run]
    out, i = [], n
    while i > 0:
        j = best[i][1]
        out.append(run[j:i])
        i = j
    return out[::-1]


def _acceptable(parts: list[str], run: str) -> bool:
    """Accept the split only if it is clearly better than the glued run."""
    cost, extra = _model()
    if len(parts) < 2:
        return False
    known = [p for p in parts if p in cost]
    known_letters = sum(len(p) for p in known)
    # Either most letters are in real words, or a receipt-vocabulary word was
    # found next to one unknown chunk ("proteclite" + "spf").
    if known_letters < 0.6 * len(run) and not (any(p in extra for p in parts) and len(parts) <= 3):
        return False
    if any(len(p) <= 2 for p in parts):
        return False
    short_english = [p for p in parts if len(p) == 3 and p not in extra]
    if len(short_english) >= 2:
        return False
    if len(known) < 2 and not any(p in extra for p in parts):
        return False
    return True


def _recase(part: str, original: str) -> str:
    """Give each part the case pattern of the original letters it came from."""
    return original[: len(part)]


def recover_spaces(text: str) -> str:
    """
    Insert spaces into long glued alphabetic runs.  Digits, punctuation and
    already-spaced words are left untouched.
    """
    def fix(m: re.Match) -> str:
        run = m.group(0)
        low = run.lower()
        cost, _ = _model()
        if low in cost:                      # a real long word: "moisturiser"
            return run
        parts = segment(low)
        if not _acceptable(parts, low):
            return run
        out, pos = [], 0
        for p in parts:
            out.append(run[pos: pos + len(p)])
            pos += len(p)
        return " ".join(out)

    return _RE_RUN.sub(fix, text)
