"""
Stage 4c — the layout model (Key Information Extraction).

A token-classification model (LiLT by default — MIT licence) that reads each
OCR word TOGETHER WITH its position and labels it: part of the supplier's name,
the amount payable, an item price, or nothing. It is trained on labelled
receipts (kie/), so it can read a layout no rule was written for.

This module is optional at runtime. With no trained model in models/kie (or
KIE_MODEL_DIR), or without torch installed, `get_kie()` returns None and the
service runs on rules alone, exactly as before. extract.py merges the model's
answer with the rules' (see `_apply_kie` there); the arithmetic checks stay
in charge of the money.

The encoding helpers here are shared with kie/train.py so training and
serving can never encode a receipt differently.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("invosmart.kie")

_HERE = Path(__file__).resolve().parent
DEFAULT_DIR = Path(os.getenv("KIE_MODEL_DIR", _HERE.parent / "models" / "kie"))
MAX_LEN = 512
STRIDE = 128
CLS_BOX, SEP_BOX, PAD_BOX = [0, 0, 0, 0], [1000, 1000, 1000, 1000], [0, 0, 0, 0]


def normalise_box(box, width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = box
    w, h = max(width, 1), max(height, 1)
    c = lambda v: max(0, min(1000, int(round(v))))
    return [c(1000 * x0 / w), c(1000 * y0 / h), c(1000 * x1 / w), c(1000 * y1 / h)]


def load_tokenizer(path):
    """
    The tokenizer for a LiLT checkpoint, usable on words + our own boxes.

    LiLT's published tokenizer config names LayoutLMv3's tokenizer, which
    refuses to tokenize without boxes passed in its own format (transformers
    5: "You must provide corresponding bounding boxes"). LiLT-RoBERTa's
    vocabulary IS RoBERTa's, and `encode` below gives every sub-token its
    word's box itself, so the plain RoBERTa tokenizer on the same vocabulary
    files is exactly right. Anything else (LayoutLM, the --smoke tokenizer, a
    model saved by kie/train.py) loads as it is.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    if "LayoutLMv3" in type(tok).__name__ or "LayoutXLM" in type(tok).__name__:
        try:
            from transformers import RobertaTokenizerFast as Roberta
        except ImportError:                                    # transformers 5 merged slow/fast
            from transformers import RobertaTokenizer as Roberta
        tok = Roberta.from_pretrained(path, add_prefix_space=True)
    return tok


def encode(tokenizer, words: list[str], boxes: list[list[int]], word_labels: list[int] | None = None,
           max_len: int = MAX_LEN, stride: int = STRIDE) -> list[dict]:
    """
    Words (+ 0-1000 boxes, + label ids) -> one or more model windows.

    A receipt can hold more sub-word tokens than the model's 512, so it is cut
    into overlapping windows. Every sub-word token carries its word's box;
    only a word's FIRST sub-token carries the word's label (the rest are -100,
    ignored by the loss), so each word is judged exactly once per window.
    """
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_len, stride=stride,
                    return_overflowing_tokens=True, padding="max_length")
    out = []
    for w in range(len(enc["input_ids"])):
        word_ids = enc.word_ids(w)
        bbox, labels, prev = [], [], None
        for k, wid in enumerate(word_ids):
            tok = enc["input_ids"][w][k]
            if wid is None:
                bbox.append(CLS_BOX if tok == tokenizer.cls_token_id else
                            SEP_BOX if tok == tokenizer.sep_token_id else PAD_BOX)
                labels.append(-100)
            else:
                bbox.append(boxes[wid])
                labels.append(word_labels[wid] if (word_labels is not None and wid != prev) else -100)
            prev = wid
        item = {"input_ids": enc["input_ids"][w], "attention_mask": enc["attention_mask"][w],
                "bbox": bbox, "word_ids": word_ids}
        if word_labels is not None:
            item["labels"] = labels
        out.append(item)
    return out


def aggregate(windows: list[dict], window_logits, n_words: int):
    """
    Per-window token logits -> per-word probabilities. A word seen in two
    overlapping windows takes the average of its first-sub-token predictions,
    so the window boundary does not decide it.
    """
    import numpy as np
    n_labels = window_logits[0].shape[-1]
    acc = np.zeros((n_words, n_labels), dtype=np.float64)
    cnt = np.zeros(n_words, dtype=np.float64)
    for win, logits in zip(windows, window_logits):
        prev = None
        for k, wid in enumerate(win["word_ids"]):
            if wid is not None and wid != prev:
                z = logits[k] - logits[k].max()
                p = np.exp(z) / np.exp(z).sum()
                acc[wid] += p
                cnt[wid] += 1
            prev = wid
    cnt[cnt == 0] = 1
    return acc / cnt[:, None]


class KIEModel:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForTokenClassification
        self.dir = Path(model_dir)
        self.tokenizer = load_tokenizer(self.dir)
        self.model = AutoModelForTokenClassification.from_pretrained(self.dir).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        meta = self.dir / "kie_meta.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        self.torch = torch

    @property
    def version(self) -> str:
        return self.meta.get("version", self.dir.name)

    def predict_words(self, words: list[str], boxes_px: list, width: int, height: int):
        """-> list of (label, probability) per word."""
        if not words:
            return []
        boxes = [normalise_box(b, width, height) for b in boxes_px]
        windows = encode(self.tokenizer, words, boxes)
        logits = []
        with self.torch.no_grad():
            for win in windows:
                out = self.model(input_ids=self.torch.tensor([win["input_ids"]]),
                                 attention_mask=self.torch.tensor([win["attention_mask"]]),
                                 bbox=self.torch.tensor([win["bbox"]]))
                logits.append(out.logits[0].numpy())
        probs = aggregate(windows, logits, len(words))
        best = probs.argmax(-1)
        return [(self.id2label[int(b)], float(probs[i, b])) for i, b in enumerate(best)]

    def predict_result(self, result) -> list[tuple]:
        """
        OcrResult -> [(entity, text, mean probability, word list)], one per
        predicted span, words in the same reading order extract.py uses.
        """
        words = [w for line in result.lines for w in line.words]
        preds = self.predict_words([w.text for w in words], [[w.x, w.y, w.right, w.bottom] for w in words],
                                   result.page_width or 1, result.page_height or 1)
        spans_out = []
        cur = None
        for w, (lab, p) in zip(words, preds):
            ent = None if lab == "O" else lab[2:]
            if ent is None or lab.startswith("B-") or cur is None or cur[0] != ent:
                if cur:
                    spans_out.append(cur)
                cur = [ent, [w], [p]] if ent else None
            else:
                cur[1].append(w)
                cur[2].append(p)
        if cur:
            spans_out.append(cur)
        return [(e, " ".join(x.text for x in ws), sum(ps) / len(ps), ws) for e, ws, ps in spans_out]


_KIE: KIEModel | None = None
_KIE_TRIED = False
_OVERRIDE = None


def set_kie_model(model) -> None:
    """Install a model object (tests use a fake one); None restores normal loading."""
    global _OVERRIDE, _KIE, _KIE_TRIED
    _OVERRIDE = model
    if model is None:
        _KIE, _KIE_TRIED = None, False


def get_kie():
    """The trained model, or None when there is none (the service then runs on rules)."""
    global _KIE, _KIE_TRIED
    if _OVERRIDE is not None:
        return _OVERRIDE
    if os.getenv("KIE_DISABLE") == "1":
        return None
    if _KIE is None and not _KIE_TRIED:
        _KIE_TRIED = True
        if (DEFAULT_DIR / "config.json").exists():
            try:
                _KIE = KIEModel(DEFAULT_DIR)
                log.info("layout model loaded from %s", DEFAULT_DIR)
            except Exception as e:                              # pragma: no cover
                log.warning("layout model not loaded (%s) — rules only", e)
    return _KIE
