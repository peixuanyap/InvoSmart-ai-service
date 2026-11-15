"""
The layout-model (KIE) pipeline.  Run:  python -m pytest -q tests/test_kie.py

Covers the parts that decide whether training data and the hybrid merge are
right — without a trained model: BIO spans, auto-labelling from the current
pipeline, the SROIE converter, the CORD converter, the shared encoder, and the
model/rules merge with a fake model. The training loop itself has a --smoke
test (tests/test_kie.py::test_training_smoke) that runs only where torch and
transformers are installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import kie_model  # noqa: E402
from app.extract import extract_all, prepare_result  # noqa: E402
from kie.autolabel import label_result  # noqa: E402
from kie.convert_cord import convert_ground_truth  # noqa: E402
from kie.convert_sroie import _find_block, _total_word, read_boxes  # noqa: E402
from kie.schema import LABELS, spans  # noqa: E402
from tests.test_ecommerce import _rows  # noqa: E402
from tests.helpers import build  # noqa: E402


# ── schema ──────────────────────────────────────────────────────────────────
def test_bio_spans_tolerate_a_malformed_sequence():
    labels = ["B-SUPPLIER_NAME", "I-SUPPLIER_NAME", "O", "I-TOTAL_PAYABLE", "B-TAX", "I-SUBTOTAL"]
    assert spans(labels) == [("SUPPLIER_NAME", 0, 1), ("TOTAL_PAYABLE", 3, 3), ("TAX", 4, 4),
                             ("SUBTOTAL", 5, 5)]


# ── auto-labelling from the current pipeline ────────────────────────────────
def _labelled(words, labels, entity):
    return " ".join(w.text for w, l in zip(words, labels) if l != "O" and l[2:] == entity)


def test_autolabel_marks_the_words_each_value_was_read_from():
    r = prepare_result(build(_rows(), page_width=800))
    payload = extract_all(r, already_prepared=True)
    words, labels = label_result(r, payload)
    assert len(words) == len(labels) and all(l in LABELS for l in labels)
    assert _labelled(words, labels, "SUPPLIER_NAME") == "THUNDER MATCH TECHNOLOGY SDN BHD"
    assert _labelled(words, labels, "SUPPLIER_REG") == "200101005756"
    assert _labelled(words, labels, "TOTAL_PAYABLE") == "780.00"
    assert _labelled(words, labels, "CHARGE") == "4.90"
    assert _labelled(words, labels, "TAX") == "0.29"
    # the three printed lines that sum to the discount are all labelled
    assert _labelled(words, labels, "DISCOUNT") == "-105.74 -97.90 -0.55"
    # the breakdown block's 5.19 is NOT the payable
    assert "5.19" not in _labelled(words, labels, "TOTAL_PAYABLE")
    # the Qty column's "1", not the row index
    qty = [w for w, l in zip(words, labels) if l.endswith("ITEM_QTY")]
    assert len(qty) == 1 and qty[0].x > 500
    # the address block under the name, as one entity
    addr = [s for s in spans(labels) if s[0] == "SUPPLIER_ADDRESS"]
    assert len(addr) == 1


# ── SROIE ───────────────────────────────────────────────────────────────────
def _sroie_lines(tmp_path, rows):
    p = tmp_path / "x.csv"
    p.write_text("\n".join(f"{x},{y},{x + w},{y},{x + w},{y + 20},{x},{y + 20},{t}" for x, y, w, t in rows))
    return read_boxes(p)


def test_sroie_company_is_cut_from_its_registration_number(tmp_path):
    lines = _sroie_lines(tmp_path, [(50, 10, 300, "NANDO'S, PERI-PERI CHICKEN"),
                                    (50, 40, 420, "KING'S CONFECTIONERY S/B 273500-U"),
                                    (50, 70, 300, "LOT 3, JALAN PELABUR 23/1")])
    block = _find_block(lines, "KING'S CONFECTIONERY S/B", 0, 10, set())
    assert block == [(1, [0, 1, 2])]          # the slogan loses; the number is left out


def test_sroie_total_is_the_total_line_not_the_cash_line(tmp_path):
    lines = _sroie_lines(tmp_path, [(50, 10, 200, "SUB TOTAL 9.00"), (50, 40, 200, "TOTAL 9.00"),
                                    (50, 70, 200, "CASH 9.00"), (50, 100, 200, "CHANGE 0.00")])
    k, j = _total_word(lines, "9.00")
    assert lines[k]["text"] == "TOTAL 9.00"


# ── CORD ────────────────────────────────────────────────────────────────────
def test_cord_value_words_are_labelled_and_key_words_are_not():
    def word(t, x, y, key=0):
        return {"text": t, "is_key": key, "quad": {"x1": x, "y1": y, "x2": x + 60, "y2": y, "x3": x + 60,
                                                   "y3": y + 20, "x4": x, "y4": y + 20}}
    gt = {"meta": {"image_size": {"width": 400, "height": 300}}, "valid_line": [
        {"category": "menu.nm", "group_id": 1, "words": [word("Nasi", 10, 10), word("Lemak", 75, 10)]},
        {"category": "menu.price", "group_id": 1, "words": [word("12,500", 300, 10)]},
        {"category": "total.total_price", "group_id": 9, "words": [word("TOTAL", 10, 60, key=1),
                                                                   word("12,500", 300, 60)]},
    ]}
    words, labels, w, h = convert_ground_truth(gt, "t")
    pairs = list(zip([x["text"] for x in words], labels))
    assert pairs == [("Nasi", "B-ITEM_DESC"), ("Lemak", "I-ITEM_DESC"), ("12,500", "B-ITEM_AMOUNT"),
                     ("TOTAL", "O"), ("12,500", "B-TOTAL_PAYABLE")]
    assert (w, h) == (400, 300)


# ── hybrid merge with a fake model ──────────────────────────────────────────
class _FakeModel:
    """Returns fixed spans: (entity, text, probability)."""
    version = "fake"

    def __init__(self, spans_):
        self.spans_ = spans_

    def predict_result(self, result):
        return [(e, t, p, []) for e, t, p in self.spans_]


@pytest.fixture
def fake_model():
    def install(spans_):
        kie_model.set_kie_model(_FakeModel(spans_))
    yield install
    kie_model.set_kie_model(None)


def test_no_model_means_rules_alone():
    p = extract_all(build(_rows(), page_width=800))
    assert p["kie"] == {"used": False} or p["kie"]["used"] is False


def test_agreement_raises_confidence(fake_model):
    base = extract_all(build(_rows(), page_width=800))["fields"]["supplier_name"]["confidence"]
    fake_model([("SUPPLIER_NAME", "THUNDER MATCH TECHNOLOGY SDN BHD 200101005756", 0.97)])
    p = extract_all(build(_rows(), page_width=800))
    assert p["fields"]["supplier_name"]["confidence"] > base
    assert "supplier_name" in p["kie"]["agree"]


def test_model_fills_a_field_the_rules_missed(fake_model):
    rows = _rows()
    rows.insert(2, "Hotline 03-7712 3456")                # printed, but no rule reads "Hotline"
    fake_model([("SUPPLIER_PHONE", "03-7712 3456", 0.93)])
    p = extract_all(build(rows, page_width=800))
    f = p["fields"]["supplier_phone"]
    assert f["value"] == "0377123456" and f["source"] == "model"


def test_confident_rules_are_not_overridden_but_sent_to_review(fake_model):
    fake_model([("BUYER_NAME", "Kuala Lumpur", 0.99)])      # printed, but not the buyer
    p = extract_all(build(_rows(), page_width=800))
    f = p["fields"]["buyer_name"]
    assert f["value"] == "Alicia Tan"                       # rules were sure (80 %)
    assert "Kuala Lumpur" in f["candidates"] and f["confidence"] <= 70


def test_a_disagreeing_total_becomes_a_failed_check_never_a_new_total(fake_model):
    fake_model([("TOTAL_PAYABLE", "5.19", 0.99)])
    p = extract_all(build(_rows(), page_width=800))
    assert p["fields"]["total_payable"]["value"] == "780.00"
    assert any(c["name"] == "model_agrees_total_payable" and not c["ok"] for c in p["checks"])


def test_a_broken_model_never_breaks_extraction(fake_model):
    class Broken:
        def predict_result(self, r):
            raise RuntimeError("boom")
    kie_model.set_kie_model(Broken())
    p = extract_all(build(_rows(), page_width=800))
    assert p["fields"]["total_payable"]["value"] == "780.00" and p["kie"]["used"] is False


# ── shared encoder + training loop (needs torch / transformers) ─────────────
def _has_torch():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_torch(), reason="torch / transformers not installed")
def test_training_smoke(tmp_path):
    """Write a few records, train a tiny random model for 2 epochs, reload it
    through the serving class, and read a receipt with it."""
    import subprocess
    r = prepare_result(build(_rows(), page_width=800))
    payload = extract_all(r, already_prepared=True)
    words, labels = label_result(r, payload)
    data = tmp_path / "data"
    data.mkdir()
    for k in range(6):
        rec = {"id": f"own_t{k}", "source": "own", "image": "x.png", "width": 800, "height": r.page_height,
               "words": [{"text": w.text, "box": [w.x, w.y, w.right, w.bottom]} for w in words],
               "labels": labels, "verified": True, "meta": {}}
        (data / f"own_t{k}.json").write_text(json.dumps(rec))
    out = tmp_path / "model"
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run([sys.executable, "-m", "kie.train", "--data", str(data), "--out", str(out),
                          "--epochs", "2", "--batch", "2", "--smoke"], cwd=root, capture_output=True, text=True,
                         timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    assert (out / "config.json").exists() and (out / "kie_meta.json").exists()
    m = kie_model.KIEModel(out)
    preds = m.predict_words([w.text for w in words], [[w.x, w.y, w.right, w.bottom] for w in words],
                            800, r.page_height)
    assert len(preds) == len(words) and all(lab in LABELS for lab, _ in preds)


def _has_transformers():
    try:
        import tokenizers  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_transformers(), reason="transformers not installed")
def test_lilt_tokenizer_config_naming_layoutlmv3_still_encodes(tmp_path):
    """LiLT's hub config names LayoutLMv3's tokenizer, which refuses words
    without its own boxes ("You must provide corresponding bounding boxes").
    load_tokenizer must fall back to RoBERTa on the same vocabulary."""
    from tokenizers import ByteLevelBPETokenizer, processors
    tk = ByteLevelBPETokenizer(add_prefix_space=True)
    tk.train_from_iterator(["TOTAL PAYABLE RM 45.50", "KEDAI MAJU SDN BHD"] * 50, vocab_size=300,
                           special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    tk._tokenizer.post_processor = processors.RobertaProcessing(
        ("</s>", tk.token_to_id("</s>")), ("<s>", tk.token_to_id("<s>")), add_prefix_space=True)
    tk.save_model(str(tmp_path))
    tk.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LayoutLMv3Tokenizer", "model_max_length": 512, "bos_token": "<s>",
        "eos_token": "</s>", "cls_token": "<s>", "sep_token": "</s>", "pad_token": "<pad>",
        "unk_token": "<unk>", "mask_token": "<mask>", "add_prefix_space": True}))
    tok = kie_model.load_tokenizer(tmp_path)
    assert "LayoutLMv3" not in type(tok).__name__
    wins = kie_model.encode(tok, ["TOTAL", "PAYABLE", "45.50"], [[0, 0, 9, 9], [10, 0, 19, 9], [20, 0, 29, 9]],
                            [1, 2, 3])
    assert len(wins) == 1 and wins[0]["bbox"][0] == kie_model.CLS_BOX
    assert [l for l in wins[0]["labels"] if l != -100] == [1, 2, 3]


def test_a_model_value_inside_the_rules_value_never_replaces_it(fake_model):
    """The folio prints the logo "HYATT REGENCY RESORT" above the name "HYATT
    REGENCY KUANTAN RESORT". A model sure of the shorter logo text must not
    replace the full name the rules read."""
    from tests.test_items import _hyatt_rows
    fake_model([("SUPPLIER_NAME", "HYATT REGENCY RESORT", 0.97)])
    p = extract_all(build(_hyatt_rows(), page_width=1040))
    assert p["fields"]["supplier_name"]["value"] == "HYATT REGENCY KUANTAN RESORT"
    assert p["kie"]["disagree"]


def test_a_model_value_not_printed_on_the_page_is_rejected(fake_model):
    fake_model([("SUPPLIER_TIN", "C20880050010", 0.99)])
    p = extract_all(build(_rows(), page_width=800))
    assert p["fields"]["tin"]["value"] is None and p["kie"]["rejected"][0]["model"] == "C20880050010"


def test_a_model_value_that_is_only_part_of_the_rules_value_keeps_the_whole(fake_model):
    fake_model([("SUPPLIER_NAME", "THUNDER MATCH", 0.99)])
    p = extract_all(build(_rows(), page_width=800))
    assert p["fields"]["supplier_name"]["value"] == "THUNDER MATCH TECHNOLOGY SDN BHD"


def test_the_layout_model_cannot_give_the_buyers_phone_to_the_supplier():
    """A model trained on shop receipts reads a phone near the top as the shop's."""
    from app import kie_model
    from app.extract import extract_all
    from tests.helpers import build, right

    class Model:
        version = "test"
        def predict_result(self, result):
            return [("SUPPLIER_PHONE", "+123-456-7891", 0.97, [])]

    r = build([[("Billed to:", 93), ("Invoice No. 12378", 700)], [("Marcus Lee", 93)], [("+123-456-7891", 93)],
               [("Item", 90), ("Quantity", 460), ("Unit Price", 600), ("Total", 805)],
               [("Linen Shirt", 90), ("2", 465), ("$95", 598), right("$190", 860)],
               [("Total", 600), right("$190", 860)]], page_width=990)
    kie_model.set_kie_model(Model())
    try:
        p = extract_all(r)
    finally:
        kie_model.set_kie_model(None)
    assert p["fields"]["supplier_phone"]["value"] is None
    assert p["fields"]["buyer_phone"]["value"] == "+123-456-7891"
    assert any(x["field"] == "supplier_phone" for x in p["kie"]["rejected"])
