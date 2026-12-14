"""Similarity ranking for suggestions (app/similar.py)."""
from fastapi.testclient import TestClient

from app.main import app
from app.similar import normalise_name, rank

ITEMS = ["Monthly office cleaning", "DELL LATITUDE 5440 LAPTOP", "A4 paper 80gsm (ream)", "Grab ride to client"]


def test_items_match_despite_different_wording():
    r = rank("dell notebook latitude", ITEMS, "item")
    assert r["matches"][0]["index"] == 1
    assert "classifier" in r["method"]


def test_unrelated_text_matches_nothing():
    assert rank("zzzz qqqq", ITEMS, "item")["matches"] == []


def test_names_ignore_legal_suffixes_and_punctuation():
    assert normalise_name("PUBLIC BANK BHD.") == normalise_name("Public Bank Berhad") == "public bank"
    names = ["Public Bank Berhad", "Maju Jaya Enterprise", "Syarikat Ah Seng"]
    r = rank("PUBLIC BANK BHD - KL MAIN", names, "name")
    assert r["matches"][0]["index"] == 0 and r["matches"][0]["score"] >= 0.6


def test_a_typo_still_finds_the_client():
    r = rank("Maju Jya Ent.", ["Public Bank Berhad", "Maju Jaya Enterprise"], "name")
    assert r["matches"][0]["index"] == 1


def test_the_endpoint():
    c = TestClient(app)
    r = c.post("/similar", json={"query": "office cleaning", "candidates": ITEMS, "kind": "item"})
    assert r.status_code == 200 and r.json()["matches"][0]["index"] == 0
    assert c.post("/similar", json={"query": "x", "candidates": "nope"}).status_code == 400


def test_same_category_different_words():
    """'notebook' shares no word with 'laptop'; the classifier puts both in 003."""
    r = rank("dell notebook", ITEMS + ["Lenovo ThinkPad"], "item")
    assert r["matches"][0]["index"] == 1                       # the Dell laptop first
    assert "category" in r["method"]


def test_others_category_does_not_link_unrelated_items():
    r = rank("office cleaning", ITEMS, "item")
    assert [m["index"] for m in r["matches"]] == [0]           # not the paper or the ride
