"""
Deployment: the shared secret (AI_SERVICE_TOKEN) and learning kept in Postgres
(AI_DATABASE_URL, app/persist.py).  Run:  python -m pytest -q tests/test_deploy.py

The database tests need a throwaway Postgres database and skip without one:
    AI_TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/ai_test?sslmode=disable
Never point it at the real database: the tests empty the ai_* tables.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import main, persist  # noqa: E402

client = TestClient(main.app)


# ── the shared secret ───────────────────────────────────────────────────────
def test_without_a_token_nothing_is_checked(monkeypatch):
    monkeypatch.delenv("AI_SERVICE_TOKEN", raising=False)
    assert client.get("/llm/options").status_code == 200


def test_with_a_token_every_call_needs_it_except_health(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "s3cret-token")
    assert client.get("/llm/options").status_code == 401
    assert client.get("/llm/options", headers={"X-AI-Token": "wrong"}).status_code == 401
    assert client.post("/extract", files={"file": ("r.png", b"x", "image/png")}).status_code == 401
    assert client.get("/llm/options", headers={"X-AI-Token": "s3cret-token"}).status_code == 200
    assert client.get("/health").status_code == 200                     # the platform's check stays open
    assert "s3cret" not in client.get("/llm/options").text


# ── learning kept in Postgres ───────────────────────────────────────────────
DB = os.getenv("AI_TEST_DATABASE_URL", "")
needs_db = pytest.mark.skipif(not DB, reason="set AI_TEST_DATABASE_URL to a throwaway Postgres database")


@pytest.fixture()
def db(monkeypatch):
    if "test" not in DB.rsplit("/", 1)[-1].split("?")[0]:
        pytest.skip("AI_TEST_DATABASE_URL's database name must contain 'test'")
    monkeypatch.setenv("AI_DATABASE_URL", DB)
    persist._ready_for = None
    with persist._connect() as c:
        c.execute("TRUNCATE ai_kv, ai_log, ai_snapshot")
    yield
    persist._ready_for = None


@needs_db
def test_the_learning_store_survives_a_restart(db, tmp_path):
    from app.memory import LearningStore
    s = LearningStore(tmp_path / "unused.json", tmp_path / "unused.jsonl")
    s.record({"supplier_name": "Perniagaan Hasil Tani Enterprise",
              "fields": {"tin": {"extracted": None, "corrected": "IG12345678090"}}, "items": []})
    assert not (tmp_path / "unused.json").exists()                     # nothing written to disk
    again = LearningStore(tmp_path / "other.json", tmp_path / "other.jsonl")   # a fresh instance = a restart
    assert again.data["suppliers"] == s.data["suppliers"] and again.data["suppliers"]
    assert again.stats()["store"].startswith("database")
    assert any(r.get("corrected") == "IG12345678090" for r in again._log_records())


@needs_db
def test_snapshots_are_kept_and_pruned_in_the_database(db, monkeypatch):
    from app import learning
    from tests.helpers import build
    monkeypatch.setattr(learning, "SNAPSHOT_MAX", 2)
    r = build(["KEDAI CONTOH ENTERPRISE", "TOTAL 30.00"], page_width=800)
    ids = [learning.save_snapshot(r, {"fields": {"total_payable": {"value": "30.00"}}}) for _ in range(3)]
    assert learning.load_snapshot(ids[-1])["values"] == {"total_payable": "30.00"}
    with persist._connect() as c:
        assert c.execute("SELECT COUNT(*) FROM ai_snapshot").fetchone()[0] == 2
    assert learning.load_snapshot("0" * 32) is None


@needs_db
def test_export_writes_the_files_back(db, tmp_path):
    persist.kv_put("learning", json.dumps({"suppliers": {"x": {}}}))
    persist.log_append("corrections", {"kind": "field", "field": "tin"})
    persist.log_append("kie_own", {"id": "own_corr_1", "words": [], "labels": []})
    n = persist.export(tmp_path / "out")
    assert n == {"learning": 1, "corrections": 1, "kie_own": 1}
    assert (tmp_path / "out" / "kie_own" / "own_corr_1.json").exists()


def test_without_a_database_url_files_are_used(monkeypatch, tmp_path):
    monkeypatch.delenv("AI_DATABASE_URL", raising=False)
    from app.memory import LearningStore
    s = LearningStore(tmp_path / "learning.json", tmp_path / "corrections.jsonl")
    s.record({"supplier_name": "Kedai Contoh", "fields": {"tin": {"extracted": None, "corrected": "C20880050010"}}})
    assert (tmp_path / "learning.json").exists() and (tmp_path / "corrections.jsonl").exists()
