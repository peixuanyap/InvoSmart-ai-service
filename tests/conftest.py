"""
Every test runs in isolation from the machine it runs on:

  * no trained layout model (models/kie) and no LLM, unless a test installs a
    fake one itself (kie_model.set_kie_model / llm.set_llm), so the rules are
    tested as rules and the results do not change once you train a model;
  * its own empty learning store, snapshots and training-record folder, so
    tests never read your real learned layouts or write into data/ or kie/data/.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    from app import kie_model, llm, memory
    monkeypatch.setenv("KIE_DISABLE", "1")
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.setenv("LEARNING_STORE", str(tmp_path / "store" / "learning.json"))
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "store" / "snapshots"))
    monkeypatch.setenv("KIE_OWN_DIR", str(tmp_path / "store" / "own"))
    kie_model.set_kie_model(None)
    llm.set_llm(None)
    llm.set_choice(None)
    old_store = memory._store
    memory._store = memory.LearningStore(tmp_path / "store" / "learning.json",
                                         tmp_path / "store" / "corrections.jsonl")
    yield
    kie_model.set_kie_model(None)
    llm.set_llm(None)
    llm.set_choice(None)
    memory._store = old_store
