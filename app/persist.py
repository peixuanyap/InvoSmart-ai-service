"""
Where the ai-service keeps what it learns: local files (default) or Postgres.

Locally nothing changes: data/learning.json, data/corrections.jsonl,
data/snapshots/ and kie/data/own/ as before.

Deployed (Cloud Run), local files are wiped whenever the service restarts or
scales to zero, so "learns from your corrections" would keep forgetting. With
AI_DATABASE_URL set (a Postgres connection string, e.g. the same Supabase
database the backend uses), the same data goes into three tables instead:

    ai_kv        key -> text       the learning store (learning.json)
    ai_log       stream, record    corrections.jsonl ("corrections") and the
                                   layout model's own training records ("kie_own")
    ai_snapshot  id -> text        page snapshots for point-to-correct

The tables are created on first use. Everything is JSON text, so a database
copy can be turned back into the files (python -m app.persist export).

Run ONE instance of the service (Cloud Run --max-instances=1): the learning
store is loaded once and saved whole, so two instances would overwrite each
other's learning.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

log = logging.getLogger("invosmart.persist")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_kv (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS ai_log (
    id         BIGSERIAL PRIMARY KEY,
    stream     TEXT NOT NULL,
    record     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ai_log_stream ON ai_log (stream, id);
CREATE TABLE IF NOT EXISTS ai_snapshot (
    id         TEXT PRIMARY KEY,
    data       TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_lock = threading.Lock()
_ready_for: str | None = None


def database_url() -> str:
    return (os.getenv("AI_DATABASE_URL") or "").strip().strip("\"'")


def using_database() -> bool:
    return bool(database_url())


def _connect():
    """A connection for one operation. Few operations per request (a save
    after a correction, a snapshot per read), so no pool is needed."""
    global _ready_for
    import psycopg                                    # only needed when a database is used
    url = database_url()
    # sslmode=require unless the string says otherwise (Supabase needs SSL).
    kwargs = {} if "sslmode=" in url else {"sslmode": os.getenv("AI_DB_SSLMODE", "require")}
    conn = psycopg.connect(url, autocommit=True, connect_timeout=10, prepare_threshold=None, **kwargs)
    if _ready_for != url:
        with _lock:
            if _ready_for != url:
                conn.execute(_SCHEMA)
                _ready_for = url
    return conn


# ── key -> text (the learning store) ────────────────────────────────────────
def kv_get(key: str) -> str | None:
    with _connect() as c:
        row = c.execute("SELECT value FROM ai_kv WHERE key = %s", (key,)).fetchone()
        return row[0] if row else None


def kv_put(key: str, value: str) -> None:
    with _connect() as c:
        c.execute("INSERT INTO ai_kv (key, value, updated_at) VALUES (%s, %s, NOW()) "
                  "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()", (key, value))


# ── append-only logs ────────────────────────────────────────────────────────
def log_append(stream: str, record: dict) -> None:
    with _connect() as c:
        c.execute("INSERT INTO ai_log (stream, record) VALUES (%s, %s)",
                  (stream, json.dumps(record, ensure_ascii=False)))


def log_read(stream: str) -> list[dict]:
    with _connect() as c:
        rows = c.execute("SELECT record FROM ai_log WHERE stream = %s ORDER BY id", (stream,)).fetchall()
    out = []
    for (r,) in rows:
        try:
            out.append(json.loads(r))
        except ValueError:
            continue
    return out


# ── page snapshots ──────────────────────────────────────────────────────────
def snapshot_put(sid: str, snap: dict, keep: int, days: int) -> None:
    with _connect() as c:
        c.execute("INSERT INTO ai_snapshot (id, data) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                  (sid, json.dumps(snap, ensure_ascii=False)))
        # The same limits as the folder: the newest `keep`, none older than `days`.
        c.execute("DELETE FROM ai_snapshot WHERE created_at < NOW() - make_interval(days => %s)", (days,))
        c.execute("DELETE FROM ai_snapshot WHERE id IN (SELECT id FROM ai_snapshot "
                  "ORDER BY created_at DESC OFFSET %s)", (keep,))


def snapshot_get(sid: str) -> dict | None:
    with _connect() as c:
        row = c.execute("SELECT data FROM ai_snapshot WHERE id = %s", (sid,)).fetchone()
    return json.loads(row[0]) if row else None


# ── a copy as files (for retraining the layout model on your PC) ────────────
def export(to: Path) -> dict:
    """Writes learning.json, corrections.jsonl and kie_own/*.json under `to`."""
    to.mkdir(parents=True, exist_ok=True)
    n = {"learning": 0, "corrections": 0, "kie_own": 0}
    v = kv_get("learning")
    if v:
        (to / "learning.json").write_text(v, encoding="utf-8")
        n["learning"] = 1
    with (to / "corrections.jsonl").open("w", encoding="utf-8") as f:
        for r in log_read("corrections"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n["corrections"] += 1
    own = to / "kie_own"
    own.mkdir(exist_ok=True)
    for r in log_read("kie_own"):
        if r.get("id"):
            (own / f"{r['id']}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
            n["kie_own"] += 1
    return n


if __name__ == "__main__":                            # python -m app.persist export [folder]
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "export":
        if not using_database():
            sys.exit("Set AI_DATABASE_URL to the database to export from.")
        dest = Path(sys.argv[2] if len(sys.argv) > 2 else f"export-{time.strftime('%Y%m%d-%H%M')}")
        print(export(dest), "->", dest.resolve())
    else:
        print("usage: python -m app.persist export [folder]")
