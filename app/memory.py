"""
Stage 6 — learning from user corrections.

The AI service stays stateless with respect to the business database (Node
owns invoices, users, MyInvois).  What it keeps here is a small, local
LEARNING STORE — the minimum needed so that a correction made once is
applied the next time, without waiting for a retrain:

  * classification memory   normalised description (+ supplier) -> code
  * supplier profiles       supplier name -> confirmed TIN / registration /
                            SST / phone, so a receipt that prints none of
                            them (most do not) still gets the right values
  * correction log          append-only JSONL of every correction, exported
                            as train/data/real_lines.csv for retraining

Storage is a JSON file (LEARNING_STORE=path, default data/learning.json next
to the models) plus data/corrections.jsonl.  Writes are guarded by a lock;
the file is small (thousands of entries) and rewritten atomically.

Node calls POST /corrections whenever the user saves an invoice whose
extracted values were edited — that single call feeds all three stores.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import logging
import threading
import time
from pathlib import Path

from .lexicon import normalise

log = logging.getLogger("invosmart.memory")
_HERE = Path(__file__).resolve().parent
STORE_PATH = Path(os.getenv("LEARNING_STORE", _HERE.parent / "data" / "learning.json"))
LOG_PATH = STORE_PATH.with_name("corrections.jsonl")

FIELD_KEYS_REMEMBERED = ("tin", "registration_no", "sst", "supplier_phone", "supplier_name")


def _uses_db() -> bool:
    from . import persist
    return persist.using_database()


def supplier_key(name: str | None) -> str:
    """Normalise a supplier name to a stable key: lowercase, no punctuation,
    no legal suffixes, so "Caring Pharmacy Sdn. Bhd." == "CARING PHARMACY SDN BHD"."""
    if not name:
        return ""
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    s = re.sub(r"\b(sdn|bhd|berhad|plt|llp|ltd|inc|co|enterprise|trading|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class LearningStore:
    def __init__(self, path: Path = STORE_PATH, log_path: Path = LOG_PATH) -> None:
        self.path = Path(path)
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self.data = {"classification": {}, "suppliers": {}, "fields": {}, "stats": {"corrections": 0},
                     "layouts": {}, "layout_alias": {}, "labels_global": {}}
        self._load()

    # ── persistence ──────────────────────────────────────────────────────
    def _load(self) -> None:
        from . import persist
        if persist.using_database():                   # deployed: the database (persist.py)
            try:
                v = persist.kv_get("learning")
                if v:
                    self.data.update(json.loads(v))
            except Exception as e:
                log.error("Could not load the learning store from the database: %s", e)
            return
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception:
                pass

    def _save(self) -> None:
        from . import persist
        if persist.using_database():
            persist.kv_put("learning", json.dumps(self.data, ensure_ascii=False))
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _log(self, record: dict) -> None:
        from . import persist
        if persist.using_database():
            persist.log_append("corrections", record)
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── recording ────────────────────────────────────────────────────────
    def record(self, payload: dict) -> dict:
        """
        payload = {
          "document_id": "...",                       optional, for traceability
          "supplier_name": "Caring Pharmacy Sdn Bhd", the CONFIRMED supplier name
          "fields": {"tin": {"extracted": null, "corrected": "C1234567890"}, ...},
          "items": [{"description": "TIDACT GEL 20G", "corrected_description": null,
                     "extracted_code": "022", "corrected_code": "022"}, ...]
        }
        Only entries whose corrected value differs from the extracted one are
        treated as corrections; identical values are treated as CONFIRMATIONS
        (they still strengthen memory — a confirmed code is a labelled line).
        """
        supplier = (payload.get("supplier_name") or "").strip()
        fields = payload.get("fields") or {}
        items = payload.get("items") or []
        ts = int(time.time())
        n_corr = n_conf = 0
        with self._lock:
            skey = supplier_key(supplier)
            prof = self.data["suppliers"].setdefault(skey, {"supplier_name": supplier, "count": 0}) if skey else None
            if prof is not None:
                prof["count"] += 1
                prof["supplier_name"] = supplier or prof.get("supplier_name")
            for key, v in fields.items():
                if not isinstance(v, dict):
                    v = {"extracted": None, "corrected": v}
                corrected = v.get("corrected")
                extracted = v.get("extracted")
                if corrected in (None, ""):
                    continue
                changed = str(corrected).strip() != str(extracted or "").strip()
                n_corr += changed
                n_conf += not changed
                if prof is not None and key in FIELD_KEYS_REMEMBERED:
                    prof[key] = str(corrected).strip()
                self._log({"t": ts, "kind": "field", "supplier": supplier, "field": key,
                           "extracted": extracted, "corrected": corrected, "document_id": payload.get("document_id")})
            for it in items:
                desc = (it.get("corrected_description") or it.get("description") or "").strip()
                code = (it.get("corrected_code") or "").strip()
                if not desc or not code:
                    continue
                code = code.zfill(3)
                changed = code != str(it.get("extracted_code") or "").zfill(3)
                n_corr += changed
                n_conf += not changed
                for k in self._class_keys(desc, supplier):
                    entry = self.data["classification"].setdefault(k, {"code": code, "count": 0, "suppliers": []})
                    if entry["code"] != code:
                        # a newer correction overrides an older one
                        entry.update({"code": code, "count": 0, "suppliers": []})
                    entry["count"] += 1
                    entry["updated"] = ts
                    sk = supplier_key(supplier)
                    if sk and sk not in entry.setdefault("suppliers", []):
                        entry["suppliers"].append(sk)
                self._log({"t": ts, "kind": "item", "supplier": supplier, "description": desc,
                           "extracted_code": it.get("extracted_code"), "corrected_code": code,
                           "original_description": it.get("description"), "document_id": payload.get("document_id")})
            self.data["stats"]["corrections"] = self.data["stats"].get("corrections", 0) + n_corr
            self.data["stats"]["confirmations"] = self.data["stats"].get("confirmations", 0) + n_conf
            self._save()
        return {"corrections": n_corr, "confirmations": n_conf}

    @staticmethod
    def _class_keys(desc: str, supplier: str) -> list[str]:
        norm = normalise(desc)
        keys = [norm]
        if supplier:
            keys.insert(0, f"{supplier_key(supplier)}|{norm}")
        return keys

    # ── lookups ──────────────────────────────────────────────────────────
    def lookup_code(self, description: str, supplier_name: str | None = None) -> dict | None:
        """
        Exact match on the normalised description.  The supplier-scoped entry
        always applies.  The GLOBAL entry applies only when no supplier is
        known, or when the same description -> code has been confirmed at
        two or more different suppliers — "MONTHLY FEE" is 010 at a tuition
        centre and 013 at a gym, so one confirmation must not leak across.
        """
        keys = self._class_keys(description, supplier_name or "")
        for k in keys:
            e = self.data["classification"].get(k)
            if not e:
                continue
            scoped = "|" in k
            if scoped or not supplier_name or len(e.get("suppliers", [])) >= 2:
                return {"code": e["code"], "count": e.get("count", 1), "scoped": scoped}
        return None

    def supplier_profile(self, supplier_name: str | None = None, tin: str | None = None) -> dict | None:
        if supplier_name:
            prof = self.data["suppliers"].get(supplier_key(supplier_name))
            if prof:
                return prof
            # fuzzy: a remembered name contained in / containing the OCR name
            sk = supplier_key(supplier_name)
            for k, prof in self.data["suppliers"].items():
                if k and sk and (k in sk or sk in k) and min(len(k), len(sk)) >= 6:
                    return prof
        if tin:
            for prof in self.data["suppliers"].values():
                if prof.get("tin") == tin:
                    return prof
        return None

    def stats(self) -> dict:
        return {
            "classification_entries": len(self.data["classification"]),
            "suppliers": len(self.data["suppliers"]),
            **self.data.get("stats", {}),
            "store": "database (AI_DATABASE_URL)" if _uses_db() else str(self.path),
        }

    def _log_records(self) -> list[dict]:
        from . import persist
        if persist.using_database():
            return persist.log_read("corrections")
        out = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    # ── export for retraining ────────────────────────────────────────────
    def export_real_lines(self) -> str:
        """CSV (description, code, supplier, group) from the correction log — the
        file train_classifier.py merges at 3x weight."""
        rows: dict[tuple[str, str], str] = {}
        for rec in self._log_records():
            if rec.get("kind") == "item" and rec.get("description") and rec.get("corrected_code"):
                rows[(rec["description"], rec.get("supplier") or "")] = rec["corrected_code"]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["description", "code", "supplier", "group"])
        for (desc, sup), code in rows.items():
            w.writerow([desc, code, sup, normalise(desc)])
        return buf.getvalue()


_store: LearningStore | None = None


def get_store() -> LearningStore:
    global _store
    if _store is None:
        _store = LearningStore()
    return _store
