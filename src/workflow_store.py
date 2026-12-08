"""Local demo workflows with atomic writes, version checks and an audit trail.

No CSV is modified. No messages, assignments or payouts leave this application.
Only operator decisions and structured photo summaries are stored, not images.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]


def store_path(override=None):
    return str(override or os.environ.get("INSURANCE_WORKFLOW_DB") or ROOT / "data/workflow.sqlite3")


class WorkflowConflict(ValueError):
    """Another operator changed the same record; refresh before saving."""


class WorkflowStore:
    def __init__(self, path=None):
        self.path = store_path(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                    kind TEXT NOT NULL, record_id TEXT NOT NULL, payload TEXT NOT NULL,
                    version INTEGER NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY (kind, record_id)
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                    record_id TEXT NOT NULL, action TEXT NOT NULL, actor TEXT NOT NULL,
                    detail TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self, kind, record_id):
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM records WHERE kind=? AND record_id=?", (kind, record_id)).fetchone()
        return {"payload": json.loads(row["payload"]), "version": row["version"], "updated_at": row["updated_at"]} if row else None

    def all(self, kind):
        with self.connection() as connection:
            rows = connection.execute("SELECT * FROM records WHERE kind=? ORDER BY record_id", (kind,)).fetchall()
        return {row["record_id"]: {"payload": json.loads(row["payload"]), "version": row["version"],
                                    "updated_at": row["updated_at"]} for row in rows}

    def save(self, kind, record_id, payload, action, actor="Демо-оператор", expected_version=None):
        """Save once, atomically with audit; identical retries create no duplicates."""
        if kind not in ("claim", "photo", "contact", "tracker", "billing_dispute", "tariff"):
            raise ValueError("Неизвестный тип записи")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            old = connection.execute("SELECT payload,version FROM records WHERE kind=? AND record_id=?", (kind, record_id)).fetchone()
            version = old["version"] if old else 0
            if old and old["payload"] == encoded:
                return version
            if expected_version is not None and version != expected_version:
                raise WorkflowConflict("Запись уже изменена другим оператором. Обновите данные и повторите действие.")
            connection.execute("INSERT INTO records VALUES (?,?,?,?,?) ON CONFLICT(kind,record_id) DO UPDATE SET "
                               "payload=excluded.payload,version=excluded.version,updated_at=excluded.updated_at",
                               (kind, record_id, encoded, version + 1, now))
            connection.execute("INSERT INTO audit(kind,record_id,action,actor,detail,created_at) VALUES (?,?,?,?,?,?)",
                               (kind, record_id, action, actor, encoded, now))
        return version + 1

    def history(self, kind, record_id):
        with self.connection() as connection:
            rows = connection.execute("SELECT id,action,actor,detail,created_at FROM audit WHERE kind=? AND record_id=? ORDER BY id",
                                      (kind, record_id)).fetchall()
        return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]
