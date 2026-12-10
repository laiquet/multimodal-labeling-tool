"""
SQLite store for the Training Studio.

One database file per workspace (studio.db). The UI process and the detached
training workers use it concurrently, so it runs in WAL mode with a busy
timeout and short transactions.

Migrations are numbered and only ever *add* tables, columns or indexes:
a database created by an older version is upgraded in place and nothing is
dropped or rewritten. Project JSON files of the annotation tool are not
touched by any of this.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_MIGRATIONS: List[str] = [
    # 1: initial schema
    """
    CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT DEFAULT '',
        project_path TEXT DEFAULT '',
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS dataset_versions (
        id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL REFERENCES datasets(id),
        version INTEGER NOT NULL,
        name TEXT DEFAULT '',
        note TEXT DEFAULT '',
        created_at REAL NOT NULL,
        manifest_path TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        num_images INTEGER DEFAULT 0,
        num_instances INTEGER DEFAULT 0,
        classes_json TEXT DEFAULT '[]',
        split_json TEXT DEFAULT '{}',
        stats_json TEXT DEFAULT '{}',
        UNIQUE(dataset_id, version)
    );
    CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT DEFAULT '',
        tags_json TEXT DEFAULT '[]',
        notes TEXT DEFAULT '',
        adapter TEXT NOT NULL,
        task TEXT NOT NULL,
        model_variant TEXT DEFAULT '',
        pretrained TEXT DEFAULT '',
        dataset_version_id TEXT,
        config_json TEXT DEFAULT '{}',
        augment_json TEXT DEFAULT '{}',
        seed INTEGER,
        status TEXT DEFAULT 'created',
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        run_dir TEXT DEFAULT '',
        env_json TEXT DEFAULT '{}',
        hardware_json TEXT DEFAULT '{}',
        best_metrics_json TEXT DEFAULT '{}',
        best_checkpoint TEXT DEFAULT '',
        last_checkpoint TEXT DEFAULT '',
        parent_id TEXT,
        hpo_study_id TEXT
    );
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        experiment_id TEXT,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        priority INTEGER DEFAULT 0,
        device TEXT DEFAULT '',
        pid INTEGER,
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        heartbeat_at REAL,
        progress REAL DEFAULT 0,
        epoch INTEGER DEFAULT 0,
        total_epochs INTEGER DEFAULT 0,
        message TEXT DEFAULT '',
        error TEXT DEFAULT '',
        cancel_requested INTEGER DEFAULT 0,
        resume INTEGER DEFAULT 0,
        payload_json TEXT DEFAULT '{}',
        result_json TEXT DEFAULT '{}',
        log_path TEXT DEFAULT ''
    );
    CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
    CREATE TABLE IF NOT EXISTS epoch_metrics (
        experiment_id TEXT NOT NULL,
        epoch INTEGER NOT NULL,
        metrics_json TEXT NOT NULL,
        created_at REAL NOT NULL,
        PRIMARY KEY (experiment_id, epoch)
    );
    CREATE TABLE IF NOT EXISTS resource_samples (
        job_id TEXT NOT NULL,
        t REAL NOT NULL,
        sample_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_res_job ON resource_samples(job_id, t);
    CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        adapter TEXT NOT NULL,
        task TEXT NOT NULL,
        architecture TEXT DEFAULT '',
        origin TEXT DEFAULT 'fine-tuned',
        checkpoint_path TEXT NOT NULL,
        sha256 TEXT DEFAULT '',
        size_bytes INTEGER DEFAULT 0,
        experiment_id TEXT,
        dataset_version_id TEXT,
        metrics_json TEXT DEFAULT '{}',
        classes_json TEXT DEFAULT '[]',
        status TEXT DEFAULT 'staged',
        license TEXT DEFAULT '',
        preprocessing_json TEXT DEFAULT '{}',
        trusted INTEGER DEFAULT 1,
        notes TEXT DEFAULT '',
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS evaluations (
        id TEXT PRIMARY KEY,
        model_id TEXT,
        dataset_version_id TEXT,
        split TEXT,
        kind TEXT,
        created_at REAL NOT NULL,
        metrics_json TEXT DEFAULT '{}',
        params_json TEXT DEFAULT '{}',
        details_path TEXT DEFAULT ''
    );
    CREATE TABLE IF NOT EXISTS exports (
        id TEXT PRIMARY KEY,
        model_id TEXT,
        format TEXT,
        path TEXT DEFAULT '',
        params_json TEXT DEFAULT '{}',
        status TEXT DEFAULT '',
        message TEXT DEFAULT '',
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS templates (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        adapter TEXT NOT NULL,
        task TEXT NOT NULL,
        config_json TEXT DEFAULT '{}',
        augment_json TEXT DEFAULT '{}',
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS hpo_studies (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        experiment_id TEXT,
        objective TEXT,
        direction TEXT,
        status TEXT DEFAULT 'created',
        space_json TEXT DEFAULT '{}',
        best_json TEXT DEFAULT '{}',
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS hpo_trials (
        study_id TEXT NOT NULL,
        number INTEGER NOT NULL,
        params_json TEXT DEFAULT '{}',
        value REAL,
        state TEXT,
        metrics_json TEXT DEFAULT '{}',
        created_at REAL NOT NULL,
        PRIMARY KEY (study_id, number)
    );
    """,
]

JSON_COLUMNS = {
    "classes_json", "split_json", "stats_json", "tags_json", "config_json", "augment_json",
    "env_json", "hardware_json", "best_metrics_json", "payload_json", "result_json",
    "metrics_json", "sample_json", "preprocessing_json", "params_json", "space_json", "best_json",
}


def json_safe(v: Any) -> Any:
    """Recursively turn NaN/inf into None and numpy scalars/arrays into Python values (strict JSON)."""
    import math
    if isinstance(v, dict):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        return json_safe(v.tolist())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


class StudioDB:
    """Thin, thread-safe wrapper around one SQLite file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.migrate()

    # -- connections ------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self):
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    @contextmanager
    def transaction(self):
        conn = self._conn()
        for attempt in range(20):
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or attempt == 19:
                    raise
                time.sleep(0.1 * (attempt + 1))
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    # -- migrations -------------------------------------------------------
    def schema_version(self) -> int:
        conn = self._conn()
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL)")
        row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        return int(row[0] or 0)

    def migrate(self):
        current = self.schema_version()
        for number, sql in enumerate(SCHEMA_MIGRATIONS, start=1):
            if number <= current:
                continue
            with self.transaction() as conn:
                for statement in [s.strip() for s in sql.split(";") if s.strip()]:
                    conn.execute(statement)
                conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                             (number, time.time()))

    # -- generic helpers --------------------------------------------------
    @staticmethod
    def _encode(values: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in values.items():
            if k in JSON_COLUMNS and not isinstance(v, str):
                v = json.dumps(json_safe(v), default=str, allow_nan=False)
            out[k] = v
        return out

    @staticmethod
    def decode(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        d = dict(row)
        for k in list(d):
            if k in JSON_COLUMNS and isinstance(d[k], str):
                try:
                    d[k[:-5]] = json.loads(d[k]) if d[k] else None
                except json.JSONDecodeError:
                    d[k[:-5]] = None
        return d

    def insert(self, table: str, values: Dict[str, Any]):
        values = self._encode(values)
        cols = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        with self.transaction() as conn:
            conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(values.values()))

    def upsert(self, table: str, values: Dict[str, Any]):
        values = self._encode(values)
        cols = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        with self.transaction() as conn:
            conn.execute(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({marks})", tuple(values.values()))

    def update(self, table: str, row_id: str, values: Dict[str, Any], key: str = "id"):
        if not values:
            return
        values = self._encode(values)
        sets = ", ".join(f"{k} = ?" for k in values)
        with self.transaction() as conn:
            conn.execute(f"UPDATE {table} SET {sets} WHERE {key} = ?", (*values.values(), row_id))

    def get(self, table: str, row_id: str, key: str = "id") -> Optional[Dict[str, Any]]:
        row = self._conn().execute(f"SELECT * FROM {table} WHERE {key} = ?", (row_id,)).fetchone()
        return self.decode(row)

    def query(self, sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        return [self.decode(r) for r in self._conn().execute(sql, tuple(params)).fetchall()]

    def execute(self, sql: str, params: Iterable[Any] = ()):
        with self.transaction() as conn:
            return conn.execute(sql, tuple(params))
