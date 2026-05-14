"""
SQLite memory store — single backing database for all 6 memory tiers.

Schema is created on first use. All tier modules use this store via
get_memory_store(). Connections are per-thread to keep SQLite happy.
"""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from core.logger import get_logger
from ai_civilization.config import MEMORY_DB

log = get_logger("civ.memory.store")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS short_term (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    kind      TEXT NOT NULL,
    content   TEXT NOT NULL,
    tags      TEXT
);
CREATE INDEX IF NOT EXISTS ix_st_kind_ts ON short_term(kind, ts DESC);

CREATE TABLE IF NOT EXISTS episodic (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    importance REAL NOT NULL,
    content    TEXT NOT NULL,
    tags       TEXT
);
CREATE INDEX IF NOT EXISTS ix_ep_kind ON episodic(event_kind);
CREATE INDEX IF NOT EXISTS ix_ep_imp  ON episodic(importance DESC);

CREATE TABLE IF NOT EXISTS semantic (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    rule_text  TEXT NOT NULL UNIQUE,
    conditions TEXT NOT NULL,
    support    INTEGER NOT NULL DEFAULT 1,
    confidence REAL NOT NULL DEFAULT 0.5,
    tags       TEXT
);
CREATE INDEX IF NOT EXISTS ix_sem_conf ON semantic(confidence DESC);

CREATE TABLE IF NOT EXISTS procedural (
    strategy    TEXT NOT NULL,
    regime      TEXT NOT NULL,
    hour_bucket INTEGER NOT NULL,
    n_trades    INTEGER NOT NULL DEFAULT 0,
    win_rate    REAL NOT NULL DEFAULT 0,
    avg_mfe     REAL NOT NULL DEFAULT 0,
    avg_mae     REAL NOT NULL DEFAULT 0,
    avg_pnl     REAL NOT NULL DEFAULT 0,
    last_update TEXT NOT NULL,
    PRIMARY KEY (strategy, regime, hour_bucket)
);

CREATE TABLE IF NOT EXISTS psychological (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             TEXT NOT NULL,
    signature_kind TEXT NOT NULL,
    signature_data TEXT NOT NULL,
    intensity      REAL NOT NULL DEFAULT 0,
    tags           TEXT
);
CREATE INDEX IF NOT EXISTS ix_psy_kind ON psychological(signature_kind);

CREATE TABLE IF NOT EXISTS strategic (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    regime      TEXT NOT NULL,
    composition TEXT NOT NULL,
    sharpe      REAL,
    max_dd      REAL,
    n_trades    INTEGER NOT NULL DEFAULT 0,
    tags        TEXT
);
CREATE INDEX IF NOT EXISTS ix_strat_regime ON strategic(regime);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """Per-thread SQLite connection management for all 6 tiers."""

    def __init__(self):
        self._tls   = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False
        self._ensure_schema()

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._tls, "conn", None)
        if c is not None:
            return c
        c = sqlite3.connect(str(MEMORY_DB), check_same_thread=False, timeout=10.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        self._tls.conn = c
        return c

    def _ensure_schema(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            try:
                conn = self._conn()
                conn.executescript(_SCHEMA)
                conn.commit()
                self._initialized = True
                log.info(f"Memory schema ready at {MEMORY_DB}")
            except Exception as e:
                log.error(f"Memory schema init failed: {e}")
                raise

    # ── Generic helpers (tier modules wrap these with semantics) ─────────────

    def insert(self, table: str, **fields) -> int:
        cols = ", ".join(fields.keys())
        qs   = ", ".join("?" for _ in fields)
        vals = list(fields.values())
        cur = self._conn().execute(
            f"INSERT INTO {table} ({cols}) VALUES ({qs})", vals
        )
        self._conn().commit()
        return cur.lastrowid

    def upsert_procedural(
        self, strategy: str, regime: str, hour_bucket: int,
        n_trades: int, win_rate: float, avg_mfe: float,
        avg_mae: float, avg_pnl: float,
    ) -> None:
        self._conn().execute(
            """
            INSERT INTO procedural
              (strategy, regime, hour_bucket, n_trades, win_rate, avg_mfe, avg_mae, avg_pnl, last_update)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(strategy, regime, hour_bucket) DO UPDATE SET
              n_trades=excluded.n_trades,
              win_rate=excluded.win_rate,
              avg_mfe=excluded.avg_mfe,
              avg_mae=excluded.avg_mae,
              avg_pnl=excluded.avg_pnl,
              last_update=excluded.last_update
            """,
            (strategy, regime, hour_bucket, n_trades, win_rate,
             avg_mfe, avg_mae, avg_pnl, _now_iso()),
        )
        self._conn().commit()

    def upsert_semantic(
        self, rule_text: str, conditions: dict,
        support_inc: int = 1, new_confidence: Optional[float] = None,
        tags: str = "",
    ) -> None:
        cond_json = json.dumps(conditions, sort_keys=True)
        self._conn().execute(
            """
            INSERT INTO semantic (ts, rule_text, conditions, support, confidence, tags)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(rule_text) DO UPDATE SET
              support    = support + excluded.support,
              confidence = COALESCE(?, confidence),
              conditions = excluded.conditions
            """,
            (_now_iso(), rule_text, cond_json, support_inc,
             new_confidence if new_confidence is not None else 0.5,
             tags, new_confidence),
        )
        self._conn().commit()

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        rows = self._conn().execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._conn().execute(sql, params)
        self._conn().commit()

    def count(self, table: str) -> int:
        row = self._conn().execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"]) if row else 0


_singleton: Optional[MemoryStore] = None
_singleton_lock = threading.Lock()


def get_memory_store() -> MemoryStore:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = MemoryStore()
    return _singleton


def now_iso() -> str:
    return _now_iso()
