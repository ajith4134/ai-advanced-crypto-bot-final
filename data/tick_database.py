"""
Tick-Level Database
=====================
Stores every Binance aggTrade tick for the top symbols.
Enables millisecond-resolution backtesting and microstructure feature extraction.

Why aggTrades (not raw trades):
  Binance aggregates trades at the same price in the same millisecond.
  aggTrades reduce volume by ~10x while preserving all price/direction info.
  Each aggTrade has: timestamp (ms), price, qty, isBuyerMaker.

Architecture:
  - WebSocket subscriber: one combined stream for N symbols
    wss://fstream.binance.com/stream?streams=btcusdt@aggTrade/ethusdt@aggTrade/...
  - Buffer: 200 ticks in-memory, flush to SQLite every 2s (batch inserts = fast)
  - Storage: storage/ticks/ticks.db (SQLite, WAL mode)
  - Retention: auto-purge ticks older than 48h to cap disk usage
  - Index: (symbol, ts) for fast range queries

Disk estimate: top 10 symbols × ~15 aggTrades/s avg × 86400s × 32 bytes ≈ 400MB/day
Retention 48h = ~800MB total.

Query interface:
  get_ticks(symbol, start_ms, end_ms)   → list of (ts, price, qty, side) tuples
  get_ohlcv_from_ticks(symbol, tf_ms)   → OHLCV DataFrame at any resolution
  get_cvd(symbol, window_ms)            → Cumulative Volume Delta
  get_trade_imbalance(symbol, window_ms)→ buy/sell volume ratio
"""
import os
import sqlite3
import threading
import time
import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger("tick_db")

_DB_DIR  = Path("storage/ticks")
_DB_PATH = _DB_DIR / "ticks.db"
_DB_DIR.mkdir(parents=True, exist_ok=True)

_RETENTION_HOURS = 48     # keep 48h of raw ticks
_BATCH_SIZE      = 500    # GCP: larger batches reduce write overhead
_FLUSH_INTERVAL  = 2.0    # seconds between forced flushes
_MAX_SYMBOLS     = 20     # GCP 16 GB RAM: track more symbols

# Top symbols to track (updated by scanner)
_DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "ADAUSDT", "AVAXUSDT", "DOGEUSDT",
    "LINKUSDT", "DOTUSDT",
]


# ── Database ───────────────────────────────────────────────────────────────────

class TickDatabase:
    """
    SQLite tick store with batch writes and automatic retention management.
    Thread-safe via write lock.
    """

    def __init__(self, db_path: Path = _DB_PATH):
        self._db_path  = db_path
        self._lock     = threading.Lock()
        self._conn:    Optional[sqlite3.Connection] = None
        self._connect()
        self._create_schema()

    def _connect(self) -> None:
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            timeout=10,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA cache_size=-131072")  # 128 MB cache — GCP 16 GB RAM
        self._conn.execute("PRAGMA temp_store=MEMORY")

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS ticks (
                    id     INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT    NOT NULL,
                    ts     INTEGER NOT NULL,
                    price  REAL    NOT NULL,
                    qty    REAL    NOT NULL,
                    side   INTEGER NOT NULL
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sym_ts ON ticks (symbol, ts)"
            )
            self._conn.commit()

    def insert_batch(self, rows: List[Tuple]) -> None:
        """
        Insert a batch of (symbol, ts_ms, price, qty, side) tuples.
        side: 1=buy (taker buy), -1=sell (taker sell).
        """
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT INTO ticks (symbol, ts, price, qty, side) VALUES (?,?,?,?,?)",
                rows,
            )
            self._conn.commit()

    def get_ticks(self, symbol: str,
                  start_ms: int, end_ms: int) -> List[Tuple]:
        """
        Return (ts, price, qty, side) tuples for symbol in [start_ms, end_ms].
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT ts, price, qty, side FROM ticks "
                "WHERE symbol=? AND ts>=? AND ts<=? ORDER BY ts ASC",
                (symbol, start_ms, end_ms),
            )
            return cur.fetchall()

    def get_tick_count(self, symbol: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM ticks WHERE symbol=?", (symbol,))
            return cur.fetchone()[0]

    def purge_old_ticks(self, retention_hours: int = _RETENTION_HOURS) -> int:
        """Delete ticks older than retention_hours. Returns rows deleted."""
        cutoff_ms = int((time.time() - retention_hours * 3600) * 1000)
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM ticks WHERE ts < ?", (cutoff_ms,))
            self._conn.commit()
            return cur.rowcount

    def get_db_size_mb(self) -> float:
        try:
            return os.path.getsize(str(self._db_path)) / 1_048_576
        except OSError:
            return 0.0

    def get_symbols(self) -> List[str]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT DISTINCT symbol FROM ticks ORDER BY symbol")
            return [r[0] for r in cur.fetchall()]


# ── Query interface ────────────────────────────────────────────────────────────

class TickQuery:
    """
    High-level queries on tick data for strategy development and backtesting.
    """

    def __init__(self, db: TickDatabase):
        self._db = db

    def get_ohlcv_from_ticks(self, symbol: str,
                              bar_size_ms: int = 60_000,
                              lookback_ms: int = 3_600_000) -> pd.DataFrame:
        """
        Build OHLCV bars at any resolution from raw ticks.

        Args:
            symbol:       trading pair
            bar_size_ms:  bar duration in milliseconds (default 1m = 60_000)
            lookback_ms:  how far back to look (default 1h = 3_600_000)

        Returns:
            DataFrame with columns: open, high, low, close, volume,
                                    buy_vol, sell_vol, trade_count, cvd
        """
        now_ms   = int(time.time() * 1000)
        start_ms = now_ms - lookback_ms
        ticks    = self._db.get_ticks(symbol, start_ms, now_ms)

        if not ticks:
            return pd.DataFrame()

        # Bin ticks into bars
        ts_arr    = np.array([t[0] for t in ticks], dtype=np.int64)
        price_arr = np.array([t[1] for t in ticks], dtype=np.float64)
        qty_arr   = np.array([t[2] for t in ticks], dtype=np.float64)
        side_arr  = np.array([t[3] for t in ticks], dtype=np.int8)

        bar_ids   = ts_arr // bar_size_ms
        bar_start = bar_ids * bar_size_ms

        rows = []
        for bar_id in np.unique(bar_ids):
            mask       = bar_ids == bar_id
            bar_prices = price_arr[mask]
            bar_qtys   = qty_arr[mask]
            bar_sides  = side_arr[mask]
            bar_ts     = int(bar_id * bar_size_ms)

            buy_vol  = float(np.sum(bar_qtys[bar_sides == 1]))
            sell_vol = float(np.sum(bar_qtys[bar_sides == -1]))
            rows.append({
                "ts":          bar_ts,
                "open":        float(bar_prices[0]),
                "high":        float(np.max(bar_prices)),
                "low":         float(np.min(bar_prices)),
                "close":       float(bar_prices[-1]),
                "volume":      float(np.sum(bar_qtys)),
                "buy_vol":     buy_vol,
                "sell_vol":    sell_vol,
                "trade_count": int(np.sum(mask)),
                "cvd":         float(buy_vol - sell_vol),
            })

        df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
        df["cumulative_cvd"] = df["cvd"].cumsum()
        return df

    def get_cvd(self, symbol: str, window_ms: int = 300_000) -> float:
        """
        Cumulative Volume Delta over last window_ms milliseconds.
        Positive = more buy volume than sell volume.
        """
        now_ms   = int(time.time() * 1000)
        start_ms = now_ms - window_ms
        ticks    = self._db.get_ticks(symbol, start_ms, now_ms)

        if not ticks:
            return 0.0

        buy_vol  = sum(qty for _, _, qty, side in ticks if side == 1)
        sell_vol = sum(qty for _, _, qty, side in ticks if side == -1)
        return float(buy_vol - sell_vol)

    def get_trade_imbalance(self, symbol: str, window_ms: int = 60_000) -> float:
        """
        Buy/sell volume ratio: (buy - sell) / (buy + sell).
        Range: -1 (all sells) to +1 (all buys). 0 = balanced.
        """
        now_ms   = int(time.time() * 1000)
        start_ms = now_ms - window_ms
        ticks    = self._db.get_ticks(symbol, start_ms, now_ms)

        if not ticks:
            return 0.0

        buy_vol  = sum(qty for _, _, qty, side in ticks if side == 1)
        sell_vol = sum(qty for _, _, qty, side in ticks if side == -1)
        total    = buy_vol + sell_vol
        return float((buy_vol - sell_vol) / total) if total > 0 else 0.0

    def get_microstructure_features(self, symbol: str) -> Dict:
        """
        Extract all microstructure features for the current moment.
        Used by ml/features.py and selector.py.
        """
        return {
            "tick_cvd_5m":        self.get_cvd(symbol, 300_000),
            "tick_cvd_1m":        self.get_cvd(symbol, 60_000),
            "tick_imbalance_1m":  self.get_trade_imbalance(symbol, 60_000),
            "tick_imbalance_5m":  self.get_trade_imbalance(symbol, 300_000),
            "tick_count_1m":      len(self._db.get_ticks(
                                      symbol,
                                      int(time.time() * 1000) - 60_000,
                                      int(time.time() * 1000))),
        }


# ── WebSocket aggTrade subscriber ──────────────────────────────────────────────

class TickSubscriber:
    """
    Subscribes to Binance futures aggTrade streams for a list of symbols.
    Uses a single combined WebSocket stream for efficiency.
    Buffers ticks and flushes to TickDatabase in batches.
    """

    def __init__(self, db: TickDatabase, symbols: List[str] = None):
        self._db       = db
        self._symbols  = [s.lower() for s in (symbols or _DEFAULT_SYMBOLS)[:_MAX_SYMBOLS]]
        self._buffer:  deque = deque(maxlen=10_000)
        self._running  = False
        self._thread:  Optional[threading.Thread] = None
        self._flush_thread: Optional[threading.Thread] = None
        self._last_flush   = time.time()
        self._total_ticks  = 0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._ws_loop, daemon=True, name="tick-ws")
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True, name="tick-flush")
        self._thread.start()
        self._flush_thread.start()
        log.info(f"Tick subscriber started — {len(self._symbols)} symbols: "
                 f"{[s.upper() for s in self._symbols[:5]]}...")

    def stop(self) -> None:
        self._running = False

    def update_symbols(self, symbols: List[str]) -> None:
        """Hot-update tracked symbols (reconnects WebSocket)."""
        new = [s.lower() for s in symbols[:_MAX_SYMBOLS]]
        if set(new) != set(self._symbols):
            self._symbols = new
            self._running = False
            time.sleep(1)
            self._running = True
            self._thread = threading.Thread(
                target=self._ws_loop, daemon=True, name="tick-ws")
            self._thread.start()

    def _build_stream_url(self) -> str:
        streams = "/".join(f"{s}@aggTrade" for s in self._symbols)
        return f"wss://fstream.binance.com/stream?streams={streams}"

    def _ws_loop(self) -> None:
        import websocket

        def on_message(ws, raw):
            try:
                wrapper = json.loads(raw)
                data    = wrapper.get("data", wrapper)
                if data.get("e") != "aggTrade":
                    return
                symbol = data["s"].upper()
                ts     = int(data["T"])               # trade timestamp ms
                price  = float(data["p"])
                qty    = float(data["q"])
                # isBuyerMaker=True means seller is taker (sell order hit bid)
                side   = -1 if data.get("m", False) else 1
                self._buffer.append((symbol, ts, price, qty, side))
                self._total_ticks += 1
            except Exception:
                pass

        def on_error(ws, err):
            log.debug(f"Tick WS error: {err}")

        def on_close(ws, code, msg):
            log.debug(f"Tick WS closed (code={code})")

        def on_open(ws):
            log.info(f"Tick WS connected — {len(self._symbols)} aggTrade streams")

        while self._running:
            try:
                ws = websocket.WebSocketApp(
                    self._build_stream_url(),
                    on_message=on_message,
                    on_error=on_error,
                    on_close=on_close,
                    on_open=on_open,
                )
                ws.run_forever(ping_interval=30, ping_timeout=10, reconnect=5)
            except Exception as e:
                log.debug(f"Tick WS connection error: {e}")
            if self._running:
                time.sleep(5)

    def _flush_loop(self) -> None:
        """Periodically flush the tick buffer to SQLite."""
        while self._running:
            time.sleep(_FLUSH_INTERVAL)
            try:
                self._flush()
            except Exception as e:
                log.debug(f"Tick flush error: {e}")

        # Final flush on stop
        self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        batch = []
        while self._buffer and len(batch) < _BATCH_SIZE * 5:
            batch.append(self._buffer.popleft())
        if batch:
            self._db.insert_batch(batch)

    def get_stats(self) -> Dict:
        return {
            "symbols":      [s.upper() for s in self._symbols],
            "buffer_size":  len(self._buffer),
            "total_ticks":  self._total_ticks,
            "db_size_mb":   self._db.get_db_size_mb(),
            "running":      self._running,
        }


# ── Maintenance: auto-purge old ticks ─────────────────────────────────────────

class TickMaintenance:
    """Background thread that purges old ticks every hour."""

    def __init__(self, db: TickDatabase):
        self._db      = db
        self._running = False

    def start(self) -> None:
        self._running = True
        threading.Thread(
            target=self._purge_loop, daemon=True, name="tick-purge"
        ).start()

    def _purge_loop(self) -> None:
        while self._running:
            time.sleep(3600)   # every hour
            try:
                deleted = self._db.purge_old_ticks(_RETENTION_HOURS)
                size_mb = self._db.get_db_size_mb()
                if deleted > 0:
                    log.info(f"Tick DB: purged {deleted:,} old ticks. "
                             f"DB size: {size_mb:.1f}MB")
            except Exception as e:
                log.debug(f"Tick purge error: {e}")


# ── Module singletons ──────────────────────────────────────────────────────────

_db:         Optional[TickDatabase]   = None
_subscriber: Optional[TickSubscriber] = None
_query:      Optional[TickQuery]      = None
_maint:      Optional[TickMaintenance]= None
_init_lock   = threading.RLock()   # RLock: same thread can re-acquire (prevents nested-lock deadlock)


def get_tick_db() -> TickDatabase:
    global _db
    with _init_lock:
        if _db is None:
            _db = TickDatabase()
    return _db


def get_tick_subscriber() -> TickSubscriber:
    global _subscriber
    with _init_lock:
        if _subscriber is None:
            _subscriber = TickSubscriber(get_tick_db())
    return _subscriber


def get_tick_query() -> TickQuery:
    global _query
    with _init_lock:
        if _query is None:
            _query = TickQuery(get_tick_db())
    return _query


def start_tick_collection(symbols: List[str] = None) -> None:
    """Start full tick collection pipeline (call from main.py)."""
    global _maint
    db   = get_tick_db()
    sub  = get_tick_subscriber()
    if symbols:
        sub.update_symbols(symbols)
    sub.start()

    _maint = TickMaintenance(db)
    _maint.start()

    size_mb = db.get_db_size_mb()
    counts  = {s: db.get_tick_count(s) for s in db.get_symbols()[:5]}
    log.info(f"Tick collection started. DB: {size_mb:.1f}MB, "
             f"existing ticks: {counts}")
