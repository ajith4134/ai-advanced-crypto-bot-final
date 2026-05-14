"""
Database manager: session factory, CRUD helpers, and schema creation.
All function signatures match exactly what the trading modules call.
"""
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Optional, List, Dict, Any

from sqlalchemy import create_engine, event, func
from sqlalchemy.orm import sessionmaker, Session

from database.models import (Base, Trade, TradeSnapshot, TrainingRecord,
                              ModelPerformance, StrategyPerformance,
                              SentimentSnapshot, DailyPerformance)
from core.logger import get_logger

log = get_logger("database")

_BASE_DIR   = Path(__file__).parent.parent
_DB_PATH    = _BASE_DIR / "storage" / "trading_bot.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_engine = create_engine(
    f"sqlite:///{_DB_PATH}",
    connect_args={
        "check_same_thread": False,
        "timeout": 30,          # sqlite3 driver-level retry for 30s before raising
    },
    echo=False,
    pool_pre_ping=True,
)

@event.listens_for(_engine, "connect")
def _set_sqlite_pragmas(dbapi_conn, _connection_record):
    """Enable WAL mode and tune SQLite for concurrent multi-threaded access."""
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")      # readers never block writers
    cur.execute("PRAGMA busy_timeout=30000")    # retry writes for 30s before giving up
    cur.execute("PRAGMA synchronous=NORMAL")    # safe + faster than FULL
    cur.execute("PRAGMA cache_size=10000")      # 10 MB page cache
    cur.execute("PRAGMA wal_autocheckpoint=1000")  # checkpoint every 1000 pages
    cur.close()

_SessionFactory = sessionmaker(bind=_engine, autocommit=False, autoflush=False)


def init_db() -> None:
    Base.metadata.create_all(_engine)
    _migrate_schema()
    log.info(f"Database initialized at {_DB_PATH}")


def _migrate_schema() -> None:
    """
    Safe incremental schema migrations using raw SQL ALTER TABLE.
    SQLAlchemy create_all() only creates NEW tables — it never adds columns to
    existing tables. This function adds any missing columns without data loss.
    Each ALTER TABLE is wrapped in try/except so it silently skips columns
    that already exist (SQLite doesn't support IF NOT EXISTS on columns).
    """
    migrations = [
        # TrainingRecord: capital allocation fields added for CapitalBrain
        ("training_records", "capital_usdt",     "REAL    DEFAULT 0.0"),
        ("training_records", "leverage",          "INTEGER DEFAULT 1"),
        ("training_records", "duration_minutes",  "INTEGER DEFAULT 0"),
        ("training_records", "trade_type",        "TEXT    DEFAULT 'standard'"),
        # Data quality: 'legacy' = pre-fix buggy era, 'clean' = post-fix session
        # All existing records get 'legacy' default; new records use 'clean'
        ("training_records", "data_quality",      "TEXT    DEFAULT 'legacy'"),
        # Trade: extra tracking fields
        ("trades", "max_drawdown_pct",  "REAL    DEFAULT 0.0"),
        ("trades", "recovery_bars",     "INTEGER DEFAULT -1"),
        # Peak P&L tracking (USDT amounts, updated live every price tick)
        ("trades", "peak_profit_usdt",  "REAL    DEFAULT 0.0"),
        ("trades", "peak_loss_usdt",    "REAL    DEFAULT 0.0"),
        # Per-trade intelligence contribution log — JSON list of names of
        # every intelligence system that gated, boosted, or modified the
        # trade through its lifecycle (entry gates, sizing modifiers, exit
        # path). Used by the dashboard "Intelligence" column to show which
        # systems contributed to each trade's outcome.
        ("trades", "contributing_intel", "TEXT    DEFAULT '[]'"),
        # Experimental idea name — which named hypothesis drove this exploration
        # "USER_IDEA_ORIGINAL" = original exploration concept (no named idea fired)
        # Named values: FUNDING_EXTREME_REVERSAL | VOLATILITY_SQUEEZE_IGNITION | WYCKOFF_SPRING
        ("trades", "experiment_idea",    "TEXT    DEFAULT NULL"),
        # arc_incomplete: 1 when exploration trade was cut short by emergency_stop
        # before completing its 1500-bar arc. Excluded from IdeaIntelligence training.
        ("trades", "arc_incomplete",     "INTEGER DEFAULT 0"),
        # Global sequential trade number — same counter for paper AND live so
        # the intelligence and display always see a single unbroken sequence.
        ("trades", "trade_sequence_number", "INTEGER DEFAULT NULL"),
    ]
    with _engine.connect() as conn:
        for table, column, col_def in migrations:
            try:
                conn.execute(
                    __import__("sqlalchemy").text(
                        f"ALTER TABLE {table} ADD COLUMN {column} {col_def}"
                    )
                )
                conn.commit()
                log.info(f"DB migration: added column {table}.{column}")
            except Exception:
                pass   # column already exists — safe to ignore


@contextmanager
def session_scope():
    session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ── Trade CRUD ─────────────────────────────────────────────────────────────────

def save_trade(
    trade_id: str,
    symbol: str,
    direction: int,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    quantity: float,
    capital_usdt: float,
    leverage: int,
    strategy: str,
    confidence_score: float = 0.0,
    regime: str = "unknown",
    patterns_detected: Optional[List[str]] = None,
    mode: str = "paper",
    binance_order_id: str = "",
    session_id: str = "",
    trade_type: str = "standard",
    experiment_idea: Optional[str] = None,
) -> int:
    """Save a new open trade. Returns DB row id."""
    with session_scope() as s:
        trade = Trade(
            trade_id          = trade_id or str(uuid.uuid4()),
            symbol            = symbol,
            direction         = direction,
            entry_price       = entry_price,
            stop_loss         = stop_loss,
            take_profit       = take_profit,
            quantity          = quantity,
            capital_usdt      = capital_usdt,
            leverage          = leverage,
            strategy          = strategy,
            confidence_score  = confidence_score,
            regime            = regime,
            patterns_detected = json.dumps(patterns_detected or []),
            mode              = mode,
            binance_order_id  = binance_order_id,
            session_id        = session_id or "",
            trade_type        = trade_type,
            experiment_idea   = experiment_idea,
            status            = "open",
            opened_at         = datetime.now(timezone.utc),
        )
        s.add(trade)
        s.flush()
        # trade.id is the global autoincrement PK — it already counts all trades
        # across both paper and live modes.  Mirror it into trade_sequence_number
        # so callers and the dashboard can show "Trade #N" without a JOIN.
        trade.trade_sequence_number = trade.id
        return trade.id


def get_session_stats(mode: str = "paper") -> List[Dict]:
    """
    Returns one row per session with P&L, trade count, win rate.
    Uses a single SQL GROUP BY query (no Python-side grouping over 1000s of rows).
    """
    with session_scope() as s:
        # Pure SQL aggregation — eliminates Python-side full-table scan
        base = (
            "SELECT session_id, mode, MIN(opened_at) AS started_at, "
            "COUNT(*) AS trades, "
            "SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END) AS wins, "
            "SUM(pnl_usdt) AS pnl_usdt, "
            "MIN(capital_usdt) AS starting_capital, "
            "SUM(COALESCE(entry_fee_usdt,0)+COALESCE(exit_fee_usdt,0)+COALESCE(funding_fee_usdt,0)) AS total_fees "
            "FROM trades "
            "WHERE status='closed' AND exit_reason != 'session_restart' "
        )
        if mode and mode != "both":
            base += f"AND mode='{mode}' "
        base += "GROUP BY session_id ORDER BY started_at DESC LIMIT 100"

        from sqlalchemy import text as _text
        rows = s.execute(_text(base)).fetchall()

    result = []
    for row in rows:
        n      = int(row[3] or 0)
        wins   = int(row[4] or 0)
        sid    = str(row[0] or "legacy")
        started = str(row[2] or "")
        result.append({
            "session_id":       sid,
            "started_at":       started,
            "mode":             str(row[1] or mode),
            "trades":           n,
            "wins":             wins,
            "pnl_usdt":         float(row[5] or 0.0),
            "starting_capital": float(row[6] or 0.0),
            "total_fees":       float(row[7] or 0.0),
            "win_rate":         wins / n if n > 0 else 0.0,
            "label":            started[:16].replace("T", " ") if started else sid[:8],
        })
    return result


def get_current_session_stats(session_id: str, mode: str = "paper") -> Dict:
    """Stats for just the current session (this restart)."""
    with session_scope() as s:
        q = (s.query(Trade)
               .filter(Trade.status == "closed")
               .filter(Trade.session_id == session_id)
               .filter(Trade.exit_reason != "session_restart"))
        if mode and mode != "both":
            q = q.filter(Trade.mode == mode)
        trades = q.all()

    total  = len(trades)
    wins   = sum(1 for t in trades if (t.pnl_usdt or 0) > 0)
    pnl    = sum(float(t.pnl_usdt or 0) for t in trades)
    return {
        "session_id": session_id,
        "trades":     total,
        "wins":       wins,
        "losses":     total - wins,
        "win_rate":   wins / total if total > 0 else 0.0,
        "pnl_usdt":   pnl,
    }


def update_trade(trade_id: str, **kwargs) -> None:
    """Update arbitrary fields on an open trade."""
    with session_scope() as s:
        trade = s.query(Trade).filter_by(trade_id=trade_id).first()
        if trade:
            for k, v in kwargs.items():
                if hasattr(trade, k):
                    setattr(trade, k, v)


def append_contributing_intel(trade_id: str, names: List[str]) -> None:
    """
    Append intelligence-system names to a trade's `contributing_intel` JSON
    list. De-duplicates while preserving order. Used by paper_trader /
    live_trader / exit_engine to record which AI/ML systems gated, sized,
    or exited a trade — populates the dashboard "Intelligence" column.
    """
    if not names:
        return
    try:
        import json as _json
        with session_scope() as s:
            trade = s.query(Trade).filter_by(trade_id=trade_id).first()
            if not trade:
                return
            try:
                cur = _json.loads(trade.contributing_intel or "[]")
                if not isinstance(cur, list):
                    cur = []
            except Exception:
                cur = []
            for n in names:
                n = str(n).strip()
                if n and n not in cur:
                    cur.append(n)
            trade.contributing_intel = _json.dumps(cur)
    except Exception as e:
        log.debug(f"append_contributing_intel({trade_id}) failed: {e}")


def update_peak_pnl(trade_id: str, peak_profit_usdt: float, peak_loss_usdt: float) -> None:
    """
    Persist peak P&L values using MAX/MIN SQL so they only ever grow — never shrink.
    Safe across restarts: even if in-memory resets to 0, DB retains the historical peak.
    peak_profit_usdt: highest unrealized profit in USDT (only goes up)
    peak_loss_usdt:   worst unrealized loss in USDT     (only goes more negative)
    """
    import sqlalchemy as _sa
    with _engine.connect() as conn:
        conn.execute(
            _sa.text(
                "UPDATE trades "
                "SET peak_profit_usdt = MAX(COALESCE(peak_profit_usdt, 0.0), :pp), "
                "    peak_loss_usdt   = MIN(COALESCE(peak_loss_usdt,   0.0), :pl) "
                "WHERE trade_id = :tid"
            ),
            {"pp": float(peak_profit_usdt), "pl": float(peak_loss_usdt), "tid": trade_id},
        )
        conn.commit()


def close_trade(
    trade_id: str,
    exit_price: float,
    exit_reason: str,
    pnl_usdt: float,
    pnl_pct: float,
    mfe_ratio: float = 0.0,
    mae_ratio: float = 0.0,
    mode: str = "paper",
    entry_fee_usdt: float = 0.0,
    exit_fee_usdt: float = 0.0,
    funding_fee_usdt: float = 0.0,
    arc_incomplete: bool = False,
) -> None:
    """Mark a trade as closed with P&L and full fee breakdown.

    arc_incomplete=True flags exploration trades that were cut short by
    emergency_stop before completing their 1500-bar MFE/MAE arc. These
    are excluded from IdeaIntelligence and RecoveryPredictor training.
    """
    now = datetime.now(timezone.utc)
    with session_scope() as s:
        trade = s.query(Trade).filter_by(trade_id=trade_id).first()
        if not trade:
            return
        trade.exit_price              = exit_price
        trade.pnl_usdt                = pnl_usdt
        trade.pnl_pct                 = pnl_pct
        trade.exit_reason             = exit_reason
        trade.max_favorable_excursion = mfe_ratio
        trade.max_adverse_excursion   = mae_ratio
        trade.entry_fee_usdt          = entry_fee_usdt
        trade.exit_fee_usdt           = exit_fee_usdt
        trade.funding_fee_usdt        = funding_fee_usdt
        trade.arc_incomplete          = 1 if arc_incomplete else 0
        trade.status                  = "closed"
        trade.closed_at               = now
        if trade.opened_at:
            try:
                opened = trade.opened_at
                if hasattr(opened, 'tzinfo') and opened.tzinfo is None:
                    from datetime import timezone as _tz
                    opened = opened.replace(tzinfo=_tz.utc)
                delta = now - opened
                if delta.total_seconds() > 0:
                    trade.duration_minutes = int(delta.total_seconds() / 60)
            except Exception:
                pass
    # Bust dashboard caches so the closed trade appears immediately
    try:
        invalidate_caches()
    except Exception:
        pass


def get_open_trades(mode: Optional[str] = None) -> List[Dict]:
    """Returns list of dicts for open trades (safe to use outside session)."""
    with session_scope() as s:
        q = s.query(Trade).filter_by(status="open")
        if mode:
            q = q.filter_by(mode=mode)
        return [_trade_to_dict(t) for t in q.all()]


def get_closed_trades(mode: Optional[str] = None, limit: int = 100,
                      exclude_restarts: bool = True) -> List[Dict]:
    """Returns list of dicts for recently closed trades.
    exclude_restarts=True (default) filters out session_restart entries
    so ML models and dashboard only see real market outcomes."""
    with session_scope() as s:
        q = s.query(Trade).filter_by(status="closed")
        if mode and mode != "both":
            q = q.filter_by(mode=mode)
        if exclude_restarts:
            q = q.filter(Trade.exit_reason != "session_restart")
        q = q.order_by(Trade.closed_at.desc()).limit(limit)
        return [_trade_to_dict(t) for t in q.all()]


def _trade_to_dict(t: Trade) -> Dict:
    # Compute total fees (entry + exit + funding)
    entry_fee   = float(t.entry_fee_usdt   or 0.0)
    exit_fee    = float(t.exit_fee_usdt    or 0.0)
    funding_fee = float(t.funding_fee_usdt or 0.0)
    total_fees  = entry_fee + exit_fee + funding_fee

    # Gross P&L = net P&L + total fees (what you'd make without fees)
    net_pnl  = float(t.pnl_usdt or 0.0)
    gross_pnl = net_pnl + total_fees

    return {
        "id":               t.id,
        "trade_id":         t.trade_id,
        "session_id":       t.session_id or "",
        "symbol":           t.symbol,
        "direction":        t.direction,
        "entry_price":      t.entry_price,
        "exit_price":       t.exit_price,
        "stop_loss":        t.stop_loss,
        "take_profit":      t.take_profit,
        "quantity":         t.quantity,
        "capital_usdt":     t.capital_usdt,
        "leverage":         t.leverage,
        "strategy":         t.strategy,
        "confidence_score": t.confidence_score,
        "regime":           t.regime,
        "pnl_usdt":         net_pnl,           # NET (after all fees)
        "pnl_pct":          float(t.pnl_pct or 0.0),
        "gross_pnl_usdt":   gross_pnl,         # GROSS (before fees)
        "entry_fee_usdt":   entry_fee,
        "exit_fee_usdt":    exit_fee,
        "funding_fee_usdt": funding_fee,
        "total_fees_usdt":  total_fees,
        "exit_reason":      t.exit_reason,
        "mfe_ratio":        float(t.max_favorable_excursion or 0.0),
        "mae_ratio":        float(t.max_adverse_excursion   or 0.0),
        "peak_profit_usdt": float(t.peak_profit_usdt or 0.0),
        "peak_loss_usdt":   float(t.peak_loss_usdt   or 0.0),
        "contributing_intel": t.contributing_intel or "[]",
        "trade_type":       t.trade_type or "standard",
        "experiment_idea":  t.experiment_idea or None,
        "arc_incomplete":   bool(getattr(t, "arc_incomplete", 0)),
        "max_drawdown_pct": float(t.max_drawdown_pct or 0.0),
        "recovery_bars":    t.recovery_bars or -1,
        "status":           t.status,
        "mode":             t.mode,
        "opened_at":        t.opened_at.isoformat() if t.opened_at else None,
        "closed_at":        t.closed_at.isoformat() if t.closed_at else None,
        "duration_minutes": t.duration_minutes,
    }


# ── Snapshot ───────────────────────────────────────────────────────────────────

def add_snapshot(trade_id: str, price: float,
                 unrealized_pnl: float, unrealized_pnl_pct: float,
                 mfe_pct: float = 0.0, mae_pct: float = 0.0,
                 atr_pct: float = 0.0, rsi_14: float = 50.0,
                 bars_held: int = 0) -> None:
    with session_scope() as s:
        s.add(TradeSnapshot(
            trade_id           = trade_id,
            price              = price,
            unrealized_pnl     = unrealized_pnl,
            unrealized_pnl_pct = unrealized_pnl_pct,
            mfe_pct            = mfe_pct,
            mae_pct            = mae_pct,
            atr_pct            = atr_pct,
            rsi_14             = rsi_14,
            bars_held          = bars_held,
            timestamp          = datetime.now(timezone.utc),
        ))


# ── Training records ───────────────────────────────────────────────────────────

def save_training_record(
    symbol: str,
    strategy: str,
    entry_price: float,
    exit_price: float,
    direction: int,
    pnl_pct: float,
    mfe_ratio: float = 0.0,
    mae_ratio: float = 0.0,
    confidence_score: float = 0.0,
    mode: str = "paper",
    features: Optional[Dict] = None,
    capital_usdt: float = 0.0,
    leverage: int = 1,
    duration_minutes: int = 0,
    trade_type: str = "standard",
    data_quality: str = "clean",   # 'clean' = post-fix session; 'legacy' = buggy era
) -> None:
    """Save a closed trade as a training record. Includes capital fields for CapitalBrain."""
    with session_scope() as s:
        rec = TrainingRecord(
            symbol            = symbol,
            strategy          = strategy,
            entry_price       = entry_price,
            exit_price        = exit_price,
            direction         = direction,
            pnl_pct           = pnl_pct,
            mfe_ratio         = mfe_ratio,
            mae_ratio         = mae_ratio,
            confidence_score  = confidence_score,
            mode              = mode,
            features          = json.dumps(features or {}),
            used_in_training  = False,
            created_at        = datetime.now(timezone.utc),
            capital_usdt      = capital_usdt,
            leverage          = leverage,
            duration_minutes  = duration_minutes,
            trade_type        = trade_type,
        )
        # Attach data_quality if the column exists (migration may be pending on first boot)
        try:
            rec.data_quality = data_quality
        except Exception:
            pass
        s.add(rec)


def get_untrained_records(limit: int = 5000, prefer_clean: bool = True) -> List[Dict]:
    """
    Return unprocessed training records.

    prefer_clean=True (default): when >= 50 clean (post-fix) records exist,
    return ONLY clean records so ML models don't keep relearning buggy-era
    patterns. Falls back to all records while clean data is still sparse.
    This prevents the 90% long-biased, 51% unknown-regime legacy data from
    dominating training once the new system has enough clean trades.
    """
    _CLEAN_THRESHOLD = 50  # minimum clean records before switching to clean-only
    with session_scope() as s:
        # Count how many clean records we have
        clean_count = 0
        try:
            clean_count = (s.query(TrainingRecord)
                           .filter(TrainingRecord.data_quality == "clean")
                           .count())
        except Exception:
            pass  # data_quality column may not exist yet

        if prefer_clean and clean_count >= _CLEAN_THRESHOLD:
            # Enough clean data — use clean-only to prevent legacy contamination
            try:
                rows = (s.query(TrainingRecord)
                        .filter_by(used_in_training=False)
                        .filter(TrainingRecord.data_quality == "clean")
                        .order_by(TrainingRecord.created_at.desc())
                        .limit(limit).all())
            except Exception:
                rows = []
        else:
            # Not enough clean data yet — use all (legacy + clean combined)
            rows = (s.query(TrainingRecord)
                    .filter_by(used_in_training=False)
                    .order_by(TrainingRecord.created_at.desc())
                    .limit(limit).all())

        result = []
        for r in rows:
            result.append({
                "id":               r.id,
                "symbol":           r.symbol,
                "strategy":         r.strategy,
                "entry_price":      r.entry_price,
                "exit_price":       r.exit_price,
                "direction":        r.direction,
                "pnl_pct":          r.pnl_pct,
                "mfe_ratio":        r.mfe_ratio,
                "mae_ratio":        r.mae_ratio,
                "confidence_score": r.confidence_score,
                "features":         json.loads(r.features or "{}"),
                "capital_usdt":     float(r.capital_usdt or 0.0),
                "leverage":         int(r.leverage or 1),
                "duration_minutes": int(r.duration_minutes or 0),
                "trade_type":       str(r.trade_type or "standard"),
                "data_quality":     getattr(r, "data_quality", "legacy"),
            })
        return result


def mark_records_trained(ids: List[int]) -> None:
    with session_scope() as s:
        s.query(TrainingRecord).filter(TrainingRecord.id.in_(ids)).update(
            {"used_in_training": True}, synchronize_session="fetch"
        )


def reset_training_records() -> int:
    """
    Reset all training records to used_in_training=False so the trainer
    can bootstrap ML models when no saved model files exist.
    Returns number of records reset.
    """
    with session_scope() as s:
        n = s.query(TrainingRecord).filter_by(used_in_training=True).update(
            {"used_in_training": False}, synchronize_session="fetch"
        )
    return n


# ── Strategy performance ───────────────────────────────────────────────────────

def update_strategy_performance(
    strategy_name: str,
    won: bool,
    pnl_pct: float,
    mfe: float = 0.0,
    mae: float = 0.0,
) -> None:
    """Update per-strategy win/loss stats. Called from StrategySelector.record_trade_outcome."""
    with session_scope() as s:
        sp = s.query(StrategyPerformance).filter_by(strategy_name=strategy_name).first()
        if not sp:
            sp = StrategyPerformance(strategy_name=strategy_name)
            s.add(sp)
        sp.total_trades = (sp.total_trades or 0) + 1
        if won:
            sp.wins   = (sp.wins   or 0) + 1
        else:
            sp.losses = (sp.losses or 0) + 1
        sp.total_pnl = (sp.total_pnl or 0.0) + pnl_pct
        sp.avg_pnl   = sp.total_pnl / sp.total_trades
        sp.win_rate  = (sp.wins or 0) / sp.total_trades
        # Running average of MFE/MAE (exponential smoothing α=0.1)
        if mfe > 0:
            old_mfe = sp.avg_mfe or 0.0
            sp.avg_mfe = old_mfe * 0.9 + mfe * 0.1 if old_mfe > 0 else mfe
        if mae > 0:
            old_mae = sp.avg_mae or 0.0
            sp.avg_mae = old_mae * 0.9 + mae * 0.1 if old_mae > 0 else mae
        sp.last_updated = datetime.now(timezone.utc)


def save_model_performance(
    model_name: str,
    version: int,
    accuracy: float = 0.0,
    precision: float = 0.0,
    recall: float = 0.0,
    f1_score: float = 0.0,
    sharpe_ratio: float = 0.0,
    training_samples: int = 0,
    notes: str = "",
) -> None:
    """Record a training run's metrics for version tracking and dashboard display."""
    with session_scope() as s:
        # Deactivate previous active record for this model
        s.query(ModelPerformance).filter_by(
            model_name=model_name, is_active=True
        ).update({"is_active": False})
        s.add(ModelPerformance(
            model_name=model_name,
            version=version,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            sharpe_ratio=sharpe_ratio,
            training_samples=training_samples,
            is_active=True,
            notes=notes or f"trained_at={datetime.now(timezone.utc).isoformat()}",
        ))


def get_strategy_performance(limit: int = 50) -> List[Dict]:
    with session_scope() as s:
        rows = (s.query(StrategyPerformance)
                .order_by(StrategyPerformance.total_trades.desc())
                .limit(limit).all())
        return [{
            "strategy_name": r.strategy_name,
            "total_trades":  r.total_trades,
            "wins":          r.wins,
            "losses":        r.losses,
            "win_rate":      r.win_rate or 0.0,
            "total_pnl":     r.total_pnl or 0.0,
            "avg_pnl":       r.avg_pnl  or 0.0,
        } for r in rows]


# ── Sentiment ──────────────────────────────────────────────────────────────────

def save_sentiment(
    source: str,
    symbol: Optional[str],
    score: float,
    details: Optional[Dict] = None,
) -> None:
    with session_scope() as s:
        s.add(SentimentSnapshot(
            source    = source,
            symbol    = symbol or "",
            score     = score,
            details   = json.dumps(details or {}),
            timestamp = datetime.now(timezone.utc),
        ))


def get_latest_sentiment() -> Optional[object]:
    """
    Returns the most recent composite sentiment snapshot.

    Aggregates all sources (news, social, onchain) saved by the sentiment
    pipeline in the last 2 hours and returns a lightweight object with:
        .composite_sentiment  — average score across all sources (−1 … +1)
        .fear_greed_index     — 0–100
        .news_sentiment       — news score (−1 … +1)
        .social_sentiment     — social score (−1 … +1)
        .onchain_sentiment    — on-chain score (−1 … +1)
    Returns None if no data is available yet.
    """
    with session_scope() as s:
        rows = (s.query(SentimentSnapshot)
                  .order_by(SentimentSnapshot.timestamp.desc())
                  .limit(20)
                  .all())
        if not rows:
            return None
        rows_data = [(r.source, float(r.score or 0.0),
                      r.details or "{}") for r in rows]

    # Aggregate: keep the most-recent row per source
    sources: Dict[str, float] = {}
    fg_index = 50.0
    for src, score, details_str in rows_data:
        if src not in sources:
            sources[src] = score
            try:
                d = json.loads(details_str)
                if "fear_greed_index" in d:
                    fg_index = float(d["fear_greed_index"])
            except Exception:
                pass

    all_scores = list(sources.values())
    composite  = sum(all_scores) / len(all_scores) if all_scores else 0.0

    class _SentResult:
        composite_sentiment = composite
        fear_greed_index    = fg_index
        news_sentiment      = sources.get("news",    0.0)
        social_sentiment    = sources.get("social",  0.0)
        onchain_sentiment   = sources.get("onchain", 0.0)

    return _SentResult()


def get_exploration_stats(mode: str = "paper", limit: int = 500) -> Dict:
    """
    Returns win/loss statistics for exploration trades (trade_type='exploration').
    Includes per-idea breakdown (FUNDING_EXTREME_REVERSAL, VOLATILITY_SQUEEZE_IGNITION,
    WYCKOFF_SPRING, general) so the dashboard can show results per named idea.
    Used by the dashboard Exploration Trades panel.
    """
    with session_scope() as s:
        q = (s.query(Trade)
               .filter(Trade.status == "closed")
               .filter(Trade.trade_type == "exploration")
               .filter(Trade.exit_reason != "session_restart"))
        if mode and mode != "both":
            q = q.filter(Trade.mode == mode)
        trades = q.order_by(Trade.closed_at.desc()).limit(limit).all()
        rows = [_trade_to_dict(t) for t in trades]

    if not rows:
        return {
            "total": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "avg_pnl": 0.0, "total_pnl": 0.0,
            "avg_duration_min": 0.0, "recent": [],
            "by_idea": {},
        }

    wins  = sum(1 for r in rows if r["pnl_usdt"] > 0)
    total = len(rows)
    pnls  = [r["pnl_usdt"] for r in rows]
    durs  = [r.get("duration_minutes") or 0 for r in rows]

    # Per-idea breakdown: group rows by experiment_idea
    by_idea: Dict[str, Dict] = {}
    for r in rows:
        idea = r.get("experiment_idea") or "USER_IDEA_ORIGINAL"
        if idea not in by_idea:
            by_idea[idea] = {"total": 0, "wins": 0, "total_pnl": 0.0}
        by_idea[idea]["total"]     += 1
        by_idea[idea]["wins"]      += 1 if r["pnl_usdt"] > 0 else 0
        by_idea[idea]["total_pnl"] += r["pnl_usdt"]
    for idea, d in by_idea.items():
        d["win_rate"] = d["wins"] / d["total"] if d["total"] > 0 else 0.0
        d["avg_pnl"]  = d["total_pnl"] / d["total"] if d["total"] > 0 else 0.0

    return {
        "total":            total,
        "wins":             wins,
        "losses":           total - wins,
        "win_rate":         wins / total if total > 0 else 0.0,
        "avg_pnl":          sum(pnls) / total,
        "total_pnl":        sum(pnls),
        "avg_duration_min": sum(durs) / total if total else 0.0,
        "recent":           rows,
        "by_idea":          by_idea,
    }


# ── Daily performance ──────────────────────────────────────────────────────────

def save_daily_performance(
    pnl_usdt: float,
    pnl_pct: float,
    trades: int,
    wins: int,
    capital: float,
    date_str: Optional[str] = None,
) -> None:
    today = date_str or date.today().isoformat()
    with session_scope() as s:
        existing = s.query(DailyPerformance).filter_by(date=today).first()
        if existing:
            existing.pnl_usdt  = pnl_usdt
            existing.pnl_pct   = pnl_pct
            existing.trades    = trades
            existing.wins      = wins
            existing.capital   = capital
        else:
            s.add(DailyPerformance(
                date      = today,
                pnl_usdt  = pnl_usdt,
                pnl_pct   = pnl_pct,
                trades    = trades,
                wins      = wins,
                capital   = capital,
            ))


def get_daily_performance(date_str: Optional[str] = None) -> Dict:
    today = date_str or date.today().isoformat()
    with session_scope() as s:
        row = s.query(DailyPerformance).filter_by(date=today).first()
        if row:
            return {
                "date":     row.date,
                "pnl_usdt": row.pnl_usdt or 0.0,
                "pnl_pct":  row.pnl_pct  or 0.0,
                "trades":   row.trades   or 0,
                "wins":     row.wins     or 0,
                "capital":  row.capital  or 0.0,
            }
        return {"date": today, "pnl_usdt": 0.0, "pnl_pct": 0.0,
                "trades": 0, "wins": 0, "capital": 0.0}


# ── Aggregate stats ────────────────────────────────────────────────────────────

def get_trade_stats(mode: str = "paper", symbol: Optional[str] = None) -> Dict:
    """Returns win/loss/P&L stats via pure SQL aggregation (no Python loops)."""
    with session_scope() as s:
        where = ["status='closed'", "exit_reason != 'session_restart'"]
        if mode and mode != "both":
            where.append(f"mode='{mode}'")
        if symbol:
            where.append(f"symbol='{symbol}'")
        where_clause = " AND ".join(where)

        from sqlalchemy import text as _text
        row = s.execute(
            _text(
                f"SELECT COUNT(*), "
                f"SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END), "
                f"SUM(pnl_usdt), "
                f"AVG(CASE WHEN pnl_usdt > 0 THEN pnl_pct END), "
                f"AVG(CASE WHEN pnl_usdt <= 0 THEN pnl_pct END) "
                f"FROM trades WHERE {where_clause}"
            )
        ).fetchone()

        total     = int(row[0] or 0)
        wins      = int(row[1] or 0)
        total_pnl = float(row[2] or 0.0)
        avg_win   = float(row[3] or 0.0)
        avg_loss  = float(row[4] or 0.0)

        if total == 0:
            return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                    "total_pnl": 0.0, "avg_pnl": 0.0,
                    "avg_win_pct": 0.0, "avg_loss_pct": 0.0}
        return {
            "total":        total,
            "wins":         wins,
            "losses":       total - wins,
            "win_rate":     wins / total,
            "total_pnl":    total_pnl,
            "avg_pnl":      total_pnl / total,
            "avg_win_pct":  avg_win,
            "avg_loss_pct": abs(avg_loss),
        }


def get_trades_by_regime(mode: str = "paper") -> List[Dict]:
    """Win rate, avg P&L, trade count grouped by regime — for Trade Quality panel."""
    from sqlalchemy import text as _text
    mode_filter = f"AND mode='{mode}'" if mode and mode != "both" else ""
    with session_scope() as s:
        rows = s.execute(_text(
            f"SELECT regime, COUNT(*) as n, "
            f"SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END) as wins, "
            f"AVG(pnl_pct) as avg_pnl, SUM(pnl_usdt) as total_pnl "
            f"FROM trades "
            f"WHERE status='closed' AND exit_reason != 'session_restart' {mode_filter} "
            f"AND regime IS NOT NULL "
            f"GROUP BY regime ORDER BY n DESC"
        )).fetchall()
    result = []
    for r in rows:
        n = int(r[1] or 0)
        wins = int(r[2] or 0)
        result.append({
            "regime":    r[0] or "unknown",
            "n_trades":  n,
            "win_rate":  round(wins / n * 100, 1) if n else 0.0,
            "avg_pnl":   round(float(r[3] or 0), 2),
            "total_pnl": round(float(r[4] or 0), 2),
        })
    return result


def get_trades_by_hour(mode: str = "paper") -> List[Dict]:
    """Win rate and avg P&L grouped by UTC hour of trade open — reveals time-of-day edge."""
    from sqlalchemy import text as _text
    mode_filter = f"AND mode='{mode}'" if mode and mode != "both" else ""
    with session_scope() as s:
        rows = s.execute(_text(
            f"SELECT CAST(strftime('%H', opened_at) AS INTEGER) as hour, "
            f"COUNT(*) as n, "
            f"SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END) as wins, "
            f"AVG(pnl_pct) as avg_pnl "
            f"FROM trades "
            f"WHERE status='closed' AND exit_reason != 'session_restart' {mode_filter} "
            f"AND opened_at IS NOT NULL "
            f"GROUP BY hour ORDER BY hour"
        )).fetchall()
    return [
        {
            "hour":     int(r[0] or 0),
            "n_trades": int(r[1] or 0),
            "win_rate": round(int(r[2] or 0) / int(r[1] or 1) * 100, 1),
            "avg_pnl":  round(float(r[3] or 0), 2),
        }
        for r in rows if r[1]
    ]


def get_trades_by_confidence_band(mode: str = "paper") -> List[Dict]:
    """Win rate grouped by confidence score bands — reveals if high confidence = better."""
    from sqlalchemy import text as _text
    mode_filter = f"AND mode='{mode}'" if mode and mode != "both" else ""
    with session_scope() as s:
        rows = s.execute(_text(
            f"SELECT "
            f"CASE "
            f"  WHEN confidence_score < 55 THEN '45-55%' "
            f"  WHEN confidence_score < 65 THEN '55-65%' "
            f"  WHEN confidence_score < 75 THEN '65-75%' "
            f"  ELSE '75%+' "
            f"END as band, "
            f"COUNT(*) as n, "
            f"SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END) as wins, "
            f"AVG(pnl_pct) as avg_pnl, "
            f"AVG(confidence_score) as avg_conf "
            f"FROM trades "
            f"WHERE status='closed' AND exit_reason != 'session_restart' {mode_filter} "
            f"AND confidence_score IS NOT NULL "
            f"GROUP BY band ORDER BY band"
        )).fetchall()
    return [
        {
            "band":     r[0],
            "n_trades": int(r[1] or 0),
            "win_rate": round(int(r[2] or 0) / int(r[1] or 1) * 100, 1),
            "avg_pnl":  round(float(r[3] or 0), 2),
            "avg_conf": round(float(r[4] or 0), 1),
        }
        for r in rows if r[1]
    ]


def get_strategy_kelly_stats(strategy_name: str) -> Dict:
    """
    Per-strategy win rate and avg win/loss ratio for Kelly Criterion sizing.
    Returns dict with keys: total, win_rate, avg_win_pct, avg_loss_pct.
    Returns empty dict if fewer than 20 trades for this strategy.
    """
    from sqlalchemy import text as _text
    with session_scope() as s:
        row = s.execute(
            _text(
                "SELECT COUNT(*), "
                "SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END), "
                "AVG(CASE WHEN pnl_usdt > 0 THEN pnl_pct END), "
                "AVG(CASE WHEN pnl_usdt <= 0 THEN pnl_pct END) "
                "FROM trades "
                "WHERE status='closed' AND exit_reason != 'session_restart' "
                f"AND strategy LIKE '%{strategy_name}%'"
            )
        ).fetchone()
        total    = int(row[0] or 0)
        wins     = int(row[1] or 0)
        avg_win  = float(row[2] or 0.0)
        avg_loss = float(row[3] or 0.0)
        if total < 20:
            return {}
        return {
            "total":        total,
            "win_rate":     wins / total,
            "avg_win_pct":  abs(avg_win),
            "avg_loss_pct": abs(avg_loss) or 0.01,
        }


def get_untrained_records_count() -> int:
    """Fast COUNT(*) instead of fetching up to 5000 rows just to get a number."""
    with session_scope() as s:
        try:
            return (s.query(TrainingRecord)
                    .filter_by(used_in_training=False)
                    .count())
        except Exception:
            return 0


# ── Dashboard query cache ─────────────────────────────────────────────────────
# Caches the results of the most-called read functions so the dashboard's
# 6 simultaneous slow-interval callbacks don't each hit SQLite separately.
# TTL=5s means trades that close are visible on the dashboard within 5 seconds.

import threading as _threading
import time as _time

class _Cache:
    """Minimal thread-safe TTL cache for a single value."""
    __slots__ = ("_lock", "_value", "_ts", "_ttl")
    def __init__(self, ttl: float = 5.0):
        self._lock  = _threading.Lock()
        self._value = None
        self._ts    = 0.0
        self._ttl   = ttl

    def get(self):
        with self._lock:
            if _time.time() - self._ts < self._ttl:
                return self._value
            return None

    def set(self, value):
        with self._lock:
            self._value = value
            self._ts    = _time.time()


_closed_trades_cache: Dict[str, _Cache] = {}   # keyed by "mode:limit"
_trade_stats_cache:   Dict[str, _Cache] = {}   # keyed by mode


def get_closed_trades_cached(mode: Optional[str] = None,
                              limit: int = 200,
                              ttl: float = 5.0,
                              exclude_restarts: bool = True) -> List[Dict]:
    """
    Cached wrapper around get_closed_trades().  Up to 6 dashboard callbacks
    share the same result for `ttl` seconds, cutting SQLite round-trips by ~83%.
    """
    key = f"{mode}:{limit}:{exclude_restarts}"
    if key not in _closed_trades_cache:
        _closed_trades_cache[key] = _Cache(ttl)
    cached = _closed_trades_cache[key].get()
    if cached is not None:
        return cached
    fresh = get_closed_trades(mode=mode, limit=limit, exclude_restarts=exclude_restarts)
    _closed_trades_cache[key].set(fresh)
    return fresh


def get_trade_stats_cached(mode: str = "paper", ttl: float = 10.0) -> Dict:
    """Cached wrapper around get_trade_stats() — safe for 10-second interval."""
    if mode not in _trade_stats_cache:
        _trade_stats_cache[mode] = _Cache(ttl)
    cached = _trade_stats_cache[mode].get()
    if cached is not None:
        return cached
    fresh = get_trade_stats(mode=mode)
    _trade_stats_cache[mode].set(fresh)
    return fresh


def invalidate_caches() -> None:
    """Call after writing a new trade so dashboard sees it immediately."""
    for c in _closed_trades_cache.values():
        with c._lock:
            c._ts = 0.0
    for c in _trade_stats_cache.values():
        with c._lock:
            c._ts = 0.0
