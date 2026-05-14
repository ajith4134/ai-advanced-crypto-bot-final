"""
SQLAlchemy ORM models. All nullable=True on optional fields so the bot
starts cleanly even if some data is unavailable.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, Float, String, Boolean, DateTime, Text, JSON, Index, ForeignKey
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _now():
    return datetime.now(timezone.utc)


class Trade(Base):
    __tablename__ = "trades"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    trade_id         = Column(String(64), unique=True, nullable=False, index=True)
    mode             = Column(String(10), nullable=False, default="paper")  # paper | live
    symbol           = Column(String(20), nullable=False, index=True)
    direction        = Column(Integer, nullable=False, default=1)           # 1=long, -1=short
    leverage         = Column(Integer, nullable=True, default=1)
    entry_price      = Column(Float, nullable=False)
    exit_price       = Column(Float, nullable=True)
    quantity         = Column(Float, nullable=False)
    capital_usdt     = Column(Float, nullable=True)                         # margin used
    stop_loss        = Column(Float, nullable=True)
    take_profit      = Column(Float, nullable=True)
    status           = Column(String(10), nullable=False, default="open")   # open | closed
    pnl_usdt         = Column(Float, nullable=True)
    pnl_pct          = Column(Float, nullable=True)
    exit_reason      = Column(String(50), nullable=True)

    # Session tracking — each bot restart gets a new session_id
    session_id       = Column(String(64), nullable=True, index=True)

    # Exploration trade tracking
    # trade_type: "standard" (has SL) | "exploration" (no SL, extended hold)
    trade_type       = Column(String(20), nullable=True, default="standard")
    # Which experimental idea drove this exploration trade.
    # "general" = random exploration (no specific idea fired)
    # "FUNDING_EXTREME_REVERSAL" | "VOLATILITY_SQUEEZE_IGNITION" | "WYCKOFF_SPRING" = named idea
    experiment_idea  = Column(String(50), nullable=True, default=None)
    # arc_incomplete = True when an exploration trade was cut short by emergency_stop
    # before completing its 1500-bar MFE/MAE arc. These trades are excluded from
    # IdeaIntelligence and RecoveryPredictor training — their PnL is not a valid signal.
    arc_incomplete   = Column(Integer, nullable=True, default=0)  # 0=complete, 1=incomplete
    max_drawdown_pct = Column(Float, nullable=True, default=0.0)  # worst unrealized loss %
    recovery_bars    = Column(Integer, nullable=True, default=-1)  # bars from max drawdown to recovery

    # AI / strategy metadata
    strategy         = Column(String(100), nullable=True)
    confidence_score = Column(Float,  nullable=True)
    regime           = Column(String(20), nullable=True)
    patterns_detected = Column(Text, nullable=True)                         # JSON string

    # MFE / MAE
    max_favorable_excursion = Column(Float, nullable=True)
    max_adverse_excursion   = Column(Float, nullable=True)

    # Peak P&L in USDT — tracked live on every price tick, never decremented
    # peak_profit_usdt: highest unrealized profit ever reached (only grows up)
    # peak_loss_usdt:   worst unrealized loss ever touched   (only grows more negative)
    peak_profit_usdt = Column(Float, nullable=True, default=0.0)
    peak_loss_usdt   = Column(Float, nullable=True, default=0.0)

    # JSON list of intelligence-system names that contributed to this trade
    # (entry gates, sizing modifiers, exit-path actors). Used by the
    # dashboard "Intelligence" column for per-system performance attribution.
    contributing_intel = Column(Text, nullable=True, default="[]")

    # Fee breakdown — mirrors live Binance cost structure
    entry_fee_usdt   = Column(Float, nullable=True, default=0.0)  # 0.04% of notional on open
    exit_fee_usdt    = Column(Float, nullable=True, default=0.0)  # 0.04% of notional on close
    funding_fee_usdt = Column(Float, nullable=True, default=0.0)  # 0.01% per 8h held

    # Global sequential trade number — increments across BOTH paper and live modes.
    # Trade #1 (paper) → ... → Trade #1000 (paper) → Trade #1001 (live) with no gaps.
    # Automatically set to trades.id at insert time (see db_manager.save_trade).
    trade_sequence_number = Column(Integer, nullable=True, index=True)

    # Binance order tracking (live mode)
    binance_order_id = Column(String(64), nullable=True)

    # Timestamps
    opened_at        = Column(DateTime(timezone=True), default=_now, index=True)
    closed_at        = Column(DateTime(timezone=True), nullable=True)
    duration_minutes = Column(Integer, nullable=True)

    price_snapshots  = relationship("TradeSnapshot", back_populates="trade",
                                    cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_trades_symbol_status", "symbol", "status"),
        Index("idx_trades_mode_opened",   "mode",   "opened_at"),
    )


class TradeSnapshot(Base):
    """Price snapshots recorded periodically per open trade — feeds MFE/MAE and ExitPredictor."""
    __tablename__ = "trade_snapshots"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    trade_id            = Column(String(64), ForeignKey("trades.trade_id"), nullable=False, index=True)
    timestamp           = Column(DateTime(timezone=True), default=_now)
    price               = Column(Float, nullable=False)
    unrealized_pnl      = Column(Float, nullable=True)
    unrealized_pnl_pct  = Column(Float, nullable=True)
    # Extra fields for ExitPredictor training
    mfe_pct             = Column(Float, nullable=True)   # max favorable excursion so far
    mae_pct             = Column(Float, nullable=True)   # max adverse excursion so far
    atr_pct             = Column(Float, nullable=True)   # ATR as % of price
    rsi_14              = Column(Float, nullable=True)   # RSI(14)
    bars_held           = Column(Integer, nullable=True) # number of bars since open

    trade = relationship("Trade", back_populates="price_snapshots")


class TrainingRecord(Base):
    """Labeled records from closed trades — used for incremental model retraining."""
    __tablename__ = "training_records"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    symbol           = Column(String(20), nullable=False, index=True)
    strategy         = Column(String(100), nullable=True)
    entry_price      = Column(Float, nullable=True)
    exit_price       = Column(Float, nullable=True)
    direction        = Column(Integer, nullable=True)
    pnl_pct          = Column(Float, nullable=True)
    mfe_ratio        = Column(Float, nullable=True)
    mae_ratio        = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)
    mode             = Column(String(10), nullable=True)
    features         = Column(Text, nullable=True)                  # JSON string
    used_in_training = Column(Boolean, default=False)
    created_at       = Column(DateTime(timezone=True), default=_now, index=True)
    # Capital allocation fields — used by CapitalBrain to learn optimal sizing
    capital_usdt     = Column(Float, nullable=True, default=0.0)    # margin used
    leverage         = Column(Integer, nullable=True, default=1)    # leverage at entry
    duration_minutes = Column(Integer, nullable=True, default=0)    # hold time
    trade_type       = Column(String(20), nullable=True, default="standard")


class ModelPerformance(Base):
    """Accuracy metrics per model version after evaluation."""
    __tablename__ = "model_performance"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    model_name       = Column(String(50), nullable=False)
    version          = Column(Integer,    nullable=False, default=1)
    trained_at       = Column(DateTime(timezone=True), default=_now)
    accuracy         = Column(Float, nullable=True)
    precision        = Column(Float, nullable=True)
    recall           = Column(Float, nullable=True)
    f1_score         = Column(Float, nullable=True)
    sharpe_ratio     = Column(Float, nullable=True)
    training_samples = Column(Integer, nullable=True)
    is_active        = Column(Boolean, default=False)
    notes            = Column(Text,  nullable=True)

    __table_args__ = (
        Index("idx_model_perf_name", "model_name", "version"),
    )


class StrategyPerformance(Base):
    """Win rate and P&L per strategy — used by StrategySelector for dynamic weights."""
    __tablename__ = "strategy_performance"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    strategy_name = Column(String(100), nullable=False, unique=True)
    total_trades  = Column(Integer, default=0)
    wins          = Column(Integer, default=0)
    losses        = Column(Integer, default=0)
    total_pnl     = Column(Float,   default=0.0)
    avg_pnl       = Column(Float,   default=0.0)
    win_rate      = Column(Float,   default=0.0)
    avg_mfe       = Column(Float,   default=0.0)
    avg_mae       = Column(Float,   default=0.0)
    last_updated  = Column(DateTime(timezone=True), default=_now, onupdate=_now)


class SentimentSnapshot(Base):
    """Periodic sentiment readings from all sources."""
    __tablename__ = "sentiment_snapshots"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=_now, index=True)
    source    = Column(String(50),  nullable=True)    # news_aggregate / social_aggregate / onchain
    symbol    = Column(String(20),  nullable=True)    # empty = market-wide
    score     = Column(Float,       nullable=True)    # -1 to +1
    details   = Column(Text,        nullable=True)    # JSON string


class DailyPerformance(Base):
    """End-of-day performance summary."""
    __tablename__ = "daily_performance"

    id       = Column(Integer, primary_key=True, autoincrement=True)
    date     = Column(String(10), nullable=False, unique=True, index=True)  # YYYY-MM-DD
    pnl_usdt = Column(Float, nullable=True, default=0.0)
    pnl_pct  = Column(Float, nullable=True, default=0.0)
    trades   = Column(Integer, nullable=True, default=0)
    wins     = Column(Integer, nullable=True, default=0)
    capital  = Column(Float, nullable=True, default=0.0)
