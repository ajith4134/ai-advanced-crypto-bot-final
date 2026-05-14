"""
Paper Trading Engine.

Uses unicorn-binance-websocket-api for real-time price feeds that are
as close to live trading as possible — same latency, same spreads,
same order book. When the user switches to live trading, the ENTIRE
model and strategy experience transfers over with zero changes.

Features:
  - Real-time price feed via WebSocket (unicorn-binance-websocket-api)
  - Simulated market + limit order execution with slippage + fees
  - Realistic partial fills at limit orders
  - Full MFE/MAE tracking via ExitEngine
  - Runs strategy selector and ML ensemble on each bar close
  - Records every trade to database identical to live trading
  - Editable starting capital from dashboard
  - AI confidence score displayed per trade
"""
import uuid
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set
import numpy as np

from data.websocket_manager import (start as ws_start, stop as ws_stop,
                                     subscribe_symbols, get_price, get_all_prices,
                                     add_price_callback)
from data.market_data import get_ohlcv, get_multi_timeframe, get_futures_extras
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe
from ml.features import build_feature_vector, build_sequence, get_feature_dim
from strategies.selector import StrategySelector, AggregatedSignal
from trading.risk_manager import RiskManager
from trading.exit_engine import ExitEngine
from database.db_manager import (save_trade, update_trade, close_trade,
                                  add_snapshot, save_training_record,
                                  update_strategy_performance, update_peak_pnl)
from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import publish, Events
from core.checkpoint import load as load_cp, save as save_cp

log = get_logger("paper_trader")


from dataclasses import dataclass, field as _field
from typing import Any as _Any

@dataclass
class PendingEntry:
    """Limit-order-style pending entry waiting for a 0.15% pullback."""
    symbol:        str
    direction:     int
    limit_price:   float     # target fill price (0.15% better than signal price)
    signal_price:  float     # price when signal fired
    sl:            float     # stop-loss price already validated
    tp:            float     # take-profit price already validated
    sizing:        dict      # output of calculate_position_size
    agg_signal:    _Any      # AggregatedSignal object
    feat_vec:      _Any      # feature vector at signal time
    trade_type:    str       # "standard" | "exploration"
    is_exploration: bool     # True for 40% exploration trades
    atc_trade_id:  str       # Meta-AI ATC trade id
    df_e:          _Any      # enriched df for shadow mode
    bars_waiting:  int = 0   # bars elapsed since signal
    max_wait_bars: int = 10  # give up and enter at market after 10 bars
    # Named experimental idea driving this exploration trade.
    # "USER_IDEA_ORIGINAL" = no specific new idea fired — follows main signal
    # direction with full 1500-bar arc to build the RecoveryPredictor dataset.
    # Named ideas: any of the 20 named experimental strategy ideas.
    experiment_idea: str = "USER_IDEA_ORIGINAL"


class PaperTrade:
    """Represents one open paper trade."""
    def __init__(self, trade_id: str, symbol: str, direction: int,
                 entry_price: float, quantity: float, leverage: int,
                 stop_loss: float, take_profit: float, capital: float,
                 confidence: float, strategies: List[str], patterns: List[str],
                 regime: str, entry_features=None, trade_type: str = "standard",
                 experiment_idea: str = "USER_IDEA_ORIGINAL"):
        self.trade_id   = trade_id
        self.symbol     = symbol
        self.direction  = direction
        self.entry_price = entry_price
        self.quantity   = quantity
        self.leverage   = leverage
        self.stop_loss  = stop_loss
        self.take_profit = take_profit
        self.capital    = capital
        self.confidence = confidence
        self.strategies = strategies
        self.patterns   = patterns
        self.regime     = regime
        self.opened_at  = datetime.now(timezone.utc)
        self.current_price = entry_price
        self.unrealized_pnl = 0.0
        self.unrealized_pnl_pct = 0.0
        # Feature vector at trade entry — used for accurate ML training
        self.entry_features = entry_features
        # "standard" = has stop-loss | "exploration" = no SL, extended hold
        self.trade_type = trade_type
        # Named experimental idea (only relevant for exploration trades)
        self.experiment_idea = experiment_idea
        # Peak P&L tracking — updated on every price tick, flushed to DB every 60s
        self.peak_profit_usdt = 0.0   # highest unrealized profit in USDT ever reached
        self.peak_loss_usdt   = 0.0   # worst unrealized loss in USDT ever touched
        # In-memory list of intelligence-system names that gated / sized /
        # boosted / exited this trade — flushed to the DB
        # `contributing_intel` column on close so the dashboard
        # "Intelligence" column can attribute outcome per system.
        self.contributing_intel: List[str] = []


class PaperTrader:
    """
    Paper trading engine that mirrors live trading as closely as possible.
    """

    def __init__(self, strategy_selector: StrategySelector,
                 risk_manager: RiskManager,
                 exit_engine: ExitEngine,
                 ensemble=None, rl_ensemble=None,
                 scanner=None):
        self._selector        = strategy_selector
        self._risk            = risk_manager
        self._exit            = exit_engine
        self._ensemble        = ensemble
        self._rl_ensemble     = rl_ensemble
        self._scanner         = scanner

        self._lock            = threading.Lock()
        self._open_trades:    Dict[str, PaperTrade] = {}
        self._closed_trades:  List[Dict]            = []
        self._session_id:     str = ""          # set in start(), tags every trade
        self._pending_entries: Dict[str, PendingEntry] = {}  # symbol → pending limit

        # Load last known capital from checkpoint so restarts continue from
        # where the bot left off instead of resetting to config default.
        _config_capital = cfg.get("capital.paper_starting_capital", 1000.0)
        try:
            _cp = load_cp()
            _saved_cap = _cp.get("capital", {}).get("paper_balance")
            self._capital = float(_saved_cap) if _saved_cap and float(_saved_cap) > 10 else _config_capital
        except Exception:
            self._capital = _config_capital

        self._initial_capital = self._capital
        self._running         = False
        self._main_thread:    Optional[threading.Thread] = None
        self._snapshot_thread: Optional[threading.Thread] = None

        # Configs
        self._fee_rate        = cfg.get("trading.fee_rate", 0.0004)
        self._slippage_pct    = 0.0002   # fallback flat rate; dynamic estimate overrides
        self._scan_symbols:    List[str] = []
        self._top_n_symbols    = cfg.get("scanner.top_n_symbols", 30)  # matches scanner default
        self._min_confidence   = cfg.get("trading.min_confidence", 55.0)
        # Evaluation cycle: on Linux server use 60s (1 min) for tighter signal capture.
        # Was 120s on Windows to reduce CPU pressure from concurrent evaluations.
        self._bar_interval     = cfg.get("trading.bar_interval_seconds", 60)
        self._last_bar_times:  Dict[str, float] = {}
        self._ws_started       = False
        self._ws_subscribed:   set = set()
        # Lockless symbol → set of trade_ids — supports multiple positions per
        # symbol (pyramid + bounce-back recovery). Each price tick iterates the
        # set so EVERY trade in that symbol is checked for exits.
        self._symbol_trade_map: Dict[str, Set[str]] = {}
        # Per-symbol staging area for intel contribution tags accumulated
        # during the current evaluation. Flushed onto the trade record at
        # entry, then reset. This lets gates / sizers / boosters tag what
        # they did without needing a trade_id (which doesn't exist yet
        # at evaluation time).
        self._intel_staging: Dict[str, List[str]] = {}
        # Semaphore: cap concurrent symbol evaluations to avoid Binance rate limits.
        # Raised from 5→10 on Linux server (4 vCPU handles 10 concurrent IO-bound evals).
        self._eval_semaphore   = threading.Semaphore(cfg.get("trading.eval_concurrency", 10))

        # Gate rejection audit — counts how many signals each gate killed
        self._rejection_counts: Dict[str, int] = {}
        self._signal_eval_count: int = 0
        # Cached closed-trade count for cold-start checks (refreshed every 5 min)
        self._closed_count_cache: int = -1
        self._closed_count_ts:    float = 0.0
        # Online direction learner: stores entry feature dict per trade_id so
        # update() can be called at close with the original entry context.
        self._odl_cache: Dict[str, dict] = {}
        # Guard: only subscribe MODE_CHANGED once even if start() is called twice
        self._mode_change_subscribed: bool = False
        # Per-symbol MTF cache: symbol → (mtf_dict, timestamp)
        # 1h/4h/1d data changes every 60-240 min — no need to refetch every 2 min.
        self._mtf_cache: Dict[str, tuple] = {}
        self._mtf_cache_ttl: float = 300.0   # 5 minutes

        # Capital always starts from config — never from checkpoint
        # (checkpoint only stores leverage unlock state and model versioning)
        self._initial_capital = self._capital
        if False:  # disabled block — kept for structure
            pass

        self._risk.set_capital(self._capital)

        # Close any stale DB open trades from previous sessions
        # so the dashboard always shows current-session trades only
        self._clear_stale_db_trades()

        log.info(f"Paper trader initialized. Capital: {self._capital:.2f} USDT")

    # ── Control ────────────────────────────────────────────────────────────────

    def _intel_tag(self, symbol: str, *names: str) -> None:
        """Append intelligence-contribution tag(s) for the given symbol's
        in-flight evaluation. Flushed onto the resulting PaperTrade at
        entry. Names should be short canonical strings ("LNN", "ATC",
        "DNA", "Hawkes", "ML-LSTM", "civ-veto-pass", etc.)."""
        try:
            bucket = self._intel_staging.setdefault(symbol, [])
            for n in names:
                if n and n not in bucket:
                    bucket.append(str(n))
        except Exception:
            pass

    def _clear_stale_db_trades(self) -> None:
        """Close all open paper trades in DB from previous sessions on startup."""
        try:
            from database.db_manager import get_open_trades, close_trade
            stale = get_open_trades(mode="paper")
            if stale:
                log.info(f"Clearing {len(stale)} stale paper trades from previous session")
                for t in stale:
                    close_trade(
                        trade_id    = str(t["trade_id"]),
                        exit_price  = float(t.get("entry_price", 0)),
                        exit_reason = "session_restart",
                        pnl_usdt    = 0.0,
                        pnl_pct     = 0.0,
                        mode        = "paper",
                    )
        except Exception as e:
            log.debug(f"Stale trade cleanup error: {e}")

    def _estimate_slippage(self, symbol: str, capital_usdt: float,
                            leverage: float) -> float:
        """
        Dynamic slippage estimate: expected_slippage_pct =
            order_notional / (avg_daily_volume_usdt × liquidity_factor)

        liquidity_factor = 0.001 → a $1,000 order on $1M daily volume = 0.10%
        Clamped [0.0001, 0.005] — never below 0.01% or above 0.5%.
        Falls back to flat 0.0002 (0.02%) if volume data unavailable.
        """
        try:
            from data.market_data import get_ohlcv as _ohlcv
            _df = _ohlcv(symbol, "1d", limit=3)
            if _df is not None and len(_df) >= 1 and "volume" in _df.columns:
                _last_close = float(_df["close"].iloc[-1])
                _avg_vol    = float(_df["volume"].mean())   # native asset volume
                _daily_vol_usdt = _avg_vol * _last_close
                if _daily_vol_usdt > 0:
                    _notional = capital_usdt * float(leverage)
                    _slip     = _notional / (_daily_vol_usdt * 0.001)
                    return float(max(0.0001, min(0.005, _slip)))
        except Exception:
            pass
        return self._slippage_pct   # flat fallback

    def set_capital(self, capital: float) -> None:
        """Editable from dashboard before starting."""
        with self._lock:
            self._capital         = capital
            self._initial_capital = capital
        self._risk.set_capital(capital)
        log.info(f"Paper capital set to {capital:.2f} USDT")

    def _gate_reject(self, gate: str) -> None:
        """Increment rejection counter and record in rejection shadow tracker."""
        self._rejection_counts[gate] = self._rejection_counts.get(gate, 0) + 1
        ctx = getattr(self, "_current_reject_ctx", {})
        if ctx.get("symbol") and ctx.get("entry_price", 0) > 0:
            try:
                from trading.rejection_tracker import get_rejection_tracker
                get_rejection_tracker().record_rejection(
                    gate       = gate,
                    symbol     = ctx["symbol"],
                    direction  = ctx.get("direction", 0),
                    entry_price= ctx["entry_price"],
                    confidence = ctx.get("confidence", 60.0),
                    regime     = ctx.get("regime", "unknown"),
                    strategy   = ctx.get("strategy", ""),
                )
            except Exception:
                pass

    def _below_minimum_trade_count(self):
        """Return whether paper trading is below the configured active trade floor."""
        try:
            min_trades = int(cfg.get("trading.min_concurrent_trades", 0) or 0)
        except Exception:
            min_trades = 0
        with self._lock:
            active_count = len(self._open_trades) + len(self._pending_entries)
        return active_count < min_trades, active_count, min_trades

    # ── Proactive exploration fill ─────────────────────────────────────────────

    def _open_proactive_exploration(self, symbol: str, idea_name: str) -> bool:
        """
        Open one proactive exploration trade for a specific idea on a symbol.

        Called by _proactive_exploration_fill() when open+pending count is
        below the user-configured minimum.  Bypasses all signal quality gates
        because the purpose is DATA COLLECTION, not profit — we need every
        idea to have enough trades to evaluate its performance fairly.

        Returns True if a PendingEntry was queued successfully.
        """
        try:
            from data.market_data import get_ohlcv
            from analysis.indicators import compute_all
            from analysis.signal_processor import enrich_dataframe

            df = get_ohlcv(symbol, "15m", limit=100, futures=True)
            if df is None or len(df) < 20:
                return False

            df = compute_all(df)
            df = enrich_dataframe(df)
            last = df.iloc[-1]

            # Current price (WebSocket price preferred, bar close fallback)
            try:
                from data.websocket_manager import get_price as _get_ws
                current_price = _get_ws(symbol) or 0.0
            except Exception:
                current_price = 0.0
            if not current_price or current_price <= 0:
                current_price = float(last.get("close", 0))
            if not current_price or current_price <= 0:
                return False

            # Simple direction: 5-bar trend sign
            close = df["close"].values
            direction = 1 if len(close) >= 6 and close[-1] > close[-6] else -1

            # ATR-based SL/TP (conservative, 1.5× ATR SL, 2:1 RR)
            atr = float(last.get("atr_14", 0) or 0)
            if atr <= 0:
                atr = current_price * 0.012   # default 1.2%
            sl_pct = float(min(0.030, max(0.008, atr / current_price * 1.5)))
            tp_pct = sl_pct * 2.0

            if direction == 1:
                sl = current_price * (1.0 - sl_pct)
                tp = current_price * (1.0 + tp_pct)
            else:
                sl = current_price * (1.0 + sl_pct)
                tp = current_price * (1.0 - tp_pct)

            sl, tp = self._risk.validate_sl_tp(current_price, sl, tp, direction)

            # Minimum exploration size (floor is enforced in _execute_pending)
            _expl_cap = max(50.0, self._initial_capital * 0.02)
            leverage  = 20
            try:
                from data.binance_client import get_quantity_precision
                _qp = get_quantity_precision(symbol)
                qty = max(round(_expl_cap * leverage / current_price, _qp),
                          10 ** -_qp)
            except Exception:
                qty = _expl_cap * leverage / current_price

            sizing = {"capital_usdt": _expl_cap, "leverage": leverage, "quantity": qty}

            # Regime
            regime = str(last.get("regime", "unknown") or "unknown")

            # Minimal AggregatedSignal stub so _execute_pending() can use it
            from strategies.selector import AggregatedSignal
            agg = AggregatedSignal(
                symbol          = symbol,
                direction       = direction,
                confidence      = 65.0,
                entry_price     = current_price,
                stop_loss       = sl,
                take_profit     = tp,
                regime          = regime,
                strategies_fired= ["proactive_exploration"],
                atr             = atr,
            )

            # Entry timing (tight pullback — don't wait long for proactive fills)
            _pb_pct     = 0.0008   # 0.08% pullback target
            limit_price = (current_price * (1.0 - _pb_pct) if direction == 1
                           else current_price * (1.0 + _pb_pct))

            with self._lock:
                if symbol in self._pending_entries:
                    return False
                if any(t.symbol == symbol for t in self._open_trades.values()):
                    return False
                self._pending_entries[symbol] = PendingEntry(
                    symbol          = symbol,
                    direction       = direction,
                    limit_price     = limit_price,
                    signal_price    = current_price,
                    sl              = sl,
                    tp              = tp,
                    sizing          = sizing,
                    agg_signal      = agg,
                    feat_vec        = None,
                    trade_type      = "exploration",
                    is_exploration  = True,
                    atc_trade_id    = "",
                    df_e            = df,
                    experiment_idea = idea_name,
                    max_wait_bars   = 6,
                )

            self._ensure_ws_subscribed(symbol)
            log.info(f"[ProactiveFill] {symbol} queued idea={idea_name} "
                     f"{'LONG' if direction==1 else 'SHORT'} "
                     f"cap=${sizing['capital_usdt']:.0f}")
            return True

        except Exception as _e:
            log.debug(f"[ProactiveFill] {symbol}/{idea_name} failed: {_e}")
            return False

    def _proactive_exploration_fill(self, scanned_symbols) -> None:
        """
        Fill trade slots below min_concurrent_trades with proactive exploration.

        When the user sets min_trades=6 and the bot only finds 2 real signals,
        this method opens the remaining 4 slots as exploration trades — each
        targeting the idea with the fewest closed trades so every idea gets
        an equal statistical sample before comparative analysis is done.

        Priority order for idea selection:
          1. Ideas never tested at all (total=0)
          2. Ideas with fewest trials (least tested)
          3. Ideas that are not suspended

        Called once per strategy loop cycle, AFTER the main signal evaluation.
        """
        try:
            below, current_count, min_count = self._below_minimum_trade_count()
            if not below or min_count <= 0:
                return

            fill_needed = min_count - current_count
            if fill_needed <= 0:
                return

            # Hard cap: never open more than max_proactive_concurrent_trades at once
            _max_proactive = int(cfg.get("trading.max_proactive_concurrent_trades", 2))
            with self._lock:
                _open_proactive = sum(
                    1 for t in self._open_trades.values()
                    if "proactive_exploration" in getattr(t, "strategies", [])
                )
            fill_needed = min(fill_needed, max(0, _max_proactive - _open_proactive))
            if fill_needed <= 0:
                log.debug(f"[ProactiveFill] Cap reached ({_open_proactive}/{_max_proactive} proactive trades open)")
                return

            # Symbols available for proactive exploration (not already occupied)
            with self._lock:
                occupied_symbols = (
                    {t.symbol for t in self._open_trades.values()}
                    | set(self._pending_entries.keys())
                )
            available = [
                s.symbol for s in scanned_symbols
                if s.symbol not in occupied_symbols
            ]
            if not available:
                return

            # Get least-tested ideas (fewest closed trades, non-suspended)
            try:
                from trading.idea_intelligence import get_idea_intelligence
                ideas = get_idea_intelligence().get_least_tested_ideas(
                    n=fill_needed * 3,  # extra candidates in case some symbols fail
                    exclude_suspended=True,
                )
            except Exception:
                from trading.idea_intelligence import ALL_EXPLORATION_IDEA_NAMES
                ideas = list(ALL_EXPLORATION_IDEA_NAMES[:fill_needed * 3])

            if not ideas:
                return

            filled    = 0
            idea_idx  = 0
            sym_idx   = 0

            while (filled < fill_needed
                   and sym_idx < len(available)
                   and idea_idx < len(ideas)):
                sym  = available[sym_idx]
                idea = ideas[idea_idx]
                sym_idx += 1   # always advance symbol (even on failure)

                if self._open_proactive_exploration(sym, idea):
                    filled    += 1
                    idea_idx  += 1   # advance idea only on success

            if filled > 0:
                log.info(
                    f"[ProactiveFill] Added {filled} exploration trade(s) "
                    f"to reach minimum of {min_count} "
                    f"(was {current_count} open/pending)"
                )

        except Exception as _e:
            log.debug(f"[ProactiveFill] error: {_e}")

    def _get_closed_trade_count(self) -> int:
        """Cached closed-trade count, refreshed every 5 minutes."""
        now = time.time()
        if now - self._closed_count_ts > 300:
            try:
                from database.db_manager import get_closed_trades
                self._closed_count_cache = len(get_closed_trades(limit=201))
            except Exception:
                self._closed_count_cache = 0
            self._closed_count_ts = now
        return self._closed_count_cache

    def get_rejection_stats(self) -> dict:
        """Return gate rejection counts for the dashboard audit panel."""
        total_rej = sum(self._rejection_counts.values())
        evaluated = self._signal_eval_count
        pass_rate = round(100.0 * max(0, evaluated - total_rej) / max(1, evaluated), 1)
        return {
            "by_gate":        dict(sorted(self._rejection_counts.items(),
                                          key=lambda x: -x[1])),
            "total_rejected": total_rej,
            "total_evaluated": evaluated,
            "pass_rate_pct":  pass_rate,
            "cold_start":     self._get_closed_trade_count() < 500,
            "n_closed":       self._get_closed_trade_count(),
        }

    def _on_paper_mode_change(self, data: dict) -> None:
        """Stop paper trading when the dashboard switches to live mode."""
        if data.get("mode") == "live" and self._running:
            log.info("[PaperTrader] Mode → live — stopping paper trader")
            self.stop()

    def start(self, symbols: List[str] = None) -> None:
        if self._running:
            log.warning("Paper trader already running")
            return

        self._scan_symbols = symbols or []
        self._running      = True

        # Generate unique session ID for this bot run — tags every trade opened
        self._session_id = str(uuid.uuid4())
        log.info(f"Paper session started: {self._session_id[:8]}…")

        # Register exit engine
        self._exit.start()

        # REST price poller — guaranteed price updates every 2s for open trades
        # Replaces WebSocket which has Windows compatibility issues
        self._price_thread = threading.Thread(
            target=self._rest_price_loop, daemon=True, name="paper-price-poll"
        )
        self._price_thread.start()

        self._main_thread = threading.Thread(
            target=self._strategy_loop, daemon=True, name="paper-strategy"
        )
        self._main_thread.start()

        self._snapshot_thread = threading.Thread(
            target=self._snapshot_loop, daemon=True, name="paper-snapshot"
        )
        self._snapshot_thread.start()

        self._interruptor_thread = threading.Thread(
            target=self._opportunity_interruptor_loop,
            daemon=True, name="paper-opp-interrupt"
        )
        self._interruptor_thread.start()

        # Bounce-Back Intelligence — monitors losing trades for recovery setups
        try:
            from ml.models.bounce_back import get_bounce_back
            get_bounce_back().start()
            # Subscribe to BOUNCE_BACK_SIGNAL — without this the recovery
            # signal is published but nothing consumes it, so no recovery
            # trade is ever opened (the user-reported "I don't see it" bug).
            from core.event_bus import subscribe as _subscribe, Events as _Ev
            _subscribe(_Ev.BOUNCE_BACK_SIGNAL, self._on_bounce_back_signal)
            log.info("Bounce-Back Intelligence started + signal subscribed")
        except Exception as _bbe:
            log.debug(f"[bounce_back] start failed: {_bbe}")

        # Force isotonic calibration run on startup with all available closed trades.
        # The calibrator normally runs after each incremental_update (every 6h),
        # but on bot restart we want it fitted immediately so new predictions use
        # the latest (confidence → real_WR) mapping. Requires ≥30 closed trades.
        try:
            if self._ensemble is not None and hasattr(self._ensemble, "calibrate_confidence"):
                if self._ensemble.calibrate_confidence():
                    log.info("[Startup] Isotonic calibrator refitted on latest closed trades")
                else:
                    log.debug("[Startup] Isotonic calibrator: not enough data yet (need ≥30)")
        except Exception as _cal_e:
            log.debug(f"[Startup] calibrate_confidence failed: {_cal_e}")

        # Subscribe to MODE_CHANGED once — stops this trader when user flips to live
        if not self._mode_change_subscribed:
            try:
                from core.event_bus import subscribe as _sub_mc, Events as _EvMC
                _sub_mc(_EvMC.MODE_CHANGED, self._on_paper_mode_change)
                self._mode_change_subscribed = True
            except Exception as _mce:
                log.debug(f"[paper_trader] MODE_CHANGED subscribe failed: {_mce}")

        publish(Events.BOT_STARTED, {"mode": "paper", "capital": self._capital})
        log.info(f"Paper trader started | capital=${self._capital:.2f} | symbols={len(self._scan_symbols)}")

    def stop(self) -> None:
        self._running = False
        ws_stop()
        self._exit.stop()
        self._save_checkpoint()
        publish(Events.BOT_STOPPED, {"mode": "paper"})
        log.info("Paper trader stopped")

    def emergency_close_all(self) -> int:
        """
        Close ALL open paper trades immediately at current market price.
        Fetches fresh prices via REST if WebSocket price is unavailable.
        Saves every closed trade to DB and training records.
        """
        closed = 0
        with self._lock:
            trade_ids = list(self._open_trades.keys())

        log.critical(f"[EMERGENCY] Closing {len(trade_ids)} open trades now")

        for tid in trade_ids:
            with self._lock:
                trade = self._open_trades.get(tid)
            if not trade:
                continue
            try:
                # Try WebSocket price first; fall back to REST API
                price = get_price(trade.symbol)
                if not price or price <= 0:
                    try:
                        from data.binance_client import get_client
                        result = get_client().futures_mark_price(symbol=trade.symbol)
                        price = float(result.get("markPrice") or result.get("price") or 0)
                    except Exception:
                        pass
                # Last resort: use last known price from the trade object
                if not price or price <= 0:
                    price = float(trade.current_price or trade.entry_price)

                self._close_trade(tid, price, "emergency_stop")
                closed += 1
                log.info(f"[EMERGENCY] Closed {trade.symbol} @ {price:.6f}")
            except Exception as _e:
                log.error(f"[EMERGENCY] Failed to close {trade.symbol}: {_e}")

        log.critical(f"[EMERGENCY] {closed}/{len(trade_ids)} trades closed and saved to DB")
        return closed

    def emergency_stop(self) -> int:
        """
        Dashboard emergency stop — closes all positions then stops the bot.
        Alias for emergency_close_all() + stop(), matching the dashboard's call.
        """
        closed = self.emergency_close_all()
        self.stop()
        return closed

    # ── Main strategy loop ────────────────────────────────────────────────────

    def _strategy_loop(self) -> None:
        """Periodically runs strategy selector on top-ranked symbols from scanner."""
        time.sleep(5)
        _last_ws_symbols: set = set()
        while self._running:
            try:
                top = self._scanner.get_top_symbols(self._top_n_symbols)
                symbols = [s.symbol for s in top] if top else self._scan_symbols

                # Start WebSocket once on first scan result
                if not self._ws_started:
                    self._bulk_ws_subscribe(symbols)

                # Skip evaluation when at max capacity — no free slots to open trades
                with self._lock:
                    open_count = len(self._open_trades)
                if open_count >= self._top_n_symbols:
                    time.sleep(5)
                    continue

                # ── B4: AlignmentGuardian partial authority at doctrine breach ──────
                # At drawdown > 40%, give AlignmentGuardian limited authority to
                # constrain trading even though full authority=0.0 (paper_sovereign).
                # It cannot stop the bot but can reduce capacity and raise conf floor.
                try:
                    _dd_pct = max(0.0, (self._initial_capital - self._capital)
                                  / max(self._initial_capital, 1.0) * 100.0)
                    if _dd_pct >= 40.0:
                        _meta_board_path = "storage/ai_civilization/meta_board_state.json"
                        import json as _jj, os as _oos
                        if _oos.path.exists(_meta_board_path):
                            _mb = _jj.loads(open(_meta_board_path).read())
                            _ag = _mb.get("last_verdicts", {}).get("AlignmentGuardian", {})
                            _ag_issues = _ag.get("issues", [])
                            _breach = any(i.get("code") == "DOCTRINE_DRAWDOWN_BREACH"
                                          for i in _ag_issues)
                            if _breach:
                                # Constrain: halve max concurrent + raise conf floor
                                _constrained_max = max(3, self._top_n_symbols // 2)
                                if open_count >= _constrained_max:
                                    log.info(f"[AlignmentGuardian] Doctrine breach "
                                             f"({_dd_pct:.1f}% DD) — capacity capped "
                                             f"at {_constrained_max}")
                                    time.sleep(10)
                                    continue
                                if self._min_confidence < 65.0:
                                    self._min_confidence = 65.0
                                    log.info("[AlignmentGuardian] Raised min_confidence "
                                             "to 65% (doctrine drawdown breach)")
                except Exception:
                    pass

                for symbol in symbols:
                    if not self._running:
                        break
                    # Re-check capacity before each symbol evaluation
                    with self._lock:
                        if len(self._open_trades) >= self._top_n_symbols:
                            break
                    now = time.time()
                    last = self._last_bar_times.get(symbol, 0)
                    if now - last < self._bar_interval:
                        continue
                    self._last_bar_times[symbol] = now
                    # Fire-and-forget: up to 5 evaluations run in parallel.
                    # Semaphore caps concurrency so we don't flood Binance API.
                    def _run(sym=symbol):
                        with self._eval_semaphore:
                            try:
                                self._evaluate_symbol(sym)
                            except Exception as _te:
                                log.debug(f"[eval-thread] {sym}: {_te}")
                    threading.Thread(target=_run, daemon=True,
                                     name=f"eval-{symbol}").start()

                # ── Proactive exploration fill ───────────────────────────────
                # After the main signal loop: if open+pending < min_trades,
                # fill remaining slots with targeted exploration trades.
                # Each fill picks the idea with fewest data points so all 20
                # ideas reach statistical significance as quickly as possible.
                try:
                    self._proactive_exploration_fill(top)
                except Exception as _pfe:
                    log.debug(f"[ProactiveFill] loop error: {_pfe}")

            except Exception as e:
                log.error(f"Strategy loop error: {e}")

            # ── GNN cache refresh (every 5 min via ensemble's internal TTL) ──
            # Builds cross-asset correlation graph so GNN can vote in predictions.
            try:
                if self._ensemble is not None and hasattr(self._ensemble, "update_gnn_predictions"):
                    import pandas as _pd
                    from data.market_data import get_ohlcv as _get_ohlcv_gnn
                    _gnn_syms = symbols[:10] if symbols else []
                    if _gnn_syms:
                        _price_cols = {}
                        for _gs in _gnn_syms:
                            _df_g = _get_ohlcv_gnn(_gs, "15m", limit=60)
                            if _df_g is not None and "close" in _df_g.columns:
                                _price_cols[_gs] = _df_g["close"].values
                        if len(_price_cols) >= 3:
                            _min_len = min(len(v) for v in _price_cols.values())
                            _prices_df = _pd.DataFrame(
                                {k: v[-_min_len:] for k, v in _price_cols.items()})
                            self._ensemble.update_gnn_predictions(_gnn_syms, _prices_df)
            except Exception:
                pass

            time.sleep(1)

    def _evaluate_symbol(self, symbol: str) -> None:
        """Run full analysis pipeline on one symbol and open/update trades."""
        self._signal_eval_count += 1
        # Sanitise symbol for Windows terminals that can't display non-ASCII
        _sym = symbol.encode("ascii", errors="replace").decode("ascii")
        try:
            # Skip symbols with non-ASCII names (e.g. Chinese characters) — Binance
            # futures API will reject them anyway
            if _sym != symbol:
                return

            # ── Reuse scanner's pre-computed df when fresh (< 5 min old) ──────
            # The scanner already ran compute_all + enrich_dataframe on this
            # symbol during its last scan cycle. Reusing it eliminates the
            # most expensive part of evaluation (50+ indicator computations).
            _scanner_score = self._scanner.get_symbol_score(symbol) if self._scanner else None
            _scanner_df_age = (time.time() - _scanner_score.scan_ts
                               if _scanner_score and _scanner_score.scan_ts > 0 else 9999)

            if _scanner_score and _scanner_score.df is not None and _scanner_df_age < 300:
                df_e = _scanner_score.df.copy()
                log.info(f"[eval] {_sym} reusing scanner df ({_scanner_df_age:.0f}s old)")
            else:
                # Scanner df stale or unavailable — full fetch + compute
                df = get_ohlcv(symbol, cfg.get("timeframes.primary", "15m"), limit=200)
                if df is None or len(df) < 50:
                    log.info(f"  {_sym}: insufficient data ({len(df) if df is not None else 0} rows)")
                    self._gate_reject("data_insufficient")
                    return
                log.info(f"[eval] {_sym} indicators...")
                df_e = compute_all(df)
                log.info(f"[eval] {_sym} enrich...")
                df_e = enrich_dataframe(df_e)

            if df_e is None or len(df_e) < 50:
                self._gate_reject("data_insufficient")
                return

            # Get current WS price (overrides last candle close for realism)
            ws_price = get_price(symbol)
            if ws_price:
                df_e.iloc[-1, df_e.columns.get_loc("close")] = ws_price

            # Advance rejection shadow tracker simulations for this symbol
            _current_bar_price = float(ws_price or df_e.iloc[-1]["close"])
            try:
                from trading.rejection_tracker import get_rejection_tracker
                get_rejection_tracker().on_price_update(symbol, _current_bar_price)
            except Exception:
                pass

            log.info(f"[eval] {_sym} mtf...")
            # MTF data — cached per-symbol for 5 min (1h/4h/1d bars don't change every 2 min)
            _mtf_cached = self._mtf_cache.get(symbol)
            if _mtf_cached and (time.time() - _mtf_cached[1]) < self._mtf_cache_ttl:
                mtf = _mtf_cached[0]
            else:
                mtf = get_multi_timeframe(symbol, futures=True)
                self._mtf_cache[symbol] = (mtf, time.time())

            log.info(f"[eval] {_sym} extras...")
            # Futures extras
            extras = {}
            try:
                extras = get_futures_extras(symbol)
            except Exception as _e:
                log.debug(f"[futures_extras] {symbol}: {_e}")

            # ── Enrich extras with on-chain advanced metrics ───────────────────
            # onchain_advanced (MVRV, NVT, exchange flow, whale, SSR) previously
            # ran as a background monitor but its output never reached the selector.
            try:
                from analysis.onchain_advanced import get_advanced_onchain
                _oc_data = get_advanced_onchain().get_signals()
                if _oc_data:
                    extras["onchain_composite"] = float(
                        _oc_data.get("composite_score", 0.0))
                    extras["onchain_bias"]      = _oc_data.get("bias", "neutral")
                    extras["btc_mvrv_z"]        = float(
                        _oc_data.get("btc", {}).get("mvrv_z", 0.0))
                    extras["btc_nvt"]           = float(
                        _oc_data.get("btc", {}).get("nvt", 30.0))
                    extras["macro_ssr"]         = float(
                        _oc_data.get("macro", {}).get("ssr", 50.0))
            except Exception as _e:
                log.debug(f"[onchain_advanced] {_sym}: {_e}")

            # ── Enrich extras with options market signals ──────────────────────
            # options_signals (PCR, IV, GEX, skew) previously produced outputs
            # that were never consumed by the strategy selector.
            try:
                from analysis.options_signals import get_options_monitor
                _opt_data = get_options_monitor().get_combined_bias()
                if _opt_data:
                    extras["options_combined_bias"] = float(
                        _opt_data.get("combined_bias", 0.0))
                    extras["options_btc_pcr"]       = float(
                        _opt_data.get("btc_pcr", 1.0))
                    extras["options_btc_iv"]        = float(
                        _opt_data.get("btc_iv", 0.0))
                    extras["options_gex_sign"]      = _opt_data.get("btc_gex_sign", "unknown")
                    extras["options_overall_bias"]  = _opt_data.get("overall_bias", "neutral")
            except Exception as _e:
                log.debug(f"[options_signals] {_sym}: {_e}")

            # ── Enrich extras with liquidation cascade features ────────────────
            # liquidation_cascade detector was started in main.py but its per-symbol
            # features were never pulled into the signal pipeline.
            try:
                from analysis.liquidation_cascade import get_cascade_detector
                _casc = get_cascade_detector()
                _casc_feats = _casc.get_cascade_features(symbol, df_e)
                if _casc_feats:
                    extras["cascade_risk"]       = float(
                        _casc_feats.get("cascade_risk", 0.0))
                    extras["cascade_direction"]  = int(
                        _casc_feats.get("direction", 0))
                    extras["cascade_imminent"]   = float(
                        _casc_feats.get("imminent", False))
                    extras["liq_volume_24h"]     = float(
                        _casc_feats.get("liq_volume_24h", 0.0))
            except Exception as _e:
                log.debug(f"[liquidation_cascade] {_sym}: {_e}")

            log.info(f"[eval] {_sym} signal...")

            # ML ensemble prediction
            ml_signal = None
            # Always build feature vector — needed for training records even when
            # no models are trained yet. ML prediction is separate.
            feat_vec = None
            try:
                feat_vec = build_feature_vector(symbol, df_e, mtf_data=mtf, extras=extras)
            except Exception as _fve:
                log.debug(f"feat_vec build error {symbol}: {_fve}")

            if self._ensemble and self._ensemble.is_trained and feat_vec is not None:
                try:
                    seq = build_sequence(symbol, df_e, seq_len=60, mtf_data=mtf, extras=extras)
                    # Uncertainty-aware prediction: high variance → penalise confidence
                    ml_signal = self._ensemble.predict_with_uncertainty(
                        feat_vec, seq, n_samples=8)
                    _unc = ml_signal.get("uncertainty", 0.0)
                    if _unc > 0.0:
                        ml_signal["confidence"] = ml_signal["confidence"] * max(0.5,
                                                                                 1.0 - _unc * 0.5)
                    self._intel_tag(symbol, "ML-Ensemble")

                    # ── Adversarial Signal Testing ─────────────────────────────
                    # 3 perturbations at σ=1% of feature std.
                    # fragile (direction flips) → ×0.75; robust (all consistent) → ×1.05
                    try:
                        _adv_mult = self._ensemble.predict_adversarial_check(feat_vec, seq)
                        if _adv_mult != 1.0 and ml_signal:
                            ml_signal["confidence"] = float(
                                ml_signal.get("confidence", 0) * _adv_mult)
                            _adv_tag = "fragile" if _adv_mult < 1 else "robust"
                            self._intel_tag(symbol, f"AdversarialCheck-{_adv_tag}")
                    except Exception:
                        pass
                except Exception as e:
                    log.debug(f"ML predict error {symbol}: {e}")

            # ── Symbolic Regression formula signal ────────────────────────────
            # SymbolicStrategyAdapter evaluates the best evolved GP formula against
            # current feature values. Formulas are loaded from disk on each call —
            # no restart needed when new formulas are discovered by background evolution.
            if feat_vec is not None and ml_signal:
                try:
                    from ml.symbolic_regression import get_symbolic_adapter
                    from ml.features import get_feature_names
                    _feat_names = get_feature_names()
                    if _feat_names and len(_feat_names) == len(feat_vec):
                        _feat_dict = dict(zip(_feat_names, feat_vec.tolist()))
                        _sym_sig = get_symbolic_adapter().get_entry_signal(_feat_dict,
                                                                            threshold=0.3)
                        # If symbolic formula agrees with ML direction, add +3% confidence
                        # If disagrees, subtract 2% confidence (slight penalty for contradiction)
                        _ml_dir = ml_signal.get("direction", 0)
                        _sym_dir = _sym_sig.get("direction", 0)
                        _sym_str = _sym_sig.get("strength", 0.0)
                        if _sym_dir != 0 and _ml_dir != 0:
                            if _sym_dir == _ml_dir:
                                ml_signal["confidence"] = min(100,
                                    ml_signal.get("confidence", 0) + _sym_str * 3)
                                self._intel_tag(symbol, "SymbolicReg")
                            else:
                                ml_signal["confidence"] = max(0,
                                    ml_signal.get("confidence", 0) - _sym_str * 2)
                except Exception as _e:
                    log.debug(f"[symbolic_regression] signal failed [{symbol}]: {_e}")

            # RL ensemble signal
            if self._rl_ensemble and self._rl_ensemble.is_trained and ml_signal:
                try:
                    feat_vec_np = build_feature_vector(symbol, df_e)
                    if feat_vec_np is not None:
                        portfolio_state = np.array([0., 0., 0., 0., 0., 0.], dtype=np.float32)
                        obs = np.concatenate([feat_vec_np, portfolio_state])
                        rl_sig = self._rl_ensemble.predict(obs)
                        if rl_sig["signal"] == ml_signal.get("signal", 0):
                            ml_signal["confidence"] = min(100, ml_signal.get("confidence", 0) + 5)
                            self._intel_tag(symbol, "RL-Ensemble")
                except Exception as _e:
                    log.debug(f"[rl_ensemble] predict failed [{symbol}]: {_e}")

            # Get sentiment from last DB snapshot
            sentiment_score = 0.0
            fg_score = None
            try:
                from database.db_manager import get_latest_sentiment
                sent = get_latest_sentiment()
                if sent:
                    sentiment_score = float(sent.composite_sentiment or 0)
                    fg_score = sent.fear_greed_index
            except Exception as _e:
                log.debug(f"[sentiment] get_latest_sentiment failed: {_e}")

            # Run strategy selector
            agg_signal = self._selector.get_signal(
                symbol, df_e, mtf_data=mtf,
                sentiment_score=sentiment_score,
                fg_score=fg_score,
                onchain=extras,
                ml_signal=ml_signal,
            )
            # Tag the strategies that fired into the contribution log
            try:
                for _sname in (agg_signal.strategies_fired or [])[:5]:
                    self._intel_tag(symbol, f"strat:{_sname}")
                if sentiment_score and abs(float(sentiment_score)) > 0.1:
                    self._intel_tag(symbol, "Sentiment")
                if extras.get("onchain_composite"):
                    self._intel_tag(symbol, "OnChain")
                if extras.get("options_combined_bias"):
                    self._intel_tag(symbol, "Options")
                if extras.get("cascade_risk", 0) > 0.3:
                    self._intel_tag(symbol, "LiquidationCascade")
            except Exception:
                pass

            # Paper threshold 45%: calibrated to what the confidence formula
            # actually produces in ranging regime without trained ML (42-47%).
            # In ranging, only 22/60 strategies run → typical peak confidence 47%.
            # 50% was unreachable → 0 trades → no ML training → infinite deadlock.
            # 45% is the minimum that lets real signals through.
            # Quality protection: 17-gate pipeline still filters from here.
            _paper_min_conf = 45.0
            _sig_ok = (agg_signal.direction != 0
                       and agg_signal.confidence >= _paper_min_conf
                       and agg_signal.entry_price > 0)
            if not _sig_ok:
                log.info(f"Signal not met [{symbol}]: dir={agg_signal.direction} "
                         f"conf={agg_signal.confidence:.1f}% "
                         f"strats={agg_signal.strategies_fired}")
                self._gate_reject("signal_not_met")
                return

            # ── Gate Challenger setup ─────────────────────────────────────
            # Below 500 trades the bot cannot yet reliably separate winners
            # from losers, so we raise the challenge rate dramatically to let
            # more "blocked" signals through as minimum-size explorations.
            # This implements Suggestion 4: convert hard blocks → tiny explorations.
            #
            #   < 200 trades  → 25% challenge rate (aggressive learning mode)
            #   200–499 trades → 15% challenge rate (moderate learning mode)
            #   500+ trades   → 5%  challenge rate  (normal gate authority)
            _trade_count_for_challenge = self._get_closed_trade_count()
            if _trade_count_for_challenge < 200:
                _challenge_rate = 0.25
            elif _trade_count_for_challenge < 500:
                _challenge_rate = 0.15
            else:
                _challenge_rate = 0.05

            import random as _gate_rnd
            _gate_challenge: str | None = None

            # Store signal context so _gate_reject() can forward it to
            # the RejectionTracker without needing updates at every call site.
            self._current_reject_ctx = {
                "symbol":     symbol,
                "direction":  agg_signal.direction,
                "entry_price":agg_signal.entry_price,
                "confidence": agg_signal.confidence,
                "regime":     agg_signal.regime,
                "strategy":   (agg_signal.strategies_fired[0]
                               if agg_signal.strategies_fired else ""),
            }

            # ── Meta-AI: ATC + Circuit Breaker ────────────────────────────
            _atc_trade_id = None
            try:
                from meta_ai.controller import get_meta_ai
                _meta = get_meta_ai()
                _portfolio_state = {
                    "heat_pct":       self._risk.get_portfolio_heat() * 100
                                      if hasattr(self._risk, "get_portfolio_heat") else 0,
                    "n_open":         len(self._open_trades),
                    "capital_pct":    self._capital / max(self._initial_capital, 1) * 100,
                    "drawdown_pct":   max(0, (self._initial_capital - self._capital)
                                         / self._initial_capital * 100),
                    "daily_pnl_pct":  0.0,
                    "win_rate":       0.5,
                }
                _meta_result = _meta.on_signal(
                    symbol       = symbol,
                    signal_scores= agg_signal.signal_scores,
                    agg_signal   = agg_signal,
                    df           = df_e,
                    portfolio_state = _portfolio_state,
                )
                # Circuit breaker gate
                if not _meta_result.get("cb_allowed", True):
                    log.debug(f"[CB] {symbol} blocked: {_meta_result.get('cb_reason')}")
                    self._gate_reject("circuit_breaker")
                    return
                # ATC can veto a skip (direction=0) or override direction
                _atc_dec = _meta_result.get("atc_decision")
                _atc_trade_id = _meta_result.get("_atc_trade_id")
                # is_skip checks direction==0; only veto when ATC actually decided
                # (not passthrough/error — those have source != "atc")
                if _atc_dec and _atc_dec.is_skip and _atc_dec.source == "atc":
                    log.debug(f"[ATC] {symbol} vetoed by ATC")
                    self._gate_reject("atc_veto")
                    return
                # Both ATC + CircuitBreaker passed
                self._intel_tag(symbol, "ATC", "CircuitBreaker")
            except Exception as _e:
                log.warning(f"[meta_ai] on_signal FAILED [{symbol}] — ATC/CB skipped: {_e}")

            # ── C6: Hawkes Endogeneity Gate ───────────────────────────────────
            # Hawkes process already detects stop-hunt environments but only
            # logged — trades still opened. Now wire it to the entry gate.
            # branching > 0.85 = fragile order book, stop-hunt risk elevated.
            # branching > 0.95 = extreme, block trade entirely.
            try:
                from analysis.hawkes_order_flow import get_hawkes_features
                _hk = get_hawkes_features(symbol, df_e)
                _branching = float(_hk.get("hawkes_branching", 0.0))
                if _branching > 0.95:
                    if not _gate_challenge and _gate_rnd.random() < _challenge_rate:
                        _gate_challenge = "HAWKES"
                        log.info(f"[GateChallenge] {symbol} HAWKES gate challenged "
                                 f"(branching={_branching:.3f}) — 5% micro-exploration")
                    else:
                        log.info(f"[HawkesGate] {symbol} BLOCKED: "
                                 f"branching={_branching:.3f} (extreme stop-hunt risk)")
                        self._gate_reject("hawkes_gate")
                        return
                if _branching > 0.85:
                    log.debug(f"[HawkesGate] {symbol} confidence -15%: "
                              f"branching={_branching:.3f}")
                    agg_signal = agg_signal.__class__(
                        **{**vars(agg_signal),
                           "confidence": agg_signal.confidence * 0.85}
                    )
            except Exception as _hke:
                log.debug(f"[HawkesGate] check error [{symbol}]: {_hke}")

            # ── Liquid Neural Network anomaly gate ────────────────────────────
            # Block trade if LNN detects extreme market anomaly (score > 0.75).
            # Anomaly = current OHLCV pattern is statistically far from the
            # LTC autoencoder's learned "normal market" state — potential
            # manipulation, flash crash, or stop-hunt environment.
            try:
                from analysis.liquid_anomaly_detector import get_anomaly_score
                _anom = get_anomaly_score(symbol, df_e)
                if _anom.get("anomaly_gate", False):
                    log.info(f"[LNN] {symbol} blocked — anomaly score "
                             f"{_anom['anomaly_score']:.2f} > 0.75 (market abnormal)")
                    self._gate_reject("lnn_anomaly")
                    return
                self._intel_tag(symbol, "LNN")
            except Exception as _lnne:
                log.debug(f"[LNN] anomaly check error [{symbol}]: {_lnne}")

            # ── Strategy Coroner gate ─────────────────────────────────────────
            # Block entries from consistently losing strategies.
            _strategy_size_mult = 1.0
            try:
                from strategies.strategy_coroner import get_strategy_coroner
                _coroner = get_strategy_coroner()
                _strat_fired = (agg_signal.strategies_fired[0]
                                if agg_signal.strategies_fired else "unknown")
                _allow_coroner_min_fill = False
                if _coroner.is_suspended(_strat_fired):
                    _below_min, _active_count, _min_trades = self._below_minimum_trade_count()
                    _allow_coroner_min_fill = (
                        self._mode == "paper"
                        and _below_min
                        and cfg.get("trading.paper_coroner_min_fill", True)
                    )
                    if _allow_coroner_min_fill:
                        _gate_challenge = "CORONER"
                        log.info(
                            f"[CoronerFill] {symbol} allowing micro-exploration: "
                            f"strategy '{_strat_fired}' suspended, "
                            f"active={_active_count}/{_min_trades}"
                        )
                        self._intel_tag(symbol, "CoronerChallenge")
                if _coroner.is_suspended(_strat_fired) and not _allow_coroner_min_fill:
                    log.info(f"[Coroner] {symbol} BLOCKED — strategy '{_strat_fired}' suspended")
                    self._gate_reject("strategy_coroner")
                    return
                _strategy_size_mult = _coroner.get_size_multiplier(_strat_fired)
                if _strategy_size_mult < 1.0:
                    log.debug(f"[Coroner] {symbol} on watch-list — size ×{_strategy_size_mult}")
                self._intel_tag(symbol, "StrategyCoroner")
            except Exception as _ce:
                log.debug(f"[Coroner] gate error [{symbol}]: {_ce}")

            # ── F1: Cognitive Immune System gate ──────────────────────────────
            # Applies size multipliers and confidence adjustments from immune
            # system's 5 pattern checks (cult, ideology lock, fake alpha, etc.)
            _immune_size_mult = 1.0
            try:
                from meta_ai.cognitive_immune_system import get_cognitive_immune
                _immune = get_cognitive_immune()
                _imm_strat = (agg_signal.strategies_fired[0]
                              if agg_signal.strategies_fired else "")
                _immune_size_mult = _immune.get_size_mult(_imm_strat)
                _conf_adj = _immune.get_conf_adjustment(_imm_strat)
                # Global adjustments (ideology lock SHORT boost, drift penalty)
                _conf_adj += _immune.get_conf_adjustment("_global_short_boost") \
                    if agg_signal.direction == -1 else 0.0
                _conf_adj += _immune.get_conf_adjustment("_global_drift_penalty")
                if _conf_adj != 0.0:
                    agg_signal = agg_signal.__class__(
                        **{**vars(agg_signal),
                           "confidence": max(0.0, agg_signal.confidence + _conf_adj)}
                    )
            except Exception as _imme:
                log.debug(f"[Immune] gate error [{symbol}]: {_imme}")

            # ── C3: Strategy-specific confidence floors ──────────────────────
            # Derived from actual WR data: high-trade-count strategies with
            # poor WR need higher confidence to be worth entering.
            _STRAT_CONF_FLOORS = {
                "ema_cross":        70.0,   # WR=28.9% → needs very strong signal
                "harmonic_pattern": 70.0,   # WR=0% (only 2 trades, unreliable)
                "wyckoff_phase":    65.0,   # WR=50% but wins tiny, losses large
                "parabolic_sar":    65.0,   # WR=38.7% in paper so far
                "roc_momentum":     60.0,   # WR=42.7%
                "dual_momentum":    62.0,   # WR=41.5%
                "cvd_momentum":     58.0,   # WR=37.8%
            }
            _cf_strat = (agg_signal.strategies_fired[0]
                         if agg_signal.strategies_fired else "")
            _cf_floor = _STRAT_CONF_FLOORS.get(_cf_strat, 0.0)
            if _cf_floor > 0 and agg_signal.confidence < _cf_floor:
                if _gate_challenge == "CORONER":
                    log.info(
                        f"[CoronerFill] {symbol} bypassing confidence floor for "
                        f"micro-exploration: {_cf_strat} "
                        f"{agg_signal.confidence:.1f}% < {_cf_floor}%"
                    )
                else:
                    log.debug(f"[ConfFloor] {symbol} '{_cf_strat}' conf="
                              f"{agg_signal.confidence:.1f}% < floor {_cf_floor}%")
                    self._gate_reject("conf_floor")
                    return

            # ── C2: Strategy Trade Quota ─────────────────────────────────────
            # Cap any single strategy at 25% of max concurrent slots to prevent
            # monoculture (dual_momentum was 35% of all trades and losing).
            _quota_strat = (agg_signal.strategies_fired[0]
                            if agg_signal.strategies_fired else "")
            if _quota_strat:
                with self._lock:
                    _strat_count = sum(
                        1 for t in self._open_trades.values()
                        if _quota_strat in getattr(t, "strategies", [])
                    )
                _quota_max = max(1, int(self._top_n_symbols * 0.25))
                if _strat_count >= _quota_max:
                    log.debug(f"[QuotaGate] {symbol} '{_quota_strat}' at quota "
                              f"({_strat_count}/{_quota_max})")
                    self._gate_reject("strategy_quota")
                    return

            # ── Regime-Direction Gate ─────────────────────────────────────────
            # Data (1007 trades): dual_momentum/roc_momentum LONGs in high_vol
            # lose -$151 and -$73 respectively, while their SHORTs profit.
            # Block LONG entries from momentum-chasing strategies in high_vol;
            # linreg_trend, cvd_momentum, macd_trend LONGs in high_vol stay open
            # (they are profitable in high_vol: +$97, +$31, no ban needed).
            _HIGHVOL_LONG_BANNED = frozenset({
                "dual_momentum", "roc_momentum", "parabolic_sar", "wyckoff_phase"
            })
            # B6: ema_cross is 78% SHORT and those shorts lose -$108 (28.9% WR).
            # Block ema_cross SHORTs in bull/recovery regimes where upside bias holds.
            _BULL_SHORT_BANNED = frozenset({"ema_cross"})
            _rdg_strat = (agg_signal.strategies_fired[0]
                          if agg_signal.strategies_fired else "")
            if (agg_signal.direction == 1
                    and agg_signal.regime == "high_volatility"
                    and _rdg_strat in _HIGHVOL_LONG_BANNED):
                if not _gate_challenge and _gate_rnd.random() < _challenge_rate:
                    _gate_challenge = "REGIME"
                    log.info(f"[GateChallenge] {symbol} REGIME gate challenged "
                             f"('{_rdg_strat}' high_vol LONG) — 5% micro-exploration")
                else:
                    log.info(f"[RegimeGate] {symbol} LONG blocked: "
                             f"'{_rdg_strat}' has negative edge in high_vol regime")
                    self._gate_reject("regime_direction")
                    return
            if (agg_signal.direction == -1
                    and agg_signal.regime in ("bull", "recovery")
                    and _rdg_strat in _BULL_SHORT_BANNED):
                if not _gate_challenge and _gate_rnd.random() < _challenge_rate:
                    _gate_challenge = "REGIME"
                    log.info(f"[GateChallenge] {symbol} REGIME gate challenged "
                             f"('{_rdg_strat}' bull SHORT) — 5% micro-exploration")
                else:
                    log.info(f"[RegimeGate] {symbol} SHORT blocked: "
                             f"'{_rdg_strat}' has negative edge in {agg_signal.regime} regime")
                    self._gate_reject("regime_direction")
                    return

            # ── Winner Pattern Miner / Meta-Failure / Direction Bias ─────────
            # Disabled until 1000 closed trades — insufficient data for reliable
            # predictions; their compounded multipliers over-filter good signals.
            # At 1000+ trades: all three re-activate with half-weight (multipliers
            # compressed 50% toward 1.0 so no single gate dominates).
            _miner_size_mult    = 1.0
            _meta_fail_size_mult = 1.0
            _dir_bias_size_mult  = 1.0
            _trio_active = _trade_count_for_challenge >= 1000

            def _half_weight(m: float) -> float:
                return 1.0 + (m - 1.0) * 0.5   # compress toward 1.0 by 50%

            if _trio_active:
                # WinnerMiner
                try:
                    from ml.winner_pattern_miner import get_winner_pattern_miner
                    _mr = get_winner_pattern_miner().get_scoring(
                        strategy   = (agg_signal.strategies_fired[0]
                                      if agg_signal.strategies_fired else ""),
                        regime     = agg_signal.regime,
                        direction  = agg_signal.direction,
                        confidence = agg_signal.confidence,
                    )
                    _miner_size_mult = _half_weight(_mr.get("size_mult", 1.0))
                    _mc_adj = _mr.get("confidence_adj", 0.0) * 0.5
                    if _mc_adj != 0.0:
                        agg_signal = agg_signal.__class__(
                            **{**vars(agg_signal),
                               "confidence": max(0.0, agg_signal.confidence + _mc_adj)})
                    log.debug(f"[WinnerMiner] {symbol} ×{_miner_size_mult:.2f} (half-wt)")
                    self._intel_tag(symbol, "WinnerMiner")
                except Exception as _wme:
                    log.debug(f"[WinnerMiner] error [{symbol}]: {_wme}")

                # MetaFailure Predictor
                try:
                    from ml.meta_failure_predictor import get_meta_failure_predictor
                    _mfp_strat = (agg_signal.strategies_fired[0]
                                  if agg_signal.strategies_fired else "")
                    if _mfp_strat:
                        _mfpr = get_meta_failure_predictor().score(
                            strategy=_mfp_strat, current_regime=agg_signal.regime)
                        _meta_fail_size_mult = _half_weight(_mfpr.get("size_mult", 1.0))
                        _mfp_adj = _mfpr.get("confidence_adj", 0.0) * 0.5
                        if _mfp_adj != 0.0:
                            agg_signal = agg_signal.__class__(
                                **{**vars(agg_signal),
                                   "confidence": max(0.0, agg_signal.confidence + _mfp_adj)})
                        # Block action still honoured but no gate challenge (half-weight era)
                        if _mfpr.get("action") == "block":
                            log.info(f"[MetaFail] {symbol} '{_mfp_strat}' block (half-wt) — "
                                     f"{_mfpr.get('reasoning','')}")
                            self._gate_reject("meta_failure")
                            return
                        log.debug(f"[MetaFail] {symbol} ×{_meta_fail_size_mult:.2f} (half-wt)")
                        self._intel_tag(symbol, "MetaFail")
                except Exception as _mfpe:
                    log.debug(f"[MetaFail] error [{symbol}]: {_mfpe}")

                # Direction Bias Learner
                try:
                    from ml.direction_bias_learner import get_direction_bias
                    _dbr = get_direction_bias().score(
                        symbol    = symbol,
                        strategy  = (agg_signal.strategies_fired[0]
                                     if agg_signal.strategies_fired else ""),
                        regime    = agg_signal.regime,
                        direction = agg_signal.direction,
                    )
                    _dir_bias_size_mult = _half_weight(_dbr.get("size_mult", 1.0))
                    _db_adj = _dbr.get("confidence_adj", 0.0) * 0.5
                    if _db_adj != 0.0:
                        agg_signal = agg_signal.__class__(
                            **{**vars(agg_signal),
                               "confidence": max(0.0, agg_signal.confidence + _db_adj)})
                    if _dbr.get("action") == "block":
                        log.info(f"[DirBias] {symbol} block (half-wt) — {_dbr.get('reasoning','')}")
                        self._gate_reject("direction_bias")
                        return
                    log.debug(f"[DirBias] {symbol} ×{_dir_bias_size_mult:.2f} (half-wt)")
                    self._intel_tag(symbol, "DirBias")
                except Exception as _dbe:
                    log.debug(f"[DirBias] error [{symbol}]: {_dbe}")

            # Online Direction Learner — runs every trade regardless of trio gate
            # Phase 0 (< 200 trades): shadow only, weight=0, no effect on signal.
            # Phase 1-3 (200-1000+): applies confidence penalty when it disagrees.
            try:
                from ml.online_direction_learner import get_direction_learner
                _fired = agg_signal.strategies_fired or []
                _odl_lv = {s: 1.0 for s in _fired} if agg_signal.direction == 1 else {}
                _odl_sv = {s: 1.0 for s in _fired} if agg_signal.direction == -1 else {}
                _odl_mkt = {"confidence": agg_signal.confidence}
                _odl_dir, _odl_prob, _odl_wt = get_direction_learner().predict(
                    long_votes=_odl_lv, short_votes=_odl_sv,
                    signal_scores={}, regime=agg_signal.regime, market=_odl_mkt,
                )
                # Store for update() at close — keyed by symbol (overwritten each entry)
                self._odl_cache[symbol] = {
                    "long_votes": _odl_lv, "short_votes": _odl_sv,
                    "regime": agg_signal.regime, "market": _odl_mkt,
                    "direction": agg_signal.direction,
                }
                # Apply confidence penalty only when learner disagrees and has authority
                if _odl_wt > 0 and _odl_dir != 0 and _odl_dir != agg_signal.direction:
                    _odl_adj = -5.0 * _odl_wt   # max -3% at full weight 0.6
                    agg_signal = agg_signal.__class__(
                        **{**vars(agg_signal),
                           "confidence": max(0.0, agg_signal.confidence + _odl_adj)})
                log.debug(f"[ODL] {symbol} dir={_odl_dir} prob_long={_odl_prob:.2f} "
                          f"wt={_odl_wt:.2f}")
                self._intel_tag(symbol, "ODL")
            except Exception as _odle:
                log.debug(f"[ODL] error [{symbol}]: {_odle}")
            else:
                log.debug(f"[TrioGates] {symbol} skipped — {_trade_count_for_challenge}/1000 trades")

            # ── Trade DNA Sequencer ───────────────────────────────────────────
            # Score this signal against winner fingerprints (0-100).
            # < 40 = reject (save fees), 40-59 = reduce size, ≥ 60 = approve.
            _dna_size_mult = 1.0
            _dna_score     = 60    # neutral default
            try:
                from ml.models.trade_dna import get_trade_dna
                _dna = get_trade_dna()
                _dna_result = _dna.score(
                    df              = df_e,
                    strategy_name   = (agg_signal.strategies_fired[0]
                                       if agg_signal.strategies_fired else ""),
                    regime          = agg_signal.regime,
                    direction       = agg_signal.direction,
                    funding_rate    = 0.0,
                    mfe_ratio       = 0.0,
                    mae_ratio       = 0.0,
                    confidence      = agg_signal.confidence,
                )
                _dna_score     = _dna_result.get("score", 60)
                _dna_action    = _dna_result.get("action", "approve")
                _dna_size_mult = _dna_result.get("size_mult", 1.0)
                if _dna_action == "reject":
                    if self._get_closed_trade_count() < 500:
                        # Data maturity guard: DNA cannot hard-reject before 500 closed trades.
                        # With <500 trades, patterns are statistically unreliable — size down instead.
                        log.debug(f"[DNA] {symbol} DATA-GUARD would-reject (score={_dna_score}/100) "
                                  f"— sizing ×0.5 until 500 closed trades")
                        _dna_size_mult = 0.5
                    elif not _gate_challenge and _gate_rnd.random() < _challenge_rate:
                        _gate_challenge = "DNA"
                        log.info(f"[GateChallenge] {symbol} DNA gate challenged "
                                 f"(score={_dna_score}/100) — 5% micro-exploration")
                    elif _gate_challenge:
                        pass   # already challenging another gate — let it through
                    else:
                        log.info(f"[DNA] {symbol} REJECTED — score={_dna_score}/100 "
                                 f"({_dna_result.get('reasoning', '')})")
                        self._gate_reject("trade_dna")
                        return
                elif _dna_action == "reduce":
                    log.debug(f"[DNA] {symbol} REDUCE — score={_dna_score}/100")
                self._intel_tag(symbol, "TradeDNA")
            except Exception as _de:
                log.debug(f"[DNA] score error [{symbol}]: {_de}")

            # ── Debate Council ────────────────────────────────────────────────
            # 3-agent adversarial debate: Advocate vs Devil's Advocate,
            # Arbiter weighs by reputation and decides execution parameters.
            _debate_size_mult = 1.0
            _debate_defer_pct = 0.0
            try:
                from meta_ai.debate_council import get_debate_council
                import datetime as _dt
                _council = get_debate_council()
                _heat = (self._risk.get_portfolio_heat()
                         if hasattr(self._risk, "get_portfolio_heat") else 0.0)
                _verdict = _council.debate(
                    signal_confidence = agg_signal.confidence,
                    dna_score         = _dna_score,
                    strategy          = (agg_signal.strategies_fired[0]
                                         if agg_signal.strategies_fired else "unknown"),
                    regime            = agg_signal.regime,
                    mfe_ratio         = 0.0,
                    mae_ratio         = 0.0,
                    capital_heat      = float(_heat),
                    n_open_trades     = len(self._open_trades),
                    hour              = _dt.datetime.utcnow().hour,
                )
                if _verdict.decision == "REJECT":
                    if self._get_closed_trade_count() < 500:
                        # Data maturity guard: Debate cannot hard-reject before 500 trades.
                        # Council reputations need volume to be meaningful.
                        log.info(f"[Debate] {symbol} DATA-GUARD would-reject — "
                                 f"reducing size ×0.5 instead (need 500 trades to enforce)")
                        _debate_size_mult = 0.5
                    else:
                        log.info(f"[Debate] {symbol} REJECTED — {_verdict.reasoning}")
                        self._gate_reject("debate_council")
                        return
                _debate_size_mult = _verdict.size_multiplier
                _debate_defer_pct = _verdict.defer_pct
                self._intel_tag(symbol, "DebateCouncil")
                if _verdict.decision != "APPROVE" or _debate_size_mult != 1.0:
                    log.debug(f"[Debate] {symbol} {_verdict.decision} "
                              f"×{_debate_size_mult:.1f} — {_verdict.reasoning[:80]}")
            except Exception as _dbe:
                log.debug(f"[Debate] error [{symbol}]: {_dbe}")

            # Check risk rules
            allowed, reason = self._risk.can_open_trade(
                symbol, agg_signal.direction, agg_signal.confidence
            )
            if not allowed:
                log.debug(f"Trade blocked [{symbol}]: {reason}")
                self._gate_reject("risk_manager")
                return

            # ── Volatility Regime Forecaster gate ────────────────────────────
            # Predicts P(vol spike in next 4h). If > 0.85, block entry entirely.
            # If 0.65-0.85, apply a 0.70× size multiplier (added to combined mult).
            _vol_size_mult = 1.0
            try:
                from analysis.volatility_forecaster import get_vol_spike_probability
                from data.market_data import get_futures_extras as _get_fe_vf
                _fe_vf = _get_fe_vf(symbol)
                _vf_result = get_vol_spike_probability(
                    symbol=symbol,
                    df=df_e,
                    current_regime=agg_signal.regime,
                    funding_accel=float(_fe_vf.get("funding_accel", 0.0)),
                    oi_velocity=float(_fe_vf.get("oi_velocity", 0.0)),
                    oi_level=float(_fe_vf.get("open_interest", 1.0)) or 1.0,
                )
                _vol_action = _vf_result.get("action", "normal")
                if _vol_action == "block_entries":
                    log.info(f"[VolForecaster] {symbol} BLOCKED — P(vol_spike)="
                             f"{_vf_result['vol_spike_probability']:.2f} > 0.85")
                    self._gate_reject("vol_forecaster")
                    return
                _vol_size_mult = float(_vf_result.get("size_mult", 1.0))
            except Exception as _vfe:
                log.debug(f"[VolForecaster] {symbol}: {_vfe}")

            # ── AI Civilization veto (paper_sovereign + live opt-in) ─────────
            # Wired so the civilization actually steers trades instead of
            # observing them. veto authority is read from civ.control_mode;
            # in paper_sovereign it is 1.0, in live modes it activates only
            # when the dashboard "Civ-controls-Live" toggle is on.
            try:
                from ai_civilization.hooks import pre_trade_risk_check
                _civ_ok, _civ_reason = pre_trade_risk_check({
                    "symbol":     symbol,
                    "direction":  agg_signal.direction,
                    "confidence": agg_signal.confidence,
                    "regime":     agg_signal.regime,
                })
                if not _civ_ok:
                    log.info(f"[civ-veto] {symbol} REJECTED — {_civ_reason}")
                    self._gate_reject("civ_veto")
                    return
                self._intel_tag(symbol, "civ-veto-pass")
            except Exception as _ce:
                log.debug(f"[civ-veto] error [{symbol}]: {_ce}")

            # ── Civilization Council full deliberation ────────────────────────
            # AlphaArchitect + CatastropheIntelligence + ExecutiveCapitalGovernor
            # pipeline. Conservative contract: can only downgrade size or reject,
            # never upgrades beyond the bot's own calculation.
            _civ_council_size_mult = 1.0
            _civ_council_sl_tighten = 0.0
            try:
                from ai_civilization.hooks import evaluate_trade_signal as _civ_eval
                from datetime import datetime, timezone as _tz
                _civ_verdict = _civ_eval(
                    signal_confidence = agg_signal.confidence,
                    dna_score         = float(_dna_score)
                                        if "_dna_score" in dir() else 50.0,
                    strategy          = (agg_signal.strategies_fired[0]
                                         if agg_signal.strategies_fired else "unknown"),
                    regime            = agg_signal.regime or "unknown",
                    mfe_ratio         = 0.0,
                    mae_ratio         = 0.0,
                    capital_heat      = float(
                        getattr(self._risk, "capital_heat", 0.0) or 0.0),
                    n_open_trades     = len(self._open_trades),
                    fees_pct          = self._fee_rate * 100,
                    hour              = datetime.now(_tz.utc).hour,
                )
                if _civ_verdict:
                    _cdecision = _civ_verdict.get("decision", "APPROVE")
                    if _cdecision == "REJECT":
                        log.info(f"[civ-council] {symbol} REJECTED — "
                                 f"{_civ_verdict.get('civ_reasoning','')[:80]}")
                        self._gate_reject("civ_council_reject")
                        return
                    _civ_council_size_mult  = float(
                        _civ_verdict.get("size_multiplier", 1.0))
                    _civ_council_sl_tighten = float(
                        _civ_verdict.get("sl_tighten_pct", 0.0))
                    if _civ_council_size_mult < 1.0:
                        log.debug(
                            f"[civ-council] {symbol} size×{_civ_council_size_mult:.2f} "
                            f"catastrophe={_civ_verdict.get('catastrophe_aggregate_risk', 0):.2f} "
                            f"thesis={_civ_verdict.get('alpha_thesis_score', 0):.2f}")
                    self._intel_tag(symbol, "civ-council")
            except Exception as _cve:
                log.debug(f"[civ-council] error [{symbol}]: {_cve}")

            # Lévy jump-risk scale: reduce size when jump variance fraction is high
            levy_scale = 1.0
            try:
                from analysis.levy_processes import get_levy_model
                levy_result = get_levy_model().analyze(symbol, df_e)
                levy_scale  = float(levy_result.get("position_scale", 1.0))
            except Exception as _e:
                log.debug(f"[levy_processes] {symbol}: {_e}")

            # Calculate position size
            sizing = self._risk.calculate_position_size(
                symbol, agg_signal.entry_price, agg_signal.stop_loss,
                agg_signal.confidence, agg_signal.atr, levy_scale,
                strategy=(agg_signal.strategies_fired[0]
                          if agg_signal.strategies_fired else ""),
            )
            if sizing["capital_usdt"] <= 0:
                log.info(
                    f"[Sizing] {symbol} blocked: zero capital from risk manager "
                    f"(conf={agg_signal.confidence:.1f}%, "
                    f"active={len(self._open_trades)})"
                )
                self._gate_reject("sizing_zero")
                return

            # ── Signal Ranker — EV-based size scaling (Suggestion 5) ─────────
            # Converts all the above intelligence into a single EV score (0–100)
            # and applies graduated size scaling. Replaces binary blocks with
            # continuous ranking: weak signals still trade at tiny size for
            # data collection, strong signals get full allocation.
            _ranker_size_mult = 1.0
            try:
                from trading.signal_ranker import get_signal_ranker
                _ev_result = get_signal_ranker().compute_ev_score(
                    confidence      = agg_signal.confidence,
                    dna_score       = float(_dna_score),
                    symbol          = symbol,
                    direction       = agg_signal.direction,
                    strategy        = (agg_signal.strategies_fired[0]
                                       if agg_signal.strategies_fired else ""),
                    regime          = agg_signal.regime,
                    meta_fail_p     = _mfp_result.get("p_failure", 0.0)
                                      if "_mfp_result" in dir() else 0.0,
                    dir_bias_ratio  = _bias_result.get("bias_ratio", 1.0)
                                      if "_bias_result" in dir() else 1.0,
                )
                _ranker_size_mult = _ev_result.get("size_mult", 1.0)
                _ev_tier          = _ev_result.get("tier", "unknown")
                if _ranker_size_mult < 1.0:
                    # Weak signals: force exploration tag so they train models
                    # rather than being purely speculative live trades
                    if _ev_tier in ("weak", "minimal") and not _is_exploration:
                        _is_exploration  = True
                        _experiment_idea = f"LOW_EV_{_ev_tier.upper()}"
                    log.debug(f"[SignalRanker] {symbol} EV={_ev_result['ev_score']:.1f} "
                              f"tier={_ev_tier} size×{_ranker_size_mult:.2f}")
                self._intel_tag(symbol, "SignalRanker")
            except Exception as _sre:
                log.debug(f"[SignalRanker] error [{symbol}]: {_sre}")

            # Apply Coroner + WinnerMiner + MetaFail + DNA + Debate + Immune + VolForecaster + DirBias + Ranker + CivCouncil
            _combined_size_mult = (_strategy_size_mult * _miner_size_mult
                                   * _meta_fail_size_mult * _dna_size_mult
                                   * _debate_size_mult * _immune_size_mult
                                   * _vol_size_mult * _dir_bias_size_mult
                                   * _ranker_size_mult * _civ_council_size_mult)
            # ── Survival Governor pre-trade check ────────────────────────────
            # Hard governance over all other engines: enforces exploration floor,
            # applies engine authority penalties, triggers degraded-mode overrides.
            try:
                from trading.survival_governor import get_survival_governor
                _gov = get_survival_governor()
                _gov_result = _gov.check_pre_trade(
                    is_exploration = _is_exploration,
                    n_open_trades  = len(self._open_trades),
                    max_trades     = self._top_n_symbols,
                )
                # Enforce exploration floor — governor overrides exploration flag
                if _gov_result["force_exploration"] and not _is_exploration:
                    _is_exploration  = True
                    _experiment_idea = "SURVIVAL_EXPL_FLOOR"
                    log.info(f"[SurvivalGov] {symbol} exploration forced — "
                             f"{_gov_result['reasoning']}")
                # Apply engine authority multiplier
                _gov_auth = float(_gov_result.get("authority_mult", 1.0))
                if _gov_auth < 1.0:
                    _combined_size_mult *= _gov_auth
                    log.debug(f"[SurvivalGov] {symbol} authority×{_gov_auth:.2f} — "
                              f"{_gov_result['reasoning']}")
                # Record per-engine influence for authority monitoring
                _gov.record_engine_influence("DirBias",  _dir_bias_size_mult < 1.0)
                _gov.record_engine_influence("MetaFail", _meta_fail_size_mult < 1.0)
                _gov.record_engine_influence("TradeDNA", _dna_size_mult < 1.0)
                _gov.record_engine_influence("Debate",   _debate_size_mult < 1.0)
                self._intel_tag(symbol, "SurvivalGov")
            except Exception as _ge:
                log.debug(f"[SurvivalGov] error [{symbol}]: {_ge}")

            if _combined_size_mult < 1.0:
                sizing = dict(sizing)
                sizing["capital_usdt"] = max(10.0,
                    sizing["capital_usdt"] * _combined_size_mult)
                log.debug(f"[Sizing] {symbol} cap ×{_combined_size_mult:.2f} "
                          f"(coroner×{_strategy_size_mult} "
                          f"metafail×{_meta_fail_size_mult:.2f} "
                          f"DNA×{_dna_size_mult} "
                          f"debate×{_debate_size_mult:.2f} "
                          f"immune×{_immune_size_mult:.2f} "
                          f"dirbias×{_dir_bias_size_mult:.2f})")

            # ── AI Civilization sizing override ───────────────────────────────
            # Civ blends bot's base capital with its world-model recommendation
            # (abstain → 0×, trade_reduced → 0.5×, normal → 1.0×). authority
            # from control_mode determines blend weight.
            try:
                from ai_civilization.hooks import adjust_sizing as _civ_size
                _civ_cap = float(_civ_size(sizing["capital_usdt"], {
                    "symbol":     symbol,
                    "direction":  agg_signal.direction,
                    "confidence": agg_signal.confidence,
                    "regime":     agg_signal.regime,
                }))
                if abs(_civ_cap - sizing["capital_usdt"]) > 0.01:
                    log.info(f"[civ-size] {symbol} ${sizing['capital_usdt']:.1f} → "
                              f"${_civ_cap:.1f} (world-model blended)")
                    sizing = dict(sizing)
                    sizing["capital_usdt"] = max(0.0, _civ_cap)
                    if sizing["capital_usdt"] <= 0:
                        log.info(f"[civ-size] {symbol} blocked: civilization sized to zero")
                        self._gate_reject("civ_size_zero")
                        return
            except Exception as _ce:
                log.debug(f"[civ-size] error [{symbol}]: {_ce}")

            # Advanced risk manager: apply CVaR drawdown + stress constraints
            try:
                from portfolio.advanced_risk import get_advanced_risk_manager
                _adv = get_advanced_risk_manager()
                _sym_vol = (agg_signal.atr / agg_signal.entry_price
                            if agg_signal.entry_price > 0 else 0.02)
                # IMPORTANT: pass initial_capital (not current depleted balance).
                # MaxDrawdownSizer scales position by the capital argument;
                # passing self._capital after losses causes $6 trades.
                _adv_size = _adv.compute_position_size(
                    symbol, self._initial_capital,
                    symbol_vol=_sym_vol,
                    base_size_usdt=sizing["capital_usdt"],
                )
                sizing["capital_usdt"] = _adv_size["capital_usdt"]
                if sizing["capital_usdt"] <= 0:
                    log.debug(f"[adv_risk] {symbol} blocked: "
                              f"{_adv_size.get('binding_constraint')}")
                    self._gate_reject("adv_risk_sizing")
                    return
            except Exception:
                pass

            # ── Pyramid detection: is this a 2nd position in the same symbol? ────
            # If yes, scale capital to 40% of normal (smaller pyramid add-on).
            # The AI only allows this at ≥85% confidence, so it is a high-conviction call.
            with self._lock:
                _existing_same = sum(
                    1 for t in self._open_trades.values()
                    if t.symbol == symbol
                )
            if _existing_same >= 1:
                _pyramid_scale = 0.40
                sizing = dict(sizing)
                _addon_cost = sizing["capital_usdt"] * _pyramid_scale

                # Profit-funded path: if unrealized PnL from the existing
                # position covers the full add-on cost, fund it from house money
                # (zero additional base capital risk).
                with self._lock:
                    _existing_pnl = sum(
                        float(getattr(t, "unrealized_pnl", 0) or 0)
                        for t in self._open_trades.values()
                        if t.symbol == symbol
                    )
                if _existing_pnl >= _addon_cost:
                    # House-money pyramid: add-on funded entirely by unrealized profit
                    sizing["capital_usdt"] = max(5.0, _addon_cost)
                    sizing["pyramid_funded_by_profit"] = True
                    log.info(f"[PYRAMID] {symbol} — profit-funded add-on "
                             f"(unrealized=${_existing_pnl:.2f} covers "
                             f"${_addon_cost:.2f} add-on — zero base capital risk)")
                else:
                    # Standard pyramid: 40% capital scale
                    sizing["capital_usdt"] = max(5.0, _addon_cost)
                    sizing["pyramid_funded_by_profit"] = False
                    log.info(f"[PYRAMID] {symbol} — 2nd position, "
                             f"capital scaled ×{_pyramid_scale:.0%} "
                             f"→ ${sizing['capital_usdt']:.1f}")

            # Apply dynamic slippage — estimate based on order size vs daily volume
            _entry_slip_pct = self._estimate_slippage(
                symbol, sizing["capital_usdt"], sizing.get("leverage", 1))
            slippage  = agg_signal.entry_price * _entry_slip_pct * agg_signal.direction
            fill_price = agg_signal.entry_price + slippage

            # Validate SL/TP
            sl, tp = self._risk.validate_sl_tp(
                fill_price, agg_signal.stop_loss,
                agg_signal.take_profit, agg_signal.direction
            )

            # Vol Forecaster: widen SL when vol spike is 0.65-0.85 probability
            # Wider stop gives the trade more room during anticipated turbulence
            if _vol_size_mult < 1.0 and _vol_size_mult > 0:
                _sl_widen = 1.0 + (1.0 - _vol_size_mult) * 0.5   # e.g. 0.70× → SL widened 15%
                if agg_signal.direction == 1:
                    sl = min(sl * _sl_widen,
                             fill_price * (1 - 0.001))   # never cross entry
                else:
                    sl = max(sl * _sl_widen,
                             fill_price * (1 + 0.001))

            # ── Civilization Council SL tighten (from CatastropheIntelligence) ─
            # sl_tighten_pct from council verdict: 0.0 = no change, 1.0 = fully
            # at entry (maximum tighten). Applied before world-model adjust_sl_tp.
            if _civ_council_sl_tighten > 0.0:
                _sl_dist = abs(sl - fill_price)
                _tighten = _sl_dist * float(_civ_council_sl_tighten)
                if agg_signal.direction == 1:
                    sl = sl + _tighten   # long: move SL up (closer to entry)
                else:
                    sl = sl - _tighten   # short: move SL down (closer to entry)
                sl = self._risk.validate_sl_tp(
                    fill_price, sl, tp, agg_signal.direction)[0]

            # ── AI Civilization SL/TP override ────────────────────────────────
            # Civ tightens SL when its world-model uncertainty is high.
            # Per-organ authority (sl, tp) blends civ's preferred level with
            # the bot's calculated level.
            try:
                from ai_civilization.hooks import adjust_sl_tp as _civ_sltp
                _civ_sl, _civ_tp = _civ_sltp(sl, tp, {
                    "symbol":     symbol,
                    "direction":  agg_signal.direction,
                    "confidence": agg_signal.confidence,
                })
                if abs(_civ_sl - sl) > 1e-9 or abs(_civ_tp - tp) > 1e-9:
                    log.info(f"[civ-sltp] {symbol} SL {sl:.6f}→{_civ_sl:.6f} "
                              f"TP {tp:.6f}→{_civ_tp:.6f}")
                sl, tp = float(_civ_sl), float(_civ_tp)
            except Exception as _ce:
                log.debug(f"[civ-sltp] error [{symbol}]: {_ce}")

            # Capital check only — deduction happens in _execute_pending() when trade fills.
            # Do NOT deduct here to avoid double-deducting (capital decreasing with no open trades).
            fee = sizing["capital_usdt"] * self._fee_rate * sizing["leverage"]
            with self._lock:
                if self._capital < sizing["capital_usdt"] + fee:
                    self._gate_reject("insufficient_capital")
                    return

            # ── Gate Challenger forced-exploration path ───────────────────
            # If a gate was challenged, open a tiny exploration so blocked
            # signals still contribute training data (Suggestion 4).
            # Below 500 trades: use $10 minimum (gates haven't earned authority).
            # Above 500 trades: use 10% of normal sizing.
            if _gate_challenge:
                import random as _rnd
                _is_exploration  = True
                _experiment_idea = f"GATE_CHALLENGER_{_gate_challenge}"
                _gate_challenge_sizing = dict(sizing)
                if _trade_count_for_challenge < 500:
                    # Soft-block era: gates use minimum size — never fully block
                    _gate_challenge_sizing["capital_usdt"] = 10.0
                    log.info(f"[GateSoftened] {symbol} GATE_CHALLENGER_{_gate_challenge} "
                             f"@ $10 minimum (soft-block era, {_trade_count_for_challenge} trades)")
                else:
                    _gate_challenge_sizing["capital_usdt"] = max(
                        10.0, sizing["capital_usdt"] * 0.10
                    )
                    log.info(f"[GateChallenge] {symbol} GATE_CHALLENGER_{_gate_challenge} "
                             f"@ ${_gate_challenge_sizing['capital_usdt']:.1f} (10% size)")
                sizing = _gate_challenge_sizing
            else:
                # ── Slot-based exploration logic ──────────────────────────
                # min_concurrent_trades standard slots are always normal trades.
                # Additional slots (up to max_concurrent_trades) are exploration.
                # CASCADE_RIDE_SHORT is always standard — it's designed for real fills.
                _hv_is_cascade = "CASCADE_RIDE_SHORT" in (agg_signal.strategies_fired or [])
                if _hv_is_cascade:
                    _is_exploration = False
                else:
                    with self._lock:
                        _std_open = sum(
                            1 for t in self._open_trades.values()
                            if getattr(t, "trade_type", "standard") == "standard"
                        )
                    _min_std = int(cfg.get("trading.min_concurrent_trades", 3))
                    _is_exploration = _std_open >= _min_std
                    if _is_exploration:
                        log.debug(f"[SlotGate] {symbol} → exploration "
                                  f"(standard slots full: {_std_open}/{_min_std})")
                    else:
                        log.debug(f"[SlotGate] {symbol} → standard "
                                  f"(slot {_std_open+1}/{_min_std})")

            _experiment_idea     = _experiment_idea if _gate_challenge else "USER_IDEA_ORIGINAL"
            _exploration_direction = agg_signal.direction  # default: follow main signal

            if _is_exploration:
                # ── CASCADE_RIDE_SHORT guard ────────────────────────────────
                # This signal comes from a real market event (Binance liq data).
                # Skip the experimental engine — it must not flip direction back
                # to LONG. Tag it as its own idea so IdeaIntelligence tracks it.
                _cascade_ride = "CASCADE_RIDE_SHORT" in (
                    getattr(agg_signal, "strategies_fired", None) or []
                )
                if _cascade_ride:
                    _experiment_idea       = "CASCADE_RIDE_SHORT"
                    _exploration_direction = agg_signal.direction   # preserve -1

                # ── Run experimental idea detectors ────────────────────────
                # Try to assign a named professional strategy idea to this slot.
                # If an idea fires it may override the direction of the trade so
                # the idea's signal is tested independently of the main ML model.
                else:
                    try:
                        from trading.experimental_strategies import get_experimental_engine
                        # Pass fg_score (Fear & Greed 0-100) for PANIC_BOTTOM_BOUNCE.
                        # Build scanner_scores dict for CROSS_SECTIONAL_MOMENTUM from
                        # the live scanner — {symbol: total_score} for all ranked symbols.
                        _scanner_scores = None
                        try:
                            if self._scanner is not None:
                                _top = self._scanner.get_top_symbols(None)
                                _scanner_scores = {
                                    s.symbol: float(s.total_score)
                                    for s in _top if s.total_score > 0
                                }
                        except Exception:
                            pass
                        _exp_result = get_experimental_engine().detect(
                            symbol, df_e, extras,
                            fg_score=fg_score,
                            scanner_scores=_scanner_scores,
                            main_direction=agg_signal.direction,
                            agg_confidence=float(agg_signal.confidence),
                            current_regime=str(agg_signal.regime or "unknown"),
                        )
                        if _exp_result:
                            _experiment_idea       = _exp_result["idea"]
                            _exploration_direction = _exp_result["direction"]
                            log.info(f"[IDEA] {symbol} → {_experiment_idea} "
                                     f"{'LONG' if _exploration_direction==1 else 'SHORT'} "
                                     f"conf={_exp_result['confidence']:.1f}%")
                            # Per-idea sizing overrides
                            if _experiment_idea in ("ANTI_SIGNAL", "CARRY_EXPERIMENT"):
                                # Tiny by design — signal-quality / carry tests
                                sizing = dict(sizing)
                                sizing["capital_usdt"] = max(
                                    10.0, sizing["capital_usdt"] * 0.20
                                )
                            elif _experiment_idea == "MICRO_SPIKE_SCALP":
                                # Small per-trade so high-frequency doesn't overexpose
                                sizing = dict(sizing)
                                sizing["capital_usdt"] = max(
                                    10.0, sizing["capital_usdt"] * 0.15
                                )
                            else:
                                # IdeaIntelligence capital multiplier: proven winners
                                # get more capital, underperformers get less.
                                try:
                                    from trading.idea_intelligence import get_idea_intelligence
                                    _idea_mult = get_idea_intelligence().get_capital_multiplier(
                                        _experiment_idea
                                    )
                                    if _idea_mult != 1.0:
                                        sizing = dict(sizing)
                                        sizing["capital_usdt"] = min(
                                            sizing["capital_usdt"] * _idea_mult,
                                            self._initial_capital * 0.50,
                                        )
                                        log.info(
                                            f"[IdeaCapital] {_experiment_idea} "
                                            f"mult={_idea_mult:.2f}× → "
                                            f"${sizing['capital_usdt']:.1f}"
                                        )
                                except Exception as _ice:
                                    log.debug(f"[IdeaCapital] multiplier fetch failed: {_ice}")
                    except Exception as _exp_e:
                        log.debug(f"[IDEA] detector failed [{symbol}]: {_exp_e}")

                _trade_type = "exploration"
                if _experiment_idea == "MICRO_SPIKE_SCALP":
                    # Tight scalp: 0.3% TP to grab the spike, 0.5% SL to cut fast.
                    # 2-bar max hold enforced below — forces exit if neither hits.
                    if _exploration_direction == 1:
                        sl = fill_price * (1 - 0.005)   # −0.5%
                        tp = fill_price * (1 + 0.003)   # +0.3%
                    else:
                        sl = fill_price * (1 + 0.005)   # +0.5%
                        tp = fill_price * (1 - 0.003)   # −0.3%
                    log.info(f"[SCALP] {symbol} MICRO_SPIKE_SCALP "
                             f"{'LONG' if _exploration_direction==1 else 'SHORT'} "
                             f"TP={tp:.4f} SL={sl:.4f} "
                             f"cap=${sizing['capital_usdt']:.1f}")
                else:
                    # Standard exploration: no stop-loss AND no take-profit — both set
                    # so far they never trigger.  The trade runs its full 1500-bar arc,
                    # exiting only via OptimalStopping | LSTM exit predictor | time_exit.
                    # This reveals the COMPLETE MFE/MAE profile for RecoveryPredictor.
                    if _exploration_direction == 1:
                        sl = fill_price * 0.01    # 99% below entry — never triggers
                        tp = fill_price * 100.0   # 9900% above entry — never triggers
                    else:
                        sl = fill_price * 99.0    # 99× above entry — never triggers
                        tp = fill_price * 0.001   # 99.9% below entry — never triggers
                    # Exploration trades get exactly 50% of total capital — a large
                    # deliberate allocation so the full MFE/MAE arc is economically
                    # meaningful for RecoveryPredictor training.
                    _expl_cap = self._initial_capital * 0.50
                    sizing = dict(sizing)
                    sizing["capital_usdt"] = min(sizing["capital_usdt"], _expl_cap)
                    log.info(f"[EXPLORE] {symbol} idea={_experiment_idea} "
                             f"{'LONG' if _exploration_direction==1 else 'SHORT'} "
                             f"no SL/TP, full arc, cap=${sizing['capital_usdt']:.1f}")
            else:
                _trade_type = "standard"

            # ── Entry timing refinement: calibrated pullback + wait window ───────
            # Uses EntryTimingCalibrator (lightweight Engine 4) to choose the
            # optimal limit-order depth and wait window per symbol+strategy
            # instead of the fixed 0.15% / 10-bar defaults.
            _atr_pct_for_entry = (float(agg_signal.atr) / float(fill_price)
                                   if agg_signal.atr and fill_price > 0 else 0.0)
            _entry_timing_params = {"pullback_pct": 0.0015, "max_wait_bars": 10,
                                    "source": "default"}
            try:
                from trading.entry_timing_calibrator import get_entry_params
                _strat_for_entry = (agg_signal.strategies_fired[0]
                                    if agg_signal.strategies_fired else "")
                _entry_timing_params = get_entry_params(
                    symbol    = symbol,
                    strategy  = _strat_for_entry,
                    direction = agg_signal.direction,
                    atr_pct   = _atr_pct_for_entry,
                )
                if _entry_timing_params["source"] != "default":
                    log.debug(f"[EntryTiming] {symbol} "
                              f"{_entry_timing_params['reasoning']}")
            except Exception as _ete:
                log.debug(f"[EntryTiming] error [{symbol}]: {_ete}")

            _pullback_pct = float(_entry_timing_params["pullback_pct"])
            _max_wait     = int(_entry_timing_params["max_wait_bars"])

            _limit_price  = (fill_price * (1 - _pullback_pct)
                             if agg_signal.direction == 1
                             else fill_price * (1 + _pullback_pct))

            _effective_direction = (_exploration_direction if _is_exploration
                                    else agg_signal.direction)
            _limit_price  = (_limit_price
                             if agg_signal.direction == _effective_direction
                             else (fill_price * (1 - _pullback_pct)
                                   if _effective_direction == 1
                                   else fill_price * (1 + _pullback_pct)))

            # Market order simulation: create entry then fill immediately at
            # current signal price — matches live trader's market-order behaviour
            # so paper-mode training data reflects realistic live entries.
            _already_open = False
            with self._lock:
                _already_open = symbol in self._pending_entries or any(
                    t.symbol == symbol for t in self._open_trades.values()
                )
                if not _already_open:
                    self._pending_entries[symbol] = PendingEntry(
                        symbol          = symbol,
                        direction       = _effective_direction,
                        limit_price     = fill_price,   # same as signal price = instant fill
                        signal_price    = fill_price,
                        sl              = sl,
                        tp              = tp,
                        sizing          = sizing,
                        agg_signal      = agg_signal,
                        feat_vec        = feat_vec,
                        trade_type      = _trade_type,
                        is_exploration  = _is_exploration,
                        atc_trade_id    = _atc_trade_id or "",
                        df_e            = df_e,
                        experiment_idea = _experiment_idea,
                        max_wait_bars   = 1,            # allow 1 bar only — insurance
                    )

            if not _already_open:
                log.info(f"[MARKET] {symbol} "
                         f"{'LONG' if _effective_direction==1 else 'SHORT'} "
                         f"@{fill_price:.4f}  type={_trade_type}"
                         f"{' idea='+_experiment_idea if _is_exploration else ''}")
                # Execute immediately — simulate market order fill
                self._execute_pending(symbol, fill_price)
                # Subscribe WS for ongoing price updates on the now-open position
                self._ensure_ws_subscribed(symbol)

        except Exception as e:
            import traceback
            log.error(f"Evaluate symbol error [{symbol}]: {e}\n{traceback.format_exc()[:500]}")

    # ── Pending entry execution ────────────────────────────────────────────────

    def _execute_pending(self, symbol: str, fill_price: float) -> None:
        """Open a trade from a pending entry at the given fill_price."""
        with self._lock:
            pending = self._pending_entries.pop(symbol, None)
        if not pending:
            return

        agg = pending.agg_signal
        sl  = pending.sl
        tp  = pending.tp

        # For exploration: recalculate SL/TP based on actual fill price.
        # MICRO_SPIKE_SCALP gets tight levels; all others get far never-trigger levels.
        if pending.is_exploration:
            if pending.experiment_idea == "MICRO_SPIKE_SCALP":
                if pending.direction == 1:
                    sl = fill_price * (1 - 0.005)
                    tp = fill_price * (1 + 0.003)
                else:
                    sl = fill_price * (1 + 0.005)
                    tp = fill_price * (1 - 0.003)
            else:
                if pending.direction == 1:
                    sl = fill_price * 0.01
                    tp = fill_price * 100.0
                else:
                    sl = fill_price * 99.0
                    tp = fill_price * 0.001

        # Deduct capital + entry fee
        sizing = pending.sizing

        # ── ABSOLUTE MINIMUM ENFORCEMENT — last line of defence ──────────────
        # risk_manager already enforces a confidence-aware minimum.
        # Mirror that floor here so this redundant check doesn't clobber the
        # lower-bound that the conviction-weighted sizing can legitimately
        # land at for low-confidence signals (user wanted real differentiation
        # by confidence — a hard $100 floor here would un-differentiate).
        _abs_min = max(50.0, self._initial_capital * 0.02)
        if sizing["capital_usdt"] < _abs_min:
            # Attempt to raise it to minimum using available liquid cash
            if self._capital >= _abs_min:
                sizing = dict(sizing)
                sizing["capital_usdt"] = _abs_min
                # Recalculate quantity at new capital
                try:
                    notional = _abs_min * sizing["leverage"]
                    from data.binance_client import get_quantity_precision
                    _qp = get_quantity_precision(symbol)
                    sizing["quantity"] = max(round(notional / fill_price, _qp),
                                             10 ** -_qp)
                except Exception:
                    pass
                log.info(f"[FLOOR] {symbol} capital raised from "
                         f"${pending.sizing['capital_usdt']:.1f} → ${_abs_min:.0f} "
                         f"(enforced $100 minimum)")
            else:
                log.info(f"[FLOOR] {symbol} skipped — capital "
                         f"${sizing['capital_usdt']:.1f} < ${_abs_min:.0f} minimum "
                         f"and liquid ${self._capital:.1f} insufficient to raise it")
                return

        fee = sizing["capital_usdt"] * self._fee_rate * sizing["leverage"]
        with self._lock:
            if self._capital < sizing["capital_usdt"] + fee:
                log.debug(f"[PENDING] {symbol}: insufficient capital at fill — skipped")
                return
            self._capital -= (sizing["capital_usdt"] + fee)

        # Update risk manager with TOTAL portfolio value so its free_capital
        # calculation stays accurate as realized losses accumulate.
        # Total = liquid cash + capital locked in all open trades.
        # Using initial_capital here was the root cause of the 50% utilization bug:
        # after losses the gap between initial ($1000) and actual (~$420) made
        # free_capital appear huge, sizing was large, but the paper-trader cash
        # check at line 691 rejected most trades.
        with self._lock:
            _locked_capital = sum(t.capital for t in self._open_trades.values())
        self._risk.set_capital(self._capital + _locked_capital)

        trade_id = str(uuid.uuid4())
        trade = PaperTrade(
            trade_id     = trade_id,
            symbol       = symbol,
            # Use pending.direction — for idea-driven exploration trades this may differ
            # from agg.direction (the ML signal direction).
            direction       = pending.direction,
            entry_price     = fill_price,
            quantity        = sizing["quantity"],
            leverage        = sizing["leverage"],
            stop_loss       = sl,
            take_profit     = tp,
            capital         = sizing["capital_usdt"],
            confidence      = agg.confidence,
            strategies      = agg.strategies_fired,
            patterns        = agg.pattern_names,
            regime          = agg.regime,
            entry_features  = pending.feat_vec,
            trade_type      = pending.trade_type,
            experiment_idea = pending.experiment_idea,
        )

        try:
            from trading.shadow_mode import get_shadow_tracker
            get_shadow_tracker().record_signal(
                trade_id=trade_id, symbol=symbol,
                direction=pending.direction, confidence=agg.confidence,
                regime=agg.regime, strategies_fired=agg.strategies_fired,
                df=pending.df_e,
            )
        except Exception as _e:
            log.debug(f"[shadow_mode] record_signal failed [{symbol}]: {_e}")

        # Flush in-flight intelligence-contribution tags onto this trade.
        # Append the idea name so it appears in the "Intelligence" column too.
        try:
            staged = self._intel_staging.pop(symbol, None)
            if staged:
                trade.contributing_intel = list(staged)
            if pending.experiment_idea and pending.experiment_idea != "USER_IDEA_ORIGINAL":
                if pending.experiment_idea not in trade.contributing_intel:
                    trade.contributing_intel.append(pending.experiment_idea)
        except Exception:
            pass

        with self._lock:
            self._open_trades[trade_id] = trade
            self._symbol_trade_map.setdefault(symbol, set()).add(trade_id)

        self._risk.register_open_trade(trade_id, symbol, sizing["capital_usdt"],
                                        pending.direction)
        _is_cascade_ride = "CASCADE_RIDE_SHORT" in (
            getattr(pending.agg_signal, "strategies_fired", None) or []
        )
        self._exit.register_trade(
            trade_id=trade_id, symbol=symbol,
            entry_price=fill_price, stop_loss=sl, take_profit=tp,
            direction=pending.direction, leverage=sizing["leverage"],
            strategy_name=(agg.strategies_fired[0] if agg.strategies_fired else ""),
            max_hold_bars=(
                2    if (pending.is_exploration and
                         pending.experiment_idea == "MICRO_SPIKE_SCALP")
                else 8  if _is_cascade_ride     # cascade exhausts in 2–6 bars; hard cap
                else 1500 if pending.is_exploration
                else None
            ),
            confidence=float(agg.confidence),
            capital_usdt=float(sizing["capital_usdt"]),
            regime=str(agg.regime or ""),
            is_exploration=bool(pending.is_exploration),
            experiment_idea=str(pending.experiment_idea or ""),
            trade_type=str(pending.trade_type or ""),
        )

        save_trade(
            trade_id=trade_id, symbol=symbol, direction=pending.direction,
            entry_price=fill_price, stop_loss=sl, take_profit=tp,
            quantity=sizing["quantity"], capital_usdt=sizing["capital_usdt"],
            leverage=sizing["leverage"],
            strategy=(agg.strategies_fired[0] if agg.strategies_fired else ""),
            confidence_score=agg.confidence, regime=agg.regime,
            patterns_detected=agg.pattern_names, mode="paper",
            session_id=self._session_id, trade_type=pending.trade_type,
            experiment_idea=pending.experiment_idea if pending.is_exploration else None,
        )

        publish(Events.TRADE_OPENED, {
            "mode": "paper", "symbol": symbol,
            "direction": pending.direction, "entry_price": fill_price,
            "confidence": agg.confidence, "capital": sizing["capital_usdt"],
            "leverage": sizing["leverage"],
            "regime": agg.regime,
            "strategy": (agg.strategies_fired[0] if agg.strategies_fired else "unknown"),
        })
        improved = abs(fill_price - pending.signal_price) / pending.signal_price * 100
        _idea_tag = (f" [{pending.experiment_idea}]"
                     if pending.is_exploration and pending.experiment_idea != "USER_IDEA_ORIGINAL"
                     else "")
        log.info(f"[PAPER] OPENED {symbol} {'LONG' if pending.direction==1 else 'SHORT'} "
                 f"@{fill_price:.4f} ({'+' if fill_price < pending.signal_price else '-'}"
                 f"{improved:.3f}% vs signal) | conf={agg.confidence:.1f}% "
                 f"| {sizing['leverage']}x | ${sizing['capital_usdt']:.2f} "
                 f"| {pending.trade_type}{_idea_tag}")

    # ── Bounce-Back recovery handler ──────────────────────────────────────────

    def _on_bounce_back_signal(self, data: dict) -> None:
        """
        Handler for BOUNCE_BACK_SIGNAL — opens a recovery trade in the same
        direction as the original losing trade. Spec (from bounce_back.py):
          - same direction
          - 20% of original capital
          - tight 0.5% stop further from current price
          - target = original entry price (combined break-even)
          - bypasses the same-symbol pyramid gate (already validated by 4
            BounceBackIntelligence conditions: loss>$5, recovery_prob≥thr,
            momentum decelerating, at support)
        """
        if not self._running or not data:
            return
        try:
            symbol      = str(data.get("symbol", ""))
            direction   = int(data.get("direction", 0))
            entry_price = float(data.get("entry_price", 0) or 0)
            stop_loss   = float(data.get("stop_loss", 0) or 0)
            take_profit = float(data.get("take_profit", 0) or 0)
            capital     = float(data.get("capital_usdt", 0) or 0)
            orig_id     = str(data.get("trade_id", ""))
            if (not symbol or direction == 0 or entry_price <= 0
                    or capital <= 0):
                return

            # Cap recovery capital so we never exceed liquid cash + buffer
            with self._lock:
                free_cash = self._capital
                same_sym_count = sum(1 for t in self._open_trades.values()
                                      if t.symbol == symbol)
                n_open = len(self._open_trades)
                # Inherit leverage from original trade if found
                inherit_lev = 5
                for t in self._open_trades.values():
                    if t.trade_id == orig_id:
                        inherit_lev = t.leverage
                        break

            if same_sym_count >= 2:
                log.info(f"[BounceBack] {symbol} skipped — already 2 positions")
                return
            # NOTE: deliberately do NOT block on n_open >= max_concurrent.
            # A recovery is "stacking onto an existing symbol", not consuming
            # a new slot — the user explicitly wanted recovery to fire even
            # when the bot is at max trades. The same-symbol cap (≤2) above
            # plus the cash check below are the binding safety limits.

            leverage = max(1, min(20, int(inherit_lev)))
            fee = capital * self._fee_rate * leverage
            if free_cash < capital + fee + 1.0:
                log.info(f"[BounceBack] {symbol} skipped — insufficient cash "
                          f"(${free_cash:.1f} < ${capital + fee:.1f})")
                return

            try:
                from data.binance_client import get_quantity_precision
                qp = get_quantity_precision(symbol)
            except Exception:
                qp = 3
            notional = capital * leverage
            quantity = max(round(notional / entry_price, qp), 10 ** -qp)

            with self._lock:
                self._capital -= (capital + fee)
                _locked = sum(t.capital for t in self._open_trades.values())
            self._risk.set_capital(self._capital + _locked + capital)

            trade_id = str(uuid.uuid4())
            trade = PaperTrade(
                trade_id=trade_id, symbol=symbol, direction=direction,
                entry_price=entry_price, quantity=quantity, leverage=leverage,
                stop_loss=stop_loss, take_profit=take_profit, capital=capital,
                confidence=80.0, strategies=["bounce_back_recovery"],
                patterns=[], regime="recovery", entry_features=None,
                trade_type="recovery",
            )
            with self._lock:
                self._open_trades[trade_id] = trade
                self._symbol_trade_map.setdefault(symbol, set()).add(trade_id)

            self._risk.register_open_trade(trade_id, symbol, capital, direction)
            self._exit.register_trade(
                trade_id=trade_id, symbol=symbol,
                entry_price=entry_price, stop_loss=stop_loss,
                take_profit=take_profit, direction=direction, leverage=leverage,
                strategy_name="bounce_back_recovery",
                confidence=80.0, capital_usdt=float(capital),
                regime="recovery",
                trade_type="recovery",
            )

            try:
                save_trade(
                    trade_id=trade_id, symbol=symbol, direction=direction,
                    entry_price=entry_price, stop_loss=stop_loss,
                    take_profit=take_profit, quantity=quantity,
                    capital_usdt=capital, leverage=leverage,
                    strategy="bounce_back_recovery", confidence_score=80.0,
                    regime="recovery", patterns_detected=[], mode="paper",
                    session_id=self._session_id, trade_type="recovery",
                )
            except Exception as _se:
                log.debug(f"[BounceBack] save_trade failed: {_se}")

            publish(Events.TRADE_OPENED, {
                "mode": "paper", "symbol": symbol, "direction": direction,
                "entry_price": entry_price, "confidence": 80.0,
                "capital": capital, "leverage": leverage,
                "trade_type": "recovery",
                "regime": "recovery",   # B7: shadow trader needs regime
                "strategy": "bounce_back_recovery",
            })

            log.info(
                f"[BounceBack] OPENED RECOVERY {symbol} "
                f"{'LONG' if direction == 1 else 'SHORT'} "
                f"@{entry_price:.4f} cap=${capital:.1f} {leverage}x "
                f"target={take_profit:.4f} (orig_entry break-even)"
            )
        except Exception as _e:
            log.warning(f"[BounceBack] recovery open failed: {_e}")

    # ── Price tick handler ─────────────────────────────────────────────────────

    def _on_price_tick(self, symbol: str, price: float) -> None:
        """
        Called on every !miniTicker price update (~550 symbols × ~1/s).
        MUST be lock-free for the fast path — acquiring self._lock 550×/sec
        blocks the strategy loop and freezes the terminal.
        Uses _symbol_trade_map (updated on open/close) for O(1) lookup.
        """
        if not self._running:
            return

        # ── Check pending entries for this symbol ───────────────────────────
        pending = self._pending_entries.get(symbol)
        if pending is not None:
            filled = False
            # Check if price has pulled back to limit level
            if pending.direction == 1 and price <= pending.limit_price:
                self._execute_pending(symbol, price)
                filled = True
            elif pending.direction == -1 and price >= pending.limit_price:
                self._execute_pending(symbol, price)
                filled = True
            else:
                # Tick counter — cancel if pullback never arrives within max_wait_bars
                pending.bars_waiting += 1
                if pending.bars_waiting >= pending.max_wait_bars:
                    log.info(f"[PENDING] {symbol}: pullback never arrived in "
                             f"{pending.max_wait_bars} bars — entry cancelled")
                    with self._lock:
                        self._pending_entries.pop(symbol, None)
                    filled = True

        # Lockless fast path — only process symbols with open trades
        trade_ids = self._symbol_trade_map.get(symbol)
        if not trade_ids:
            return

        # Iterate every trade in this symbol — pyramid + bounce-back recovery
        # both register multiple positions per symbol. Snapshot the set so a
        # concurrent close doesn't mutate the iterable mid-loop.
        for trade_id in list(trade_ids):
            trade = self._open_trades.get(trade_id)
            if trade is None:
                continue

            # Update price and P&L (no lock needed — float writes are atomic in CPython)
            trade.current_price = price
            ret = (price - trade.entry_price) / trade.entry_price * trade.direction
            trade.unrealized_pnl_pct = ret * trade.leverage * 100
            trade.unrealized_pnl    = trade.capital * ret * trade.leverage

            # Update peak P&L — running max profit / worst loss in USDT (in-memory only)
            if trade.unrealized_pnl > trade.peak_profit_usdt:
                trade.peak_profit_usdt = trade.unrealized_pnl
            if trade.unrealized_pnl < trade.peak_loss_usdt:
                trade.peak_loss_usdt = trade.unrealized_pnl

            # Check exit conditions via exit engine
            exit_reason = self._exit.on_price_update(trade_id, price)
            if exit_reason:
                self._close_trade(trade_id, price, exit_reason)

    # ── Trade close ───────────────────────────────────────────────────────────

    def _close_trade(self, trade_id: str, exit_price: float, reason: str) -> None:
        with self._lock:
            trade = self._open_trades.pop(trade_id, None)
            if trade:
                # Remove ONLY this trade from the symbol's id set — sibling
                # positions (pyramid / recovery) must keep receiving ticks.
                _ids = self._symbol_trade_map.get(trade.symbol)
                if _ids is not None:
                    _ids.discard(trade_id)
                    if not _ids:
                        self._symbol_trade_map.pop(trade.symbol, None)
        if not trade:
            return

        # Apply dynamic slippage on exit — same model as entry
        _exit_slip_pct = self._estimate_slippage(
            trade.symbol, trade.capital, getattr(trade, "leverage", 1))
        slippage  = exit_price * _exit_slip_pct * trade.direction
        fill_exit = exit_price - slippage

        # ── Accurate 3-part fee calculation (mirrors live Binance exactly) ────
        notional = trade.capital * trade.leverage

        # 1. Entry fee: 0.04% taker fee on notional at open
        #    (already deducted from capital at entry, stored here for reporting)
        entry_fee = notional * self._fee_rate

        # 2. Exit fee: 0.04% taker fee on notional at close
        exit_fee = notional * self._fee_rate

        # 3. Funding fee: 0.01% per 8-hour period held (Binance perpetual funding)
        #    Only applies if trade held long enough for a funding settlement.
        #    Approximation: floor(duration_hours / 8) × 0.01% × notional
        funding_fee = 0.0
        try:
            opened = trade.opened_at
            if hasattr(opened, "tzinfo") and opened.tzinfo is None:
                opened = opened.replace(tzinfo=timezone.utc)
            duration_hours = (datetime.now(timezone.utc) - opened).total_seconds() / 3600
            funding_periods = int(duration_hours / 8)
            if funding_periods > 0:
                funding_fee = notional * 0.0001 * funding_periods  # 0.01% per period
        except Exception as _e:
            log.debug(f"[funding_fee] {trade.symbol}: {_e}")

        total_fee   = exit_fee + funding_fee   # entry_fee already deducted at open
        ret         = (fill_exit - trade.entry_price) / trade.entry_price * trade.direction
        gross_pnl   = trade.capital * ret * trade.leverage
        net_pnl     = gross_pnl - total_fee
        net_pnl_pct = net_pnl / trade.capital * 100

        # Return capital + P&L
        with self._lock:
            self._capital += trade.capital + net_pnl
            # Update DD tracker for drawdown-constrained sizing
            try:
                from portfolio.advanced_risk import get_advanced_risk_manager
                get_advanced_risk_manager().update(self._capital)
            except Exception:
                pass

        # After close: update risk manager with current total portfolio value.
        # Remaining locked capital = sum of still-open trades.
        with self._lock:
            _remaining_locked = sum(t.capital for t in self._open_trades.values())
        self._risk.set_capital(self._capital + _remaining_locked)

        # Record to MFE profile library FIRST (while tracker is still alive)
        # on_trade_closed must come before deregister_trade or the tracker is gone
        self._exit.on_trade_closed(trade_id, fill_exit, reason)

        # Online direction learner — train on this trade outcome
        try:
            from ml.online_direction_learner import get_direction_learner
            _odl_entry = self._odl_cache.pop(trade.symbol, None)
            if _odl_entry is not None:
                get_direction_learner().update(
                    long_votes    = _odl_entry["long_votes"],
                    short_votes   = _odl_entry["short_votes"],
                    signal_scores = {},
                    regime        = _odl_entry["regime"],
                    market        = _odl_entry["market"],
                    actual_direction = trade.direction,
                    won           = net_pnl > 0,
                )
        except Exception as _odle:
            log.debug(f"[ODL] update error [{trade.symbol}]: {_odle}")

        # Then deregister (removes tracker) and get final MFE/MAE data
        mfe_data = self._exit.deregister_trade(trade_id)
        mfe = float(mfe_data.get("max_favorable_excursion", 0)) if mfe_data else 0
        mae = float(mfe_data.get("max_adverse_excursion",   0)) if mfe_data else 0
        self._risk.deregister_trade(trade_id, net_pnl)

        # Write final peak P&L to DB before closing — uses MAX/MIN SQL for accuracy
        update_peak_pnl(trade_id, trade.peak_profit_usdt, trade.peak_loss_usdt)

        # Update DB with full fee breakdown
        # Arc incomplete when exploration trade cut short by emergency_stop —
        # PnL does not reflect the full MFE/MAE profile and should not be
        # used for model training.
        _arc_incomplete = (
            trade.trade_type == "exploration" and reason == "emergency_stop"
        )
        close_trade(
            trade_id         = trade_id,
            exit_price       = fill_exit,
            exit_reason      = reason,
            pnl_usdt         = net_pnl,
            pnl_pct          = net_pnl_pct,
            mfe_ratio        = mfe,
            mae_ratio        = mae,
            entry_fee_usdt   = round(entry_fee, 4),
            exit_fee_usdt    = round(exit_fee,  4),
            funding_fee_usdt = round(funding_fee, 4),
            mode             = "paper",
            arc_incomplete   = _arc_incomplete,
        )

        # Persist the per-trade intelligence contribution log: entry-side
        # tags accumulated during evaluation + exit-side reason. The
        # dashboard "Intelligence" column reads this to attribute outcomes.
        try:
            from database.db_manager import append_contributing_intel as _aci
            entry_tags = list(getattr(trade, "contributing_intel", []) or [])
            exit_tags  = [f"exit:{reason}"]
            if trade.trade_type == "recovery":
                exit_tags.insert(0, "BounceBack")
            elif trade.trade_type == "exploration":
                _idea = getattr(trade, "experiment_idea", "USER_IDEA_ORIGINAL") or "USER_IDEA_ORIGINAL"
                exit_tags.insert(0, _idea)
            _aci(trade_id, entry_tags + exit_tags)
        except Exception as _ie:
            log.debug(f"[intel-log] persist failed [{trade.symbol}]: {_ie}")

        # Trigger PeakDrawdownAdvisor incremental retraining with new closed trade
        try:
            from ml.models.peak_drawdown_advisor import get_peak_drawdown_advisor
            get_peak_drawdown_advisor().maybe_retrain()
        except Exception as _pda_e:
            log.debug(f"[peak_advisor] maybe_retrain failed: {_pda_e}")

        # Trigger TradeDNA retraining
        try:
            from ml.models.trade_dna import get_trade_dna
            get_trade_dna().maybe_retrain()
        except Exception as _de:
            log.debug(f"[DNA] maybe_retrain failed: {_de}")

        # Update strategy performance
        won = net_pnl > 0

        # ── Idea Intelligence — feed outcome to Thompson Sampling engine ──────
        # Every exploration trade's result updates the Beta distribution for its
        # named idea so the engine learns which ideas actually generate profit.
        #
        # Emergency-stop trades are EXCLUDED: the user manually terminated mid-arc,
        # so the trade never completed its 1500-bar profile. Feeding this truncated
        # result would skew idea win-rates with incomplete data — a trade that was
        # heading toward profit would be recorded as a loss purely because the bot
        # was stopped early.
        if trade.trade_type == "exploration":
            _idea_name = getattr(trade, "experiment_idea", "USER_IDEA_ORIGINAL") or "USER_IDEA_ORIGINAL"
            if reason == "emergency_stop":
                log.debug(
                    f"[IdeaIntelligence] {_idea_name} [{trade.symbol}] skipped — "
                    f"emergency_stop is not valid arc data"
                )
            else:
                try:
                    from trading.idea_intelligence import get_idea_intelligence
                    get_idea_intelligence().update(_idea_name, won, net_pnl_pct)
                except Exception as _iie:
                    log.debug(f"[IdeaIntelligence] update failed [{trade.symbol}]: {_iie}")

        # Strategy performance DB — write WR/PnL/MFE/MAE so Coroner star-performer
        # tier and future analysis have real per-strategy data.
        # Was previously missing from paper_trader (live_trader had it correctly).
        try:
            for _strat in trade.strategies:
                update_strategy_performance(_strat, won, net_pnl_pct, mfe, mae)
        except Exception as _spe:
            log.debug(f"[strategy_perf] update failed: {_spe}")

        # Strategy Coroner — update rolling window for this strategy
        try:
            from strategies.strategy_coroner import get_strategy_coroner
            for _strat in trade.strategies:
                get_strategy_coroner().record_outcome(_strat, won, net_pnl_pct)
        except Exception as _cne:
            log.debug(f"[Coroner] record_outcome failed: {_cne}")

        # Meta-Failure Predictor — feed outcome into per-strategy trend windows
        try:
            from ml.meta_failure_predictor import get_meta_failure_predictor
            _mfp = get_meta_failure_predictor()
            for _strat in trade.strategies:
                _mfp.record_outcome(
                    strategy   = _strat,
                    won        = won,
                    pnl_pct    = net_pnl_pct,
                    mfe        = mfe,
                    mae        = mae,
                    regime     = getattr(trade, "regime", "unknown") or "unknown",
                    confidence = getattr(trade, "confidence", 60.0) or 60.0,
                )
        except Exception as _mfpe:
            log.debug(f"[MetaFail] record_outcome failed: {_mfpe}")

        # Scanner symbol performance — lets the scanner learn which coins work.
        # Missing from paper_trader before; live_trader had it correctly.
        try:
            if self._scanner is not None:
                self._scanner.update_symbol_performance(trade.symbol, net_pnl_pct / 100)
        except Exception as _sce:
            log.debug(f"[Scanner] update_symbol_performance failed: {_sce}")

        # Symbol Bandit — update Beta distribution for this symbol
        try:
            from trading.symbol_bandit import get_symbol_bandit
            get_symbol_bandit().record_outcome(
                symbol    = trade.symbol,
                won       = won,
                direction = getattr(trade, "direction", 0),
            )
        except Exception as _sbe:
            log.debug(f"[SymbolBandit] record_outcome failed: {_sbe}")

        # Survival Governor — feed outcome for exploration floor + session P&L tracking
        try:
            from trading.survival_governor import get_survival_governor
            get_survival_governor().record_trade(
                is_exploration = getattr(trade, "trade_type", "standard") != "standard",
                won            = won,
                pnl_usdt       = net_pnl,
            )
        except Exception as _gve:
            log.debug(f"[SurvivalGov] record_trade failed: {_gve}")

        # Signal Ranker — feed outcome back to calibrate EV → win correlation
        try:
            from trading.signal_ranker import get_signal_ranker
            _ranker = get_signal_ranker()
            # Approximate the EV score at entry (recompute from available trade data)
            _approx_ev = get_signal_ranker().compute_ev_score(
                confidence = getattr(trade, "confidence", 60.0) or 60.0,
                symbol     = trade.symbol,
                direction  = getattr(trade, "direction", 0),
                strategy   = (trade.strategies[0] if trade.strategies else ""),
            ).get("ev_score", 50.0)
            _ranker.record_outcome(_approx_ev, won)
        except Exception as _sre:
            log.debug(f"[SignalRanker] record_outcome failed: {_sre}")

        # Debate Council — update reputation based on trade outcome
        try:
            from meta_ai.debate_council import get_debate_council
            get_debate_council().record_outcome(trade_id, won)
        except Exception as _dce:
            log.debug(f"[Debate] record_outcome failed: {_dce}")

        # Feed outcome back to ensemble so accuracy buffers update (dashboard display)
        try:
            ensemble = self._ensemble
            if ensemble is not None:
                # Approximate the ML predicted direction from trade direction + confidence
                # (direction=1→LONG predicted >0.5, direction=-1→SHORT predicted <0.5)
                pred_dir = 0.5 + (trade.direction * trade.confidence / 200.0)
                actual_dir = 1 if net_pnl > 0 else 0
                for model_key in ("lstm_bilstm", "gru_model", "cnn_bilstm", "tree_ens"):
                    ensemble.record_outcome(model_key, pred_dir, actual_dir)
        except Exception as _e:
            log.warning(f"[post-trade] ensemble.record_outcome failed [{trade.symbol}]: {_e}")

        # Shadow mode: record outcome so variant B can be evaluated
        try:
            from trading.shadow_mode import get_shadow_tracker
            get_shadow_tracker().record_outcome(trade_id, won, net_pnl_pct)
        except Exception as _e:
            log.debug(f"[post-trade] shadow_mode.record_outcome failed [{trade.symbol}]: {_e}")

        # Online Direction Learner — update with actual direction outcome
        try:
            from ml.online_direction_learner import get_direction_learner
            # actual_direction = which direction WOULD HAVE been profitable
            # If trade won, direction was correct. If lost, opposite was correct.
            _actual_dir = trade.direction if won else -trade.direction
            # Reconstruct vote context from trade's signal scores if available
            _odl_sig_scores = getattr(trade, "_signal_scores", {}) or {}
            _odl_long  = {k: v for k, v in _odl_sig_scores.items() if v > 0}
            _odl_short = {k: v for k, v in _odl_sig_scores.items() if v < 0}
            _odl_mkt   = {
                "rsi":         50.0,
                "entropy":     0.5,
                "funding_rate": 0.0,
                "atr_pct":     0.01,
                "oi_velocity": 0.0,
                "confidence":  float(trade.confidence or 60.0),
            }
            get_direction_learner().update(
                long_votes    = _odl_long,
                short_votes   = _odl_short,
                signal_scores = _odl_sig_scores,
                regime        = str(getattr(trade, "regime", "unknown") or "unknown"),
                market        = _odl_mkt,
                actual_direction = _actual_dir,
                won           = won,
            )
        except Exception as _odl_e:
            log.debug(f"[ODL] update failed [{trade.symbol}]: {_odl_e}")

        # Inversion check — are rejected trades outperforming accepted trades?
        try:
            from trading.rejection_tracker import get_rejection_tracker
            from database.db_manager import get_closed_trades
            _recent = get_closed_trades(mode="paper", limit=50)
            _acc_pnls = [float(t.get("pnl_pct", 0.0)) for t in _recent
                         if t.get("pnl_pct") is not None]
            if _acc_pnls:
                get_rejection_tracker().check_inversion(_acc_pnls)
        except Exception as _ie:
            log.debug(f"[inversion_check] paper failed: {_ie}")

        # Meta-AI: propagate outcome to ATC, MAML, Circuit Breaker
        try:
            from meta_ai.controller import get_meta_ai
            get_meta_ai().on_trade_closed(
                trade_id   = trade_id,
                won        = won,
                pnl_pct    = net_pnl_pct,
                trade_data = {
                    "symbol":           trade.symbol,
                    "direction":        trade.direction,
                    "pnl_usdt":         net_pnl,
                    "pnl_pct":          net_pnl_pct,
                    "confidence_score": trade.confidence,
                    "exit_reason":      reason,
                },
            )
        except Exception as _e:
            log.warning(f"[post-trade] meta_ai.on_trade_closed failed [{trade.symbol}]: {_e}")

        # Feed outcome to concept drift detector
        try:
            from ml.concept_drift import get_drift_monitor
            dm = get_drift_monitor()
            predicted_dir = trade.direction
            actual_dir    = 1 if net_pnl > 0 else -1
            dm.record_prediction_outcome(trade.symbol, predicted_dir, actual_dir)
            if trade.entry_price > 0:
                ret = (fill_exit - trade.entry_price) / trade.entry_price * trade.direction
                dm.record_price_return(trade.symbol, float(ret))
        except Exception as _e:
            log.debug(f"[post-trade] concept_drift.record failed [{trade.symbol}]: {_e}")

        for strat in trade.strategies:
            self._selector.record_trade_outcome([strat], won, net_pnl_pct, mfe, mae)

        # Save training record WITH the entry feature vector for accurate incremental training
        try:
            _feats = None
            if trade.entry_features is not None:
                try:
                    _feats = {
                        "vec":    trade.entry_features.tolist(),
                        "regime": str(getattr(trade, "regime", "unknown") or "unknown"),
                    }
                except Exception as _e:
                    log.debug(f"[post-trade] entry_features.tolist failed: {_e}")
            _dur_min = int((datetime.now(timezone.utc) - trade.opened_at
                            ).total_seconds() / 60) if trade.opened_at else 0
            save_training_record(
                symbol           = trade.symbol,
                strategy         = trade.strategies[0] if trade.strategies else "unknown",
                entry_price      = trade.entry_price,
                exit_price       = fill_exit,
                direction        = trade.direction,
                pnl_pct          = net_pnl_pct,
                mfe_ratio        = mfe,
                mae_ratio        = mae,
                confidence_score = trade.confidence,
                mode             = "paper",
                features         = _feats,
                capital_usdt     = float(trade.capital),
                leverage         = int(trade.leverage),
                duration_minutes = _dur_min,
                trade_type       = str(getattr(trade, "trade_type", "standard")),
            )
        except Exception as _e:
            log.warning(f"[post-trade] save_training_record failed [{trade.symbol}]: {_e}")

        # Counterfactual analysis — "what if exit was 2 bars earlier?"
        try:
            from ml.causal_inference import get_counterfactual_analyzer
            from data.market_data import get_ohlcv
            cf = get_counterfactual_analyzer()
            df = get_ohlcv(trade.symbol, "15m", limit=(mfe_data.get("bars", 20) if mfe_data else 20) + 5,
                           futures=True)
            if df is not None and len(df) > 3:
                cf.analyze_trade(
                    trade_data={
                        "entry_price": trade.entry_price,
                        "exit_price":  fill_exit,
                        "direction":   trade.direction,
                        "stop_loss":   trade.stop_loss,
                        "take_profit": trade.take_profit,
                        "capital":     trade.capital,
                        "leverage":    trade.leverage,
                    },
                    price_history=df["close"],
                )
        except Exception as _e:
            log.debug(f"[post-trade] causal_inference.analyze_trade failed [{trade.symbol}]: {_e}")

        # Record in Dreamer v3 world model — learns compressed market dynamics
        try:
            from ml.models.world_model import get_dreamer_trainer
            dreamer = get_dreamer_trainer()
            trade_state = {
                "pnl_pct":    net_pnl_pct,
                "mfe_pct":    mfe * 100,
                "mae_pct":    mae * 100,
                "bars_held":  mfe_data.get("bars", 0) if mfe_data else 0,
                "atr_pct":    0.02,
                "volume_ratio": 1.0,
                "rsi":        50.0,
                "regime_encoded": 0.0,
            }
            action = np.array([0.5, 0.0, 1.0], dtype=np.float32)  # exit action
            dreamer.record_trade(trade_state, action, net_pnl_pct, mfe * 100)
        except Exception as _e:
            log.debug(f"[post-trade] dreamer.record_trade failed [{trade.symbol}]: {_e}")

        # Record in MFE Capture Learner — learns from MFE vs actual exit
        # This is the core data source for profit tailgating AI improvement
        try:
            from ml.models.mfe_capture_learner import get_mfe_capture_learner
            learner = get_mfe_capture_learner()
            learner._db.record_trade(
                symbol       = trade.symbol,
                strategy     = trade.strategies[0] if trade.strategies else "unknown",
                entry_price  = trade.entry_price,
                exit_price   = fill_exit,
                mfe_pct      = mfe,
                mae_pct      = mae,
                exit_pnl_pct = net_pnl_pct,
                bars_held    = mfe_data.get("bars", 0) if mfe_data else 0,
                exit_reason  = reason,
                confidence   = trade.confidence,
                regime       = trade.regime,
            )
            # Retrain in background when enough data accumulates
            n_records = len(learner._db._records)
            if n_records >= learner._min_samples and n_records % 10 == 0:
                import threading
                t = threading.Thread(
                    target=learner.train, daemon=True, name="mfe-retrain")
                t.start()
                log.info(f"MFE Capture Learner retraining ({n_records} trades)")
        except Exception as e:
            log.debug(f"MFE capture record error: {e}")

        # Feed MAML — fast regime adaptation learns from every trade outcome
        try:
            if trade.entry_features is not None:
                from meta_ai.maml import get_maml
                get_maml().record_trade(trade.entry_features, won)
        except Exception as _maml_e:
            log.debug(f"[post-trade] maml.record_trade failed [{trade.symbol}]: {_maml_e}")

        # Publish
        publish(Events.TRADE_CLOSED, {
            "mode":      "paper",
            "trade_id":  trade_id,
            "symbol":    trade.symbol,
            "direction": trade.direction,
            "entry":     trade.entry_price,
            "exit":      fill_exit,
            "pnl":       net_pnl,
            "pnl_pct":   net_pnl_pct,
            "reason":    reason,
            "mfe":       mfe,
            "mae":       mae,
        })

        direction_str = "LONG" if trade.direction == 1 else "SHORT"
        pnl_str = f"+{net_pnl:.2f}" if net_pnl >= 0 else f"{net_pnl:.2f}"
        log.info(f"[PAPER] CLOSED {trade.symbol} {direction_str} @{fill_exit:.4f} "
                 f"PnL={pnl_str} USDT ({net_pnl_pct:+.2f}%) [{reason}] "
                 f"MFE={mfe:.2f}% MAE={mae:.2f}%")

        self._save_checkpoint()

        # Record today's daily performance summary (upsert — updates existing row)
        try:
            import sqlite3 as _sqlite3
            from datetime import date as _date
            from database.db_manager import save_daily_performance as _sdp
            _today = _date.today().isoformat()
            with _sqlite3.connect("storage/trading_bot.db", timeout=30) as _conn:
                _cur = _conn.cursor()
                _cur.execute(
                    "SELECT COUNT(*), COALESCE(SUM(pnl_usdt),0), "
                    "COALESCE(SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END),0) "
                    "FROM trades WHERE status='closed' AND DATE(closed_at)=? "
                    "AND exit_reason != 'session_restart'",
                    (_today,)
                )
                _row = _cur.fetchone()
            if _row and _row[0] > 0:
                _sdp(
                    pnl_usdt=float(_row[1]),
                    pnl_pct=float(_row[1]) / max(self._initial_capital, 1) * 100,
                    trades=int(_row[0]),
                    wins=int(_row[2]),
                    capital=self._capital,
                )
        except Exception as _e:
            log.debug(f"[daily_performance] save failed: {_e}")

        # Check leverage unlock after every 10 trades
        try:
            from database.db_manager import get_trade_stats
            stats = get_trade_stats("paper")
            if stats["total"] > 0 and stats["total"] % 10 == 0:
                self._risk.check_leverage_unlock(stats["win_rate"], stats["total"])
        except Exception as _e:
            log.debug(f"[leverage_unlock] check failed: {_e}")

    # ── Opportunity Interruptor ───────────────────────────────────────────────

    def _opportunity_interruptor_loop(self) -> None:
        """Checks every 2 minutes whether any exploration trade should be released early."""
        time.sleep(180)  # give bot 3 min to settle before first check
        while self._running:
            try:
                self._check_opportunity_interrupt()
            except Exception as _e:
                log.debug(f"[opp_interrupt] check error: {_e}")
            time.sleep(120)

    def _check_opportunity_interrupt(self) -> None:
        """
        Closes the worst-performing open exploration trade early when ALL hold:
          1. Trade open ≥ 15 min  (RecoveryPredictor training data already captured)
          2. Trade unrealized PnL ≤ 0  (no profit being sacrificed)
          3. Scanner has a new symbol scoring ≥ 75/100  (Fix 3-D1: raised threshold)
          4. New signal expected value > hold expected value  (Fix 3-D2: EV comparison
             using RecoveryPredictor to estimate recovery probability of the candidate)

        Only closes one trade per cycle.
        """
        if self._scanner is None:
            return

        with self._lock:
            open_trades = list(self._open_trades.values())

        if not open_trades:
            return

        now = datetime.now(timezone.utc)
        open_symbols = {t.symbol for t in open_trades}

        # Condition 3: scanner must have a compelling signal not already in a trade
        # Fix 3-D1: threshold raised to 75 (was 65)
        top_signals = self._scanner.get_top_symbols(15)
        best_new = next(
            (s for s in top_signals
             if s.symbol not in open_symbols and s.total_score >= 75.0),
            None,
        )
        if best_new is None:
            return

        # Condition 4 prep: new signal expected value (Fix 3-D2)
        # Expected value = scanner quality × average historical USDT profit per trade
        try:
            from database.db_manager import get_strategy_performance
            perfs = get_strategy_performance()
            if perfs:
                avg_pnl_pct = float(
                    sum(p.get("avg_pnl", 0) for p in perfs) / len(perfs)
                )
            else:
                avg_pnl_pct = 0.02  # 2% baseline
        except Exception:
            avg_pnl_pct = 0.02

        # Find the worst-performing qualifying exploration trade
        candidate = None
        worst_pnl  = 0.0

        for trade in open_trades:
            if trade.trade_type != "exploration":
                continue

            age_s = (now - trade.opened_at).total_seconds()
            if age_s < 900:  # must be open ≥ 15 minutes
                continue

            pnl = trade.unrealized_pnl
            if pnl > 0:     # never sacrifice a trade that is in profit
                continue

            if candidate is None or pnl < worst_pnl:
                candidate = trade
                worst_pnl = pnl

        if candidate is None:
            return

        # Condition 4: compare expected values (Fix 3-D2)
        # Hold EV: recovery probability × magnitude of loss that could be recovered
        hold_prob = 0.35  # pessimistic default for a trade that is at/below breakeven
        exit_stats = self._exit.get_trade_stats(candidate.trade_id)
        if exit_stats is not None:
            rp = getattr(self._exit, "_recovery_pred", None)
            if rp is not None and getattr(rp, "is_trained", False):
                try:
                    rec = rp.predict(
                        mae_pct         = float(exit_stats.get("mae_pct", 0)),
                        mfe_pct         = float(exit_stats.get("mfe_pct", 0)),
                        current_pnl_pct = float(candidate.unrealized_pnl_pct),
                        bars_held       = int(exit_stats.get("bars", 0)),
                        confidence      = float(candidate.confidence),
                        strategy        = (candidate.strategies[0]
                                           if candidate.strategies else "unknown"),
                        regime          = candidate.regime,
                        direction       = candidate.direction,
                    )
                    hold_prob = float(rec.get("recovery_prob", 0.35))
                except Exception as _rp_e:
                    log.debug(f"[opp_interrupt] RecoveryPredictor error: {_rp_e}")

        # Hold EV = probability of recovering the current loss back to breakeven
        hold_ev = hold_prob * abs(candidate.unrealized_pnl)

        # New signal EV = scanner quality fraction × expected USDT profit per trade
        new_signal_ev = (best_new.total_score / 100.0) * abs(avg_pnl_pct / 100.0 * candidate.capital)

        if new_signal_ev <= hold_ev:
            log.debug(
                f"[OPP_INTERRUPT] Skipping: hold_ev=${hold_ev:.2f} "
                f"(prob={hold_prob:.2f}) >= new_ev=${new_signal_ev:.2f} "
                f"({best_new.symbol} score={best_new.total_score:.1f})"
            )
            return

        age_min = (now - candidate.opened_at).total_seconds() / 60
        price   = get_price(candidate.symbol) or candidate.current_price
        log.info(
            f"[OPP_INTERRUPT] Releasing exploration {candidate.symbol} "
            f"(age={age_min:.1f}m pnl=${candidate.unrealized_pnl:.2f} "
            f"hold_ev=${hold_ev:.2f}) → {best_new.symbol} "
            f"(score={best_new.total_score:.1f} new_ev=${new_signal_ev:.2f})"
        )
        self._close_trade(candidate.trade_id, price, "opportunity_interrupt")

    # ── Snapshot loop ─────────────────────────────────────────────────────────

    def _snapshot_loop(self) -> None:
        """Record enriched price snapshots every 60 seconds for ExitPredictor training."""
        while self._running:
            time.sleep(60)
            with self._lock:
                trades = list(self._open_trades.values())
            for trade in trades:
                try:
                    price = get_price(trade.symbol) or trade.current_price
                    ret = (price - trade.entry_price) / trade.entry_price * trade.direction
                    upnl = trade.capital * ret * trade.leverage
                    upnl_pct = ret * trade.leverage * 100

                    # Get MFE/MAE from exit engine tracker
                    mfe_pct = 0.0
                    mae_pct = 0.0
                    bars_held = 0
                    es = self._exit.get_trade_stats(trade.trade_id)
                    if es:
                        mfe_pct   = float(es.get("mfe_pct", 0))
                        mae_pct   = float(es.get("mae_pct", 0))
                        bars_held = int(es.get("bars", 0))

                    # Compute ATR and RSI directly from raw OHLCV — no compute_all needed
                    atr_pct = 0.0
                    rsi_14  = 50.0
                    try:
                        df_snap = get_ohlcv(trade.symbol, "15m", limit=20)
                        if df_snap is not None and len(df_snap) >= 15:
                            h = df_snap["high"].values
                            l = df_snap["low"].values
                            c = df_snap["close"].values
                            # True Range
                            tr = np.maximum(h[1:] - l[1:], np.maximum(
                                np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
                            atr_v = float(tr[-14:].mean())
                            atr_pct = (atr_v / price * 100) if price > 0 else 0.0
                            # RSI(14)
                            deltas = np.diff(c)
                            gains  = np.where(deltas > 0, deltas, 0.0)
                            losses = np.where(deltas < 0, -deltas, 0.0)
                            avg_g  = gains[-14:].mean()
                            avg_l  = losses[-14:].mean()
                            rs     = avg_g / (avg_l + 1e-10)
                            rsi_14 = float(100.0 - 100.0 / (1.0 + rs))
                    except Exception:
                        pass

                    add_snapshot(
                        trade.trade_id, price, upnl, upnl_pct,
                        mfe_pct=mfe_pct, mae_pct=mae_pct,
                        atr_pct=atr_pct, rsi_14=rsi_14,
                        bars_held=bars_held,
                    )
                    # Flush peak P&L to DB — uses MAX/MIN SQL so peaks never shrink
                    update_peak_pnl(
                        trade.trade_id,
                        trade.peak_profit_usdt,
                        trade.peak_loss_usdt,
                    )
                except Exception:
                    pass

    # ── Dashboard data ────────────────────────────────────────────────────────

    def _rest_price_loop(self) -> None:
        """
        REST mark-price fallback poller — runs every 2 seconds but only fetches
        symbols that the WebSocket has NOT updated recently (>3 seconds stale).

        When the WebSocket is healthy (typical), this loop does nothing for
        symbols already covered, eliminating duplicate API calls and the
        race window that caused peak P&L display inconsistency.

        When WebSocket drops or lags, it falls back to a SINGLE batch REST call
        (futures_mark_price with no symbol = all marks in one request) rather
        than N sequential per-symbol calls — dramatically reducing API usage
        and latency when N open trades exist.
        """
        from data.binance_client import get_client
        from data.websocket_manager import _price_cache, get_ws_age
        log.info("REST price poller started (smart fallback — batch call when WebSocket stale)")

        while self._running:
            try:
                with self._lock:
                    open_syms    = {t.symbol for t in self._open_trades.values()}
                    pending_syms = set(self._pending_entries.keys())
                symbols = list(open_syms | pending_syms)

                if not symbols:
                    time.sleep(2)
                    continue

                # Only REST-poll symbols the WebSocket hasn't updated in >3s
                stale = [s for s in symbols if get_ws_age(s) > 3.0]

                if not stale:
                    # WebSocket is covering everything — REST not needed this cycle
                    time.sleep(2)
                    continue

                # ONE batch call returns all mark prices — no matter how many stale symbols
                try:
                    all_marks = get_client().futures_mark_price()  # list of all symbols
                    mark_map  = {
                        m["symbol"]: float(m.get("markPrice", 0) or 0)
                        for m in all_marks
                        if isinstance(m, dict) and m.get("markPrice")
                    }
                    for sym in stale:
                        price = mark_map.get(sym, 0)
                        if price > 0:
                            _price_cache[sym] = price
                            self._on_price_tick(sym, price)
                except Exception as _batch_err:
                    # Batch failed — fall back to individual calls for stale symbols only
                    log.debug(f"REST batch failed ({_batch_err}), falling back to per-symbol")
                    for sym in stale:
                        try:
                            result = get_client().futures_mark_price(symbol=sym)
                            price  = float(result.get("markPrice", 0) or result.get("price", 0))
                            if price > 0:
                                _price_cache[sym] = price
                                self._on_price_tick(sym, price)
                        except Exception as _e:
                            log.debug(f"REST price fetch failed {sym}: {_e}")

            except Exception as e:
                log.debug(f"REST price loop error: {e}")
            time.sleep(2)

    def _bulk_ws_subscribe(self, symbols: list) -> None:
        """
        Start WebSocket once — !miniTicker@arr covers ALL symbols automatically.
        No individual subscriptions needed.
        """
        try:
            if not self._ws_started:
                ws_start(market="futures")  # starts !miniTicker@arr stream
                add_price_callback(self._on_price_tick)
                self._ws_started = True
                log.info("WebSocket started — all futures prices via !miniTicker@arr")
        except Exception as e:
            log.debug(f"WS start error: {e}")

    def _ensure_ws_subscribed(self, symbol: str) -> None:
        """
        On trade open: subscribe aggTrade stream for tick-level precision.
        !miniTicker@arr already provides price; aggTrade adds faster exit checking.
        """
        try:
            if symbol not in self._ws_subscribed:
                # Subscribe aggTrade for tick-level exit precision on this trade
                subscribe_symbols([symbol], full=True)
                self._ws_subscribed.add(symbol)
        except Exception as e:
            log.debug(f"WS trade-stream error for {symbol}: {e}")

    def get_open_trades_display(self) -> List[Dict]:
        with self._lock:
            trades = list(self._open_trades.values())
        result = []
        for t in trades:
            # !miniTicker@arr keeps price_cache fresh for all symbols
            price = get_price(t.symbol) or t.current_price or t.entry_price
            ret = (price - t.entry_price) / t.entry_price * t.direction
            upnl = t.capital * ret * t.leverage
            upnl_pct = ret * t.leverage * 100
            exit_stats = self._exit.get_trade_stats(t.trade_id) or {}

            # Reconcile peak P&L with the live-computed upnl so the display is
            # always consistent. The REST poller writes to _price_cache THEN calls
            # _on_price_tick — there is a brief window where the cached price is
            # newer than peak_loss/peak_profit. This ensures they never diverge
            # visually. The in-memory update here mirrors what _on_price_tick does.
            if upnl > t.peak_profit_usdt:
                t.peak_profit_usdt = upnl
            if upnl < t.peak_loss_usdt:
                t.peak_loss_usdt = upnl

            # MFE/MAE: use max of exit engine tracker vs current live ret so the
            # percentage columns are also consistent with current price.
            live_ret_pct = ret * 100   # unleveraged %
            mfe_pct = max(float(exit_stats.get("mfe_pct", 0)), max(0.0, live_ret_pct))
            mae_pct = max(float(exit_stats.get("mae_pct", 0)), max(0.0, -live_ret_pct))

            result.append({
                "trade_id":          t.trade_id,
                "symbol":            t.symbol,
                "direction":         "LONG" if t.direction == 1 else "SHORT",
                "entry_price":       t.entry_price,
                "entry":             t.entry_price,
                "current_price":     price,
                "current":           price,
                "stop_loss":         exit_stats.get("trailing_sl", t.stop_loss),
                "take_profit":       t.take_profit,
                "unrealized_pnl":    upnl,
                "pnl_usdt":          upnl,
                "unrealized_pnl_pct": upnl_pct,
                "pnl_pct":           upnl_pct,
                "capital_used":      t.capital,
                "capital":           t.capital,
                "quantity":          t.quantity,
                "qty":               t.quantity,
                "leverage":          t.leverage,
                "confidence":        t.confidence,
                "strategies":        ", ".join(t.strategies[:3]),
                "strategy":          t.strategies[0] if t.strategies else "",
                "patterns":          ", ".join(t.patterns[:2]),
                "regime":            t.regime,
                "mfe_pct":           mfe_pct,
                "mae_pct":           mae_pct,
                "peak_profit_usdt":  t.peak_profit_usdt,
                "peak_loss_usdt":    t.peak_loss_usdt,
                "opened_at":         t.opened_at.strftime("%H:%M:%S"),
                "mode":              "PAPER",
            })
        return result

    def get_pnl_snapshot(self) -> dict:
        """
        Lock-free-fast snapshot of open trade PnL for dashboard callbacks.

        Reads ONLY the pre-computed attributes that _on_price_tick writes
        atomically on every price update.  Does NOT call get_trade_stats() or
        any other ExitEngine method.  Acquires the lock once for < 1ms to copy
        the trade list — everything else is computed outside the lock.

        This is what update_live_price_store and update_header_badges should
        call instead of get_open_trades_display().  Eliminates the ~200ms
        get_trade_stats() bottleneck that caused the "frozen dashboard" symptom
        under CPU=100% load.
        """
        with self._lock:
            items = [
                (t.trade_id.replace("-", ""),
                 t.symbol,
                 t.direction,
                 t.entry_price,
                 float(t.current_price  or t.entry_price),
                 float(t.unrealized_pnl or 0.0),
                 float(t.capital        or 0.0),
                 int(t.leverage         or 1),
                 float(t.confidence     or 0.0),
                 float(t.peak_profit_usdt or 0.0),
                 float(t.peak_loss_usdt   or 0.0),
                 ", ".join(t.strategies[:3]),
                 t.opened_at.strftime("%H:%M:%S") if t.opened_at else "",
                 float(t.stop_loss   or 0.0),
                 float(t.take_profit or 0.0),
                 str(getattr(t, "experiment_idea", "") or ""),
                )
                for t in self._open_trades.values()
            ]
            capital = float(self._capital or 0)

        total_upnl = sum(row[5] for row in items)
        rows = {}
        for (tid, sym, d, entry, cur, upnl, cap, lev, conf,
             pk_p, pk_l, strats, opened, sl, tp, idea) in items:
            d_sign  = 1 if d == 1 else -1
            ret_pct = (cur - entry) / entry * d_sign * 100 if entry > 0 else 0.0
            rows[tid] = {
                "symbol":    sym,
                "direction": "LONG" if d == 1 else "SHORT",
                "entry":     entry,
                "cur":       cur,
                "pnl":       upnl,
                "pnl_pct":   ret_pct * lev,
                "pnl_col":   "#00ff88" if upnl >= 0 else "#ff4444",
                "capital":   cap,
                "leverage":  lev,
                "confidence": conf,
                "peak_profit_usdt": pk_p,
                "peak_loss_usdt":   pk_l,
                "strategies": strats,
                "opened_at":  opened,
                "stop_loss":  sl,
                "take_profit": tp,
                "idea":       idea,
            }
        return {
            "total_upnl": total_upnl,
            "capital":    capital,
            "n_open":     len(items),
            "rows":       rows,
        }

    def get_portfolio_summary(self) -> Dict:
        with self._lock:
            capital = self._capital
            n_open  = len(self._open_trades)
        total_upnl = sum(
            t.unrealized_pnl for t in self._open_trades.values()
        )
        return {
            "capital":       capital,
            "initial":       self._initial_capital,
            "total_pnl":     capital + total_upnl - self._initial_capital,
            "open_trades":   n_open,
            "unrealized_pnl": total_upnl,
        }

    def _save_checkpoint(self) -> None:
        try:
            from core.checkpoint import load as load_cp, save as save_cp
            cp = load_cp()
            cp.setdefault("capital", {})
            cp["capital"]["paper_balance"] = self._capital
            if cp["capital"].get("paper_initial") is None:
                cp["capital"]["paper_initial"] = self._initial_capital
            save_cp(cp)
        except Exception as _e:
            log.debug(f"[checkpoint_save] capital save failed: {_e}")
