"""
Live Trader — executes real trades on Binance Futures using the same
strategy pipeline as PaperTrader, but routes orders through the REST API.

Architecture mirrors paper_trader.py exactly so paper→live switching is seamless:
  - Same strategy selector, risk manager, exit engine
  - Same MFE/MAE tracking and training record saving
  - Difference: orders go to Binance, not a simulated fill

Order lifecycle:
  1. can_open_trade() ✓ → calculate_position_size() → set_leverage()
  2. place_order(MARKET) → get fill price from order response
  3. Set stop-loss order + take-profit order (separate limit/stop orders)
  4. Register with RiskManager + ExitEngine
  5. On exit signal: place closing MARKET order, cancel pending SL/TP
  6. Save closed trade to DB, emit events
"""

import time
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np

from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import publish, subscribe, Events
from core.checkpoint import load as load_cp, save as save_cp
from database.db_manager import (save_trade, close_trade, add_snapshot,
                                  save_training_record, update_strategy_performance,
                                  get_open_trades, update_peak_pnl)
from data.binance_client import (
    get_futures_symbols, get_klines, set_leverage, set_margin_type,
    place_order, cancel_order, get_open_orders, close_all_positions,
    get_position_info, get_account_balance, get_quantity_precision,
    get_price_precision
)
from data.market_data import (get_ohlcv, get_multi_timeframe, get_futures_extras,
                               get_orderbook_features, calculate_atr)
import data.websocket_manager as _ws_module
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe
from analysis.patterns import get_all_patterns
from ml.features import build_feature_vector, build_sequence, scale_features
from ml.models.ensemble import MasterEnsemble
from ml.rl.rl_agents import RLEnsemble
from strategies.selector import StrategySelector
from trading.risk_manager import RiskManager
from trading.exit_engine import ExitEngine, MFEMAETracker
from trading.scanner import SymbolScanner

log = get_logger("live_trader")


@dataclass
class LiveTrade:
    trade_id:       str
    symbol:         str
    direction:      int          # 1=long, -1=short
    entry_price:    float
    quantity:       float
    capital_usdt:   float
    leverage:       int
    stop_loss:      float
    take_profit:    float
    sl_order_id:    Optional[str] = None
    tp_order_id:    Optional[str] = None
    strategy:       str = ""
    confidence:     float = 0.0
    opened_at:      str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    db_id:          Optional[int] = None
    mfe_tracker:    Optional[object] = None
    highest_price:  float = 0.0
    lowest_price:   float = float("inf")
    bar_count:      int = 0
    entry_features: Optional[object] = None   # feature vector at entry — for ML training records
    peak_profit_usdt: float = 0.0             # highest unrealized profit in USDT ever reached
    peak_loss_usdt:   float = 0.0             # worst unrealized loss in USDT ever touched
    trade_type:       str   = "standard"      # "standard" | "exploration"


class LiveTrader:
    """
    Production live trading engine.
    Connects to Binance Futures, manages real orders, and tracks
    all positions with the same risk/exit logic as PaperTrader.
    """

    def __init__(self,
                 ensemble: MasterEnsemble,
                 rl_ensemble: RLEnsemble,
                 risk_manager: RiskManager,
                 exit_engine: ExitEngine,
                 scanner: SymbolScanner,
                 selector: StrategySelector):

        self._ensemble      = ensemble
        self._rl            = rl_ensemble
        self._risk          = risk_manager
        self._exit          = exit_engine
        self._scanner       = scanner
        self._selector      = selector
        self._ws            = _ws_module

        self._open_trades:  Dict[str, LiveTrade] = {}  # trade_id → LiveTrade
        self._lock          = threading.Lock()
        self._running       = False
        self._session_id:   str = ""           # set in start()
        # Online direction learner entry cache — symbol → entry feature dict
        self._odl_cache:    Dict[str, dict] = {}

        # Threads
        self._strategy_thread:  Optional[threading.Thread] = None
        self._monitor_thread:   Optional[threading.Thread] = None
        self._reconcile_thread: Optional[threading.Thread] = None

        # Config
        self._symbols: List[str] = []
        self._bar_interval  = cfg.get("trading.bar_interval_seconds", 60)
        self._top_n_symbols = cfg.get("scanner.top_n_symbols", 20)
        self._min_confidence = cfg.get("trading.min_confidence", 62.0)
        self._slippage_pct  = cfg.get("trading.live_slippage_pct", 0.03)  # 0.03% for market orders
        self._fee_pct       = cfg.get("trading.taker_fee_pct", 0.04)      # Binance USDT-M taker

        # Track per-symbol last bar timestamp to avoid re-processing same candle
        self._last_bar_ts:  Dict[str, int] = {}

        # Capital tracking
        self._capital       = 0.0

        # Subscribe to kill switch
        subscribe(Events.KILL_SWITCH, self._on_kill_switch)
        subscribe(Events.MODE_CHANGED, self._on_mode_change)

    # ── Public Control ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start live trading. Syncs account state first."""
        self._session_id = str(uuid.uuid4())
        log.info(f"Live session started: {self._session_id[:8]}…")
        log.info("Starting live trader — syncing account state...")

        # Sync capital from Binance
        self._sync_capital()

        # Reconcile any open positions from DB vs Binance
        self._reconcile_positions()

        # Start WebSocket for real-time prices
        self._ws.start()
        self._ws.add_price_callback(self._on_price_tick)
        log.info("WebSocket started for live price feeds")

        self._running = True

        self._strategy_thread = threading.Thread(
            target=self._strategy_loop, daemon=True, name="live_strategy")
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="live_monitor")
        self._reconcile_thread = threading.Thread(
            target=self._periodic_reconcile_loop, daemon=True, name="live_reconcile")
        self._snapshot_thread = threading.Thread(
            target=self._snapshot_loop, daemon=True, name="live_snapshot")
        self._interruptor_thread = threading.Thread(
            target=self._opportunity_interruptor_loop,
            daemon=True, name="live-opp-interrupt")

        self._strategy_thread.start()
        self._monitor_thread.start()
        self._reconcile_thread.start()
        self._snapshot_thread.start()
        self._interruptor_thread.start()

        # Bounce-Back Intelligence
        try:
            from ml.models.bounce_back import get_bounce_back
            get_bounce_back().start()
            # Subscribe to BOUNCE_BACK_SIGNAL — without this the recovery
            # signal is published but nothing consumes it, so no recovery
            # trade is ever placed live.
            from core.event_bus import Events as _EvBB
            subscribe(_EvBB.BOUNCE_BACK_SIGNAL, self._on_bounce_back_signal)
            log.info("Bounce-Back Intelligence started + signal subscribed (live)")
        except Exception as _bbe:
            log.debug(f"[bounce_back] start failed: {_bbe}")

        log.info(f"Live trader started | Capital: ${self._capital:.2f} USDT")
        publish(Events.SYSTEM_READY, {"mode": "live", "capital": self._capital})

    def stop(self) -> None:
        """Graceful stop — does NOT close open positions (user must do manually or call emergency_stop)."""
        self._running = False
        log.warning("Live trader stopping — open positions remain open on Binance")

    def emergency_stop(self) -> None:
        """Close ALL open positions immediately via market orders."""
        log.critical("EMERGENCY STOP — closing all live positions")
        with self._lock:
            trade_ids = list(self._open_trades.keys())

        for tid in trade_ids:
            try:
                self._force_close_trade(tid, reason="emergency_stop")
            except Exception as e:
                log.error(f"Emergency close failed for {tid}: {e}")

        self._running = False
        publish(Events.KILL_SWITCH, {"reason": "emergency_stop"})

    def get_open_trades_display(self) -> List[Dict]:
        with self._lock:
            result = []
            for t in self._open_trades.values():
                current_price = self._ws.get_price(t.symbol) or t.entry_price
                pnl = (current_price - t.entry_price) * t.quantity * t.direction
                pnl_pct = (pnl / t.capital_usdt) * 100 if t.capital_usdt > 0 else 0

                # Reconcile peak P&L with current live price (mirrors paper_trader fix)
                if pnl > t.peak_profit_usdt:
                    t.peak_profit_usdt = pnl
                if pnl < t.peak_loss_usdt:
                    t.peak_loss_usdt = pnl

                result.append({
                    "trade_id":         t.trade_id,
                    "symbol":           t.symbol,
                    "direction":        "LONG" if t.direction == 1 else "SHORT",
                    "entry":            t.entry_price,
                    "entry_price":      t.entry_price,
                    "current":          current_price,
                    "current_price":    current_price,
                    "quantity":         t.quantity,
                    "capital":          t.capital_usdt,
                    "capital_used":     t.capital_usdt,
                    "leverage":         t.leverage,
                    "pnl_usdt":         round(pnl, 2),
                    "unrealized_pnl":   round(pnl, 2),
                    "pnl_pct":          round(pnl_pct, 2),
                    "unrealized_pnl_pct": round(pnl_pct, 2),
                    "strategy":         t.strategy,
                    "confidence":       t.confidence,
                    "stop_loss":        t.stop_loss,
                    "sl":               t.stop_loss,
                    "take_profit":      t.take_profit,
                    "tp":               t.take_profit,
                    "opened_at":        t.opened_at,
                    "bars":             t.bar_count,
                    "mode":             "LIVE",
                    "peak_profit_usdt": t.peak_profit_usdt,
                    "peak_loss_usdt":   t.peak_loss_usdt,
                })
            return result

    def get_portfolio_summary(self) -> Dict:
        with self._lock:
            n = len(self._open_trades)
            total_pnl = 0.0
            total_capital_at_risk = 0.0
            for t in self._open_trades.values():
                current_price = self._ws.get_price(t.symbol) or t.entry_price
                pnl = (current_price - t.entry_price) * t.quantity * t.direction
                total_pnl += pnl
                total_capital_at_risk += t.capital_usdt

        return {
            "mode":              "LIVE",
            "capital":           self._capital,
            "open_trades":       n,
            "total_at_risk":     round(total_capital_at_risk, 2),
            "unrealized_pnl":    round(total_pnl, 2),
            "risk_status":       self._risk.get_status(),
        }

    # ── Capital Sync ───────────────────────────────────────────────────────────

    def _sync_capital(self) -> None:
        try:
            balance = get_account_balance()
            usdt_balance = float(balance.get("USDT", {}).get("available", 0))
            if usdt_balance > 0:
                self._capital = usdt_balance
                self._risk.set_capital(usdt_balance)
                log.info(f"Account balance synced: ${usdt_balance:.2f} USDT")
            else:
                # Fallback to checkpoint capital if balance query fails
                cp = load_cp()
                self._capital = cp.get("capital", {}).get("current", 1000.0)
                self._risk.set_capital(self._capital)
                log.warning(f"Balance query returned 0, using checkpoint: ${self._capital:.2f}")
        except Exception as e:
            log.error(f"Capital sync failed: {e}")
            cp = load_cp()
            self._capital = cp.get("capital", {}).get("current", 1000.0)
            self._risk.set_capital(self._capital)

    # ── Reconciliation ─────────────────────────────────────────────────────────

    def _reconcile_positions(self) -> None:
        """
        Compare DB open trades vs Binance actual positions.
        If Binance shows a position we don't track → track it.
        If we track a trade but Binance shows no position → close it in DB.
        """
        try:
            db_trades = get_open_trades(mode="live")
            binance_positions = {
                p["symbol"]: p for p in get_position_info()
                if abs(float(p.get("positionAmt", 0))) > 0
            }

            for trade in db_trades:
                sym = trade["symbol"]
                if sym not in binance_positions:
                    log.warning(f"Reconcile: DB trade {trade['id']} for {sym} not on Binance — marking closed")
                    close_trade(
                        trade_id=str(trade["id"]),
                        exit_price=trade["entry_price"],
                        exit_reason="reconcile_missing",
                        pnl_usdt=0.0,
                        pnl_pct=0.0,
                        mode="live",
                    )
                else:
                    pos = binance_positions[sym]
                    amt = float(pos.get("positionAmt", 0))
                    direction = 1 if amt > 0 else -1
                    entry = float(pos.get("entryPrice", trade["entry_price"]))
                    lt = LiveTrade(
                        trade_id=str(trade["id"]),
                        symbol=sym,
                        direction=direction,
                        entry_price=entry,
                        quantity=abs(amt),
                        capital_usdt=float(trade.get("capital_usdt", 0)),
                        leverage=int(trade.get("leverage", 1)),
                        stop_loss=float(trade.get("stop_loss", 0)),
                        take_profit=float(trade.get("take_profit", 0)),
                        strategy=trade.get("strategy", ""),
                        confidence=float(trade.get("confidence_score", 0)),
                        opened_at=str(trade.get("opened_at", "")),
                        db_id=trade["id"],
                        # Restore peaks and trade_type from DB across restarts
                        peak_profit_usdt=float(trade.get("peak_profit_usdt", 0.0)),
                        peak_loss_usdt=float(trade.get("peak_loss_usdt",   0.0)),
                        trade_type=str(trade.get("trade_type", "standard")),
                    )
                    lt.mfe_tracker = MFEMAETracker(
                        trade_id=lt.trade_id,
                        symbol=sym,
                        entry_price=entry,
                        direction=direction,
                    )
                    with self._lock:
                        self._open_trades[lt.trade_id] = lt
                    self._risk.register_open_trade(lt.trade_id, sym, lt.capital_usdt, direction)
                    self._exit.register_trade(
                        trade_id=lt.trade_id,
                        symbol=sym,
                        entry_price=entry,
                        stop_loss=lt.stop_loss,
                        take_profit=lt.take_profit,
                        direction=direction,
                        strategy=lt.strategy,
                        confidence=float(lt.confidence),       # Fix 2-D2
                        capital_usdt=float(lt.capital_usdt),   # Fix 2-D1/2-D3
                    )
                    log.info(f"Reconcile: restored tracking for {sym} trade {lt.trade_id}")

        except Exception as e:
            log.error(f"Position reconciliation failed: {e}")

    def _periodic_reconcile_loop(self) -> None:
        while self._running:
            time.sleep(300)  # every 5 minutes
            try:
                self._sync_capital()
            except Exception as e:
                log.error(f"Periodic reconcile error: {e}")

    # ── Strategy Loop ──────────────────────────────────────────────────────────

    def _strategy_loop(self) -> None:
        while self._running:
            try:
                top_symbols = self._scanner.get_top_symbols(self._top_n_symbols)
                if not top_symbols:
                    time.sleep(10)
                    continue

                for sym_score in top_symbols:
                    if not self._running:
                        break
                    try:
                        self._evaluate_symbol(sym_score.symbol, sym_score)
                    except Exception as e:
                        log.debug(f"Eval error {sym_score.symbol}: {e}")

                time.sleep(self._bar_interval)
            except Exception as e:
                log.error(f"Strategy loop error: {e}")
                time.sleep(15)

    def _gate_reject(self, gate: str) -> None:
        """Record a gate rejection in the rejection shadow tracker (live mode)."""
        ctx = getattr(self, "_current_reject_ctx", {})
        if ctx.get("symbol") and ctx.get("entry_price", 0) > 0:
            try:
                from trading.rejection_tracker import get_rejection_tracker
                get_rejection_tracker().record_rejection(
                    gate        = gate,
                    symbol      = ctx["symbol"],
                    direction   = ctx.get("direction", 0),
                    entry_price = ctx["entry_price"],
                    confidence  = ctx.get("confidence", 60.0),
                    regime      = ctx.get("regime", "unknown"),
                    strategy    = ctx.get("strategy", ""),
                )
            except Exception:
                pass

    def _evaluate_symbol(self, symbol: str, sym_score) -> None:
        # Skip if already have position
        with self._lock:
            existing = any(t.symbol == symbol for t in self._open_trades.values())
        if existing:
            return

        # ── Fetch and enrich data ──────────────────────────────────────────────
        df_raw = get_ohlcv(symbol, "15m", limit=200, futures=True)
        if df_raw is None or len(df_raw) < 50:
            return

        df = compute_all(df_raw)
        df = enrich_dataframe(df)
        last = df.iloc[-1]

        # Bar deduplication
        bar_ts = int(last.get("timestamp", 0) if "timestamp" in df.columns else 0)
        if self._last_bar_ts.get(symbol) == bar_ts:
            return
        self._last_bar_ts[symbol] = bar_ts

        # ── Price override from WebSocket ──────────────────────────────────────
        ws_price = self._ws.get_price(symbol)
        entry_price = ws_price if ws_price and ws_price > 0 else float(last["close"])

        # Advance rejection shadow simulations for this symbol on every bar
        try:
            from trading.rejection_tracker import get_rejection_tracker
            get_rejection_tracker().on_price_update(symbol, entry_price)
        except Exception:
            pass

        # Rejection context — populated with richer values as we learn them below
        self._current_reject_ctx = {
            "symbol":     symbol,
            "entry_price": entry_price,
            "direction":  0,
            "confidence": 60.0,
            "regime":     "unknown",
            "strategy":   "",
        }

        # ── Multi-timeframe data ───────────────────────────────────────────────
        mtf = get_multi_timeframe(symbol, futures=True)

        # ── Futures extras ─────────────────────────────────────────────────────
        extras = get_futures_extras(symbol)

        # ── Enrich extras with on-chain advanced metrics ───────────────────────
        try:
            from analysis.onchain_advanced import get_advanced_onchain
            _oc_data = get_advanced_onchain().get_signals()
            if _oc_data:
                extras["onchain_composite"] = float(_oc_data.get("composite_score", 0.0))
                extras["onchain_bias"]      = _oc_data.get("bias", "neutral")
                extras["btc_mvrv_z"]        = float(_oc_data.get("btc", {}).get("mvrv_z", 0.0))
                extras["btc_nvt"]           = float(_oc_data.get("btc", {}).get("nvt", 30.0))
                extras["macro_ssr"]         = float(_oc_data.get("macro", {}).get("ssr", 50.0))
        except Exception as _e:
            log.debug(f"[onchain_advanced] {symbol}: {_e}")

        # ── Enrich extras with options market signals ──────────────────────────
        try:
            from analysis.options_signals import get_options_monitor
            _opt_data = get_options_monitor().get_combined_bias()
            if _opt_data:
                extras["options_combined_bias"] = float(_opt_data.get("combined_bias", 0.0))
                extras["options_btc_pcr"]       = float(_opt_data.get("btc_pcr", 1.0))
                extras["options_btc_iv"]        = float(_opt_data.get("btc_iv", 0.0))
                extras["options_gex_sign"]      = _opt_data.get("btc_gex_sign", "unknown")
                extras["options_overall_bias"]  = _opt_data.get("overall_bias", "neutral")
        except Exception as _e:
            log.debug(f"[options_signals] {symbol}: {_e}")

        # ── Enrich extras with liquidation cascade features ────────────────────
        try:
            from analysis.liquidation_cascade import get_cascade_detector
            _casc_feats = get_cascade_detector().get_cascade_features(symbol, df)
            if _casc_feats:
                extras["cascade_risk"]      = float(_casc_feats.get("cascade_risk", 0.0))
                extras["cascade_direction"] = int(_casc_feats.get("direction", 0))
                extras["cascade_imminent"]  = float(_casc_feats.get("imminent", False))
                extras["liq_volume_24h"]    = float(_casc_feats.get("liq_volume_24h", 0.0))
        except Exception as _e:
            log.debug(f"[liquidation_cascade] {symbol}: {_e}")

        # ── ML prediction ─────────────────────────────────────────────────────
        ml_signal  = {"direction": 0, "confidence": 50.0, "magnitude": 0.0}
        rl_signal  = {"direction": 0, "confidence": 50.0}
        atr        = float(last.get("atr_14", entry_price * 0.01) or entry_price * 0.01)

        # Always build feat_vec — needed for training record even if ensemble not trained
        feat_vec = None
        try:
            feat_vec = build_feature_vector(symbol, df, mtf_data=mtf, extras=extras)
        except Exception as _fve:
            log.debug(f"feat_vec error {symbol}: {_fve}")

        if self._ensemble and self._ensemble.is_trained and feat_vec is not None:
            try:
                fv_scaled = scale_features(feat_vec)
                seq = build_sequence(symbol, df, seq_len=60, mtf_data=mtf, extras=extras)
                # Use uncertainty-aware prediction — same as paper_trader
                ml_signal = self._ensemble.predict_with_uncertainty(fv_scaled, seq, n_samples=8)
                _unc = ml_signal.get("uncertainty", 0.0)
                if _unc > 0.0:
                    ml_signal["confidence"] = ml_signal["confidence"] * max(0.5, 1.0 - _unc * 0.5)
            except Exception as e:
                log.debug(f"ML predict error {symbol}: {e}")

        try:
            fv2 = build_feature_vector(symbol, df, mtf_data=mtf, extras=extras)
            if fv2 is not None:
                # Blend RL signal: if RL agrees, boost confidence slightly
                rl_sig = self._rl.predict(fv2)
                if rl_sig.get("signal") == ml_signal.get("direction"):
                    ml_signal["confidence"] = min(100, ml_signal.get("confidence", 50) + 5)
        except Exception as _e:
            log.debug(f"[rl_ensemble] predict failed [{symbol}]: {_e}")

        # ── Symbolic Regression formula signal ────────────────────────────────
        if feat_vec is not None and ml_signal:
            try:
                from ml.symbolic_regression import get_symbolic_adapter
                from ml.features import get_feature_names
                _feat_names = get_feature_names()
                if _feat_names and len(_feat_names) == len(feat_vec):
                    _feat_dict = dict(zip(_feat_names, feat_vec.tolist()))
                    _sym_sig = get_symbolic_adapter().get_entry_signal(_feat_dict, threshold=0.3)
                    _ml_dir  = ml_signal.get("direction", 0)
                    _sym_dir = _sym_sig.get("direction", 0)
                    _sym_str = _sym_sig.get("strength", 0.0)
                    if _sym_dir != 0 and _ml_dir != 0:
                        if _sym_dir == _ml_dir:
                            ml_signal["confidence"] = min(100,
                                ml_signal.get("confidence", 0) + _sym_str * 3)
                        else:
                            ml_signal["confidence"] = max(0,
                                ml_signal.get("confidence", 0) - _sym_str * 2)
            except Exception as _e:
                log.debug(f"[symbolic_regression] signal failed [{symbol}]: {_e}")

        # ── Sentiment from DB snapshot ─────────────────────────────────────────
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

        # ── Liquid Neural Network anomaly gate ────────────────────────────────
        try:
            from analysis.liquid_anomaly_detector import get_anomaly_score
            _anom = get_anomaly_score(symbol, df)
            if _anom.get("anomaly_gate", False):
                log.info(f"[LNN] {symbol} blocked — anomaly "
                         f"{_anom['anomaly_score']:.2f} > 0.75")
                self._gate_reject("lnn_anomaly"); return
        except Exception as _lnne:
            log.debug(f"[LNN] anomaly gate error [{symbol}]: {_lnne}")

        # ── Strategy selector ─────────────────────────────────────────────────
        try:
            agg = self._selector.get_signal(
                symbol=symbol,
                df=df,
                mtf_data=mtf,
                sentiment_score=sentiment_score,
                fg_score=fg_score,
                onchain=extras,
                ml_signal=ml_signal,
            )
        except Exception as e:
            log.debug(f"Selector error {symbol}: {e}")
            return

        if not agg.is_valid:
            self._gate_reject("signal_not_met"); return

        # Enrich reject context now that we have a signal
        self._current_reject_ctx.update({
            "direction":  agg.direction,
            "confidence": agg.confidence,
            "regime":     agg.regime or "unknown",
            "strategy":   agg.strategies_fired[0] if agg.strategies_fired else "",
        })

        # ── Meta-AI: ATC + Circuit Breaker gate ───────────────────────────────
        try:
            from meta_ai.controller import get_meta_ai
            _meta = get_meta_ai()
            _portfolio_state = {
                "heat_pct":      self._risk.get_portfolio_heat() * 100
                                 if hasattr(self._risk, "get_portfolio_heat") else 0,
                "n_open":        len(self._open_trades),
                "capital_pct":   100.0,
                "drawdown_pct":  0.0,
                "daily_pnl_pct": 0.0,
                "win_rate":      0.5,
            }
            _meta_result = _meta.on_signal(
                symbol          = symbol,
                signal_scores   = agg.signal_scores,
                agg_signal      = agg,
                df              = df,
                portfolio_state = _portfolio_state,
            )
            if not _meta_result.get("cb_allowed", True):
                log.debug(f"[CB] {symbol} blocked: {_meta_result.get('cb_reason')}")
                self._gate_reject("circuit_breaker"); return
            _atc_dec = _meta_result.get("atc_decision")
            # is_skip checks direction==0; only veto when ATC actually decided
            # (not passthrough/error — those have source != "atc")
            if _atc_dec and _atc_dec.is_skip and _atc_dec.source == "atc":
                log.debug(f"[ATC] {symbol} vetoed by ATC")
                self._gate_reject("atc_veto"); return
        except Exception as _e:
            log.debug(f"Meta-AI gate error [{symbol}]: {_e}")

        direction   = agg.direction
        confidence  = agg.confidence
        stop_loss   = agg.stop_loss
        take_profit = agg.take_profit
        strategy    = agg.strategies_fired[0] if agg.strategies_fired else "unknown"

        if confidence < self._min_confidence:
            self._gate_reject("min_confidence"); return

        # ── Validate SL/TP ────────────────────────────────────────────────────
        stop_loss, take_profit = self._risk.validate_sl_tp(
            entry_price, stop_loss, take_profit, direction)

        # ── Strategy Coroner gate (paper=live parity) ─────────────────────────
        _strategy_size_mult = 1.0
        try:
            from strategies.strategy_coroner import get_strategy_coroner
            _coroner = get_strategy_coroner()
            if _coroner.is_suspended(strategy):
                log.info(f"[Coroner] {symbol} BLOCKED — strategy '{strategy}' suspended")
                self._gate_reject("strategy_coroner"); return
            _strategy_size_mult = _coroner.get_size_multiplier(strategy)
        except Exception as _ce:
            log.debug(f"[Coroner] gate error [{symbol}]: {_ce}")

        # ── MetaFail / WinnerMiner / DirBias: disabled until 1000 closed trades ─
        # Re-activate at 1000+ trades with half-weight (50% compressed toward 1.0).
        _meta_fail_size_mult = 1.0
        _miner_size_mult     = 1.0
        _dir_bias_size_mult  = 1.0
        try:
            from database.db_manager import get_closed_trades_cached as _gtc
            _live_trade_count = len(_gtc(mode="live", limit=1001))
        except Exception:
            _live_trade_count = 0
        _trio_active_live = _live_trade_count >= 1000

        def _hw(m: float) -> float:
            return 1.0 + (m - 1.0) * 0.5

        if _trio_active_live:
            try:
                from ml.meta_failure_predictor import get_meta_failure_predictor
                _mfpr = get_meta_failure_predictor().score(
                    strategy=strategy, current_regime=agg.regime)
                _meta_fail_size_mult = _hw(_mfpr.get("size_mult", 1.0))
                _mfp_adj = _mfpr.get("confidence_adj", 0.0) * 0.5
                if _mfp_adj:
                    confidence = max(0.0, confidence + _mfp_adj)
                if _mfpr.get("action") == "block":
                    log.info(f"[MetaFail] {symbol} block (half-wt) — {_mfpr.get('reasoning','')}")
                    self._gate_reject("meta_failure"); return
                log.debug(f"[MetaFail] {symbol} ×{_meta_fail_size_mult:.2f} (half-wt)")
            except Exception as _mfpe:
                log.debug(f"[MetaFail] error [{symbol}]: {_mfpe}")

            try:
                from ml.winner_pattern_miner import get_winner_pattern_miner
                _mr = get_winner_pattern_miner().get_scoring(
                    strategy=strategy, regime=agg.regime,
                    direction=direction, confidence=confidence)
                _miner_size_mult = _hw(_mr.get("size_mult", 1.0))
                _mc_adj = _mr.get("confidence_adj", 0.0) * 0.5
                if _mc_adj:
                    confidence = max(0.0, confidence + _mc_adj)
                log.debug(f"[WinnerMiner] {symbol} ×{_miner_size_mult:.2f} (half-wt)")
            except Exception as _wme:
                log.debug(f"[WinnerMiner] error [{symbol}]: {_wme}")

        # ── Trade DNA Sequencer (paper=live parity) ────────────────────────────
        _dna_size_mult = 1.0
        _dna_score     = 60
        try:
            from ml.models.trade_dna import get_trade_dna
            _dna = get_trade_dna()
            _dna_result = _dna.score(
                df=df, strategy_name=strategy, regime=agg.regime,
                direction=direction, confidence=confidence,
            )
            _dna_score     = _dna_result.get("score", 60)
            _dna_size_mult = _dna_result.get("size_mult", 1.0)
            _dna_action    = _dna_result.get("action", "approve")
            if _dna_action == "reject":
                log.info(f"[DNA] {symbol} REJECTED — score={_dna_score}/100")
                self._gate_reject("trade_dna"); return
        except Exception as _de:
            log.debug(f"[DNA] score error [{symbol}]: {_de}")

        # ── Debate Council (paper=live parity) ────────────────────────────────
        _debate_size_mult = 1.0
        try:
            from meta_ai.debate_council import get_debate_council
            import datetime as _dt
            _heat = (self._risk.get_portfolio_heat()
                     if hasattr(self._risk, "get_portfolio_heat") else 0.0)
            _verdict = get_debate_council().debate(
                signal_confidence = confidence,
                dna_score         = _dna_score,
                strategy          = strategy,
                regime            = agg.regime,
                capital_heat      = float(_heat),
                n_open_trades     = len(self._open_trades),
                hour              = _dt.datetime.utcnow().hour,
            )
            if _verdict.decision == "REJECT":
                log.info(f"[Debate] {symbol} REJECTED — {_verdict.reasoning}")
                self._gate_reject("debate_council"); return
            _debate_size_mult = _verdict.size_multiplier
        except Exception as _dbe:
            log.debug(f"[Debate] error [{symbol}]: {_dbe}")

        # ── Direction Bias Learner — active only at 1000+ trades (half-weight) ──
        if _trio_active_live:
            try:
                from ml.direction_bias_learner import get_direction_bias
                _dbr = get_direction_bias().score(
                    symbol=symbol, strategy=strategy,
                    regime=agg.regime, direction=direction)
                _dir_bias_size_mult = _hw(_dbr.get("size_mult", 1.0))
                _db_adj = _dbr.get("confidence_adj", 0.0) * 0.5
                if _db_adj:
                    confidence = max(0.0, confidence + _db_adj)
                if _dbr.get("action") == "block":
                    log.info(f"[DirBias] {symbol} block (half-wt) — {_dbr.get('reasoning','')}")
                    self._gate_reject("direction_bias"); return
                log.debug(f"[DirBias] {symbol} ×{_dir_bias_size_mult:.2f} (half-wt)")
            except Exception as _dbe:
                log.debug(f"[DirBias] error [{symbol}]: {_dbe}")

        # Online Direction Learner — shadow phase until 200 trades, then weighted
        try:
            from ml.online_direction_learner import get_direction_learner
            _fired = getattr(agg, "strategies_fired", []) or []
            _odl_lv = {s: 1.0 for s in _fired} if direction == 1 else {}
            _odl_sv = {s: 1.0 for s in _fired} if direction == -1 else {}
            _odl_mkt = {"confidence": float(confidence)}
            _odl_dir, _odl_prob, _odl_wt = get_direction_learner().predict(
                long_votes=_odl_lv, short_votes=_odl_sv,
                signal_scores={}, regime=str(agg.regime or "unknown"), market=_odl_mkt,
            )
            self._odl_cache[symbol] = {
                "long_votes": _odl_lv, "short_votes": _odl_sv,
                "regime": str(agg.regime or "unknown"), "market": _odl_mkt,
                "direction": direction,
            }
            if _odl_wt > 0 and _odl_dir != 0 and _odl_dir != direction:
                _odl_adj = -5.0 * _odl_wt
                confidence = max(0.0, confidence + _odl_adj)
            log.debug(f"[ODL] {symbol} dir={_odl_dir} prob={_odl_prob:.2f} wt={_odl_wt:.2f}")
        except Exception as _odle:
            log.debug(f"[ODL] entry error [{symbol}]: {_odle}")

        # ── Risk check ────────────────────────────────────────────────────────
        allowed, reason = self._risk.can_open_trade(symbol, direction, confidence)
        if not allowed:
            log.debug(f"Risk blocked {symbol}: {reason}")
            self._gate_reject("risk_manager"); return

        # ── AI Civilization veto (live mode opt-in) ──────────────────────────
        # In live, civ veto only fires when the dashboard "Civ-controls-Live"
        # toggle has been enabled (which writes a non-zero veto authority into
        # control_mode.json). When off, get_authority("veto")==0 → hooks skip.
        try:
            from ai_civilization.hooks import pre_trade_risk_check
            _civ_ok, _civ_reason = pre_trade_risk_check({
                "symbol":     symbol,
                "direction":  direction,
                "confidence": confidence,
            })
            if not _civ_ok:
                log.info(f"[civ-veto-LIVE] {symbol} REJECTED — {_civ_reason}")
                self._gate_reject("civ_veto"); return
        except Exception as _ce:
            log.debug(f"[civ-veto-LIVE] error [{symbol}]: {_ce}")

        # ── Civilization Council full deliberation (paper=live parity) ────────
        _civ_council_size_mult_live  = 1.0
        _civ_council_sl_tighten_live = 0.0
        try:
            from ai_civilization.hooks import evaluate_trade_signal as _civ_eval_live
            from datetime import datetime, timezone as _tz_live
            _civ_v = _civ_eval_live(
                signal_confidence = confidence,
                dna_score         = float(_dna_score)
                                    if "_dna_score" in dir() else 50.0,
                strategy          = strategy,
                regime            = agg.regime or "unknown",
                capital_heat      = float(
                    getattr(self._risk, "capital_heat", 0.0) or 0.0),
                n_open_trades     = len(self._open_trades),
                fees_pct          = self._fee_pct,
                hour              = datetime.now(_tz_live.utc).hour,
            )
            if _civ_v:
                if _civ_v.get("decision") == "REJECT":
                    log.info(f"[civ-council-LIVE] {symbol} REJECTED — "
                             f"{_civ_v.get('civ_reasoning','')[:80]}")
                    self._gate_reject("civ_council_reject"); return
                _civ_council_size_mult_live  = float(_civ_v.get("size_multiplier", 1.0))
                _civ_council_sl_tighten_live = float(_civ_v.get("sl_tighten_pct", 0.0))
                if _civ_council_size_mult_live < 1.0:
                    log.debug(
                        f"[civ-council-LIVE] {symbol} "
                        f"size×{_civ_council_size_mult_live:.2f} "
                        f"catastrophe={_civ_v.get('catastrophe_aggregate_risk',0):.2f}")
        except Exception as _cve:
            log.debug(f"[civ-council-LIVE] error [{symbol}]: {_cve}")

        # ── Position sizing ───────────────────────────────────────────────────
        levy_scale = 1.0
        try:
            from analysis.levy_processes import get_levy_model
            levy_result = get_levy_model().analyze(symbol, df)
            levy_scale  = float(levy_result.get("position_scale", 1.0))
        except Exception as _e:
            log.debug(f"[levy_processes] {symbol}: {_e}")

        sizing = self._risk.calculate_position_size(
            symbol=symbol,
            entry_price=entry_price,
            stop_loss=stop_loss,
            confidence=confidence,
            atr=atr,
            levy_scale=levy_scale,
            strategy=strategy,
        )
        if sizing["capital_usdt"] <= 0 or sizing["quantity"] <= 0:
            self._gate_reject("sizing_zero"); return

        # ── Signal Ranker — EV-based size scaling (paper=live parity) ───────────
        _ranker_size_mult = 1.0
        try:
            from trading.signal_ranker import get_signal_ranker
            _ev_result = get_signal_ranker().compute_ev_score(
                confidence      = confidence,
                dna_score       = float(_dna_score),
                symbol          = symbol,
                direction       = direction,
                strategy        = strategy,
                regime          = agg.regime,
                meta_fail_p     = _mfp_result.get("p_failure", 0.0)
                                  if "_mfp_result" in dir() else 0.0,
                dir_bias_ratio  = _bias_result.get("bias_ratio", 1.0)
                                  if "_bias_result" in dir() else 1.0,
            )
            _ranker_size_mult = _ev_result.get("size_mult", 1.0)
            if _ranker_size_mult < 1.0:
                log.debug(f"[SignalRanker] {symbol} EV={_ev_result['ev_score']:.1f} "
                          f"tier={_ev_result.get('tier')} size×{_ranker_size_mult:.2f}")
        except Exception as _sre:
            log.debug(f"[SignalRanker] error [{symbol}]: {_sre}")

        # ── Entry Timing Calibrator (paper=live parity, log-only) ────────────────
        # Live uses MARKET orders so pullback_pct is not applied, but the
        # timing hint (avg_bar_of_mfe) is logged for awareness and future use.
        try:
            from trading.entry_timing_calibrator import get_entry_params
            _atr_pct_live = (float(agg.atr) / float(agg.entry_price)
                             if agg.atr and agg.entry_price and agg.entry_price > 0 else 0.0)
            _entry_timing_live = get_entry_params(
                symbol    = symbol,
                strategy  = strategy,
                direction = direction,
                atr_pct   = _atr_pct_live,
            )
            if _entry_timing_live.get("source") != "default":
                log.debug(f"[EntryTiming] {symbol} live hint: "
                          f"{_entry_timing_live.get('reasoning', '')}")
        except Exception as _ete:
            log.debug(f"[EntryTiming] error [{symbol}]: {_ete}")

        # Apply Coroner + WinnerMiner + MetaFail + DNA + Debate + DirBias + Ranker + CivCouncil
        _combined_mult_live = (_strategy_size_mult * _miner_size_mult
                               * _meta_fail_size_mult * _dna_size_mult
                               * _debate_size_mult * _dir_bias_size_mult
                               * _ranker_size_mult * _civ_council_size_mult_live)

        # ── Survival Governor pre-trade check (paper=live parity) ────────────────
        _is_exploration_live = False   # live trades are never exploration
        try:
            from trading.survival_governor import get_survival_governor
            _gov_live   = get_survival_governor()
            _gov_result = _gov_live.check_pre_trade(
                is_exploration = _is_exploration_live,
                n_open_trades  = len(self._open_trades),
                max_trades     = self._top_n_symbols,
            )
            _gov_auth = float(_gov_result.get("authority_mult", 1.0))
            if _gov_auth < 1.0:
                _combined_mult_live *= _gov_auth
                log.debug(f"[SurvivalGov] {symbol} live authority×{_gov_auth:.2f} — "
                          f"{_gov_result.get('reasoning', '')}")
            _gov_live.record_engine_influence("DirBias",  _dir_bias_size_mult < 1.0)
            _gov_live.record_engine_influence("MetaFail", _meta_fail_size_mult < 1.0)
            _gov_live.record_engine_influence("TradeDNA", _dna_size_mult < 1.0)
            _gov_live.record_engine_influence("Debate",   _debate_size_mult < 1.0)
        except Exception as _ge:
            log.debug(f"[SurvivalGov] error [{symbol}]: {_ge}")

        if _combined_mult_live < 1.0:
            sizing = dict(sizing)
            sizing["capital_usdt"] = max(10.0,
                sizing["capital_usdt"] * _combined_mult_live)

        # ── AI Civilization sizing override (live opt-in) ────────────────────
        try:
            from ai_civilization.hooks import adjust_sizing as _civ_size
            _civ_cap = float(_civ_size(sizing["capital_usdt"], {
                "symbol":     symbol,
                "direction":  direction,
                "confidence": confidence,
            }))
            if abs(_civ_cap - sizing["capital_usdt"]) > 0.01:
                log.info(f"[civ-size-LIVE] {symbol} ${sizing['capital_usdt']:.1f} → "
                          f"${_civ_cap:.1f}")
                sizing = dict(sizing)
                sizing["capital_usdt"] = max(0.0, _civ_cap)
                if sizing["capital_usdt"] <= 0:
                    return
        except Exception as _ce:
            log.debug(f"[civ-size-LIVE] error [{symbol}]: {_ce}")
            log.debug(f"[Sizing] {symbol} ×{_combined_mult_live:.2f} (live)")

        # Advanced risk manager: apply CVaR drawdown + stress constraints
        try:
            from portfolio.advanced_risk import get_advanced_risk_manager
            _adv = get_advanced_risk_manager()
            _sym_vol = (atr / entry_price) if entry_price > 0 else 0.02
            _adv_size = _adv.compute_position_size(
                symbol, self._initial_capital,   # use initial, not depleted balance
                symbol_vol=_sym_vol,
                base_size_usdt=sizing["capital_usdt"],
            )
            sizing["capital_usdt"] = _adv_size["capital_usdt"]
            if sizing["capital_usdt"] <= 0:
                return
        except Exception as _e:
            log.warning(f"[advanced_risk] compute_position_size failed [{symbol}]: {_e}")

        # ── Pyramid detection (live): profit-funded add-on ────────────────────
        with self._lock:
            _existing_same_live = sum(
                1 for t in self._open_trades.values()
                if t.symbol == symbol
            )
        if _existing_same_live >= 1:
            _pyramid_scale = 0.40
            _addon_cost = sizing["capital_usdt"] * _pyramid_scale
            with self._lock:
                _existing_pnl_live = sum(
                    float(getattr(t, "unrealized_pnl", 0) or 0)
                    for t in self._open_trades.values()
                    if t.symbol == symbol
                )
            sizing = dict(sizing)
            if _existing_pnl_live >= _addon_cost:
                sizing["capital_usdt"] = max(5.0, _addon_cost)
                log.info(f"[PYRAMID-LIVE] {symbol} profit-funded add-on "
                         f"(pnl=${_existing_pnl_live:.2f} covers ${_addon_cost:.2f})")
            else:
                sizing["capital_usdt"] = max(5.0, _addon_cost)
                log.info(f"[PYRAMID-LIVE] {symbol} 2nd position ×{_pyramid_scale:.0%} "
                         f"→ ${sizing['capital_usdt']:.1f}")

        capital_usdt = sizing["capital_usdt"]
        quantity     = sizing["quantity"]
        leverage     = sizing["leverage"]

        # ── Open real order ────────────────────────────────────────────────────
        self._open_live_trade(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            quantity=quantity,
            capital_usdt=capital_usdt,
            leverage=leverage,
            stop_loss=stop_loss,
            take_profit=take_profit,
            strategy=strategy,
            confidence=confidence,
            df=df,
            sym_score=sym_score,
            feat_vec=feat_vec,
        )

    def _open_live_trade(
        self,
        symbol: str,
        direction: int,
        entry_price: float,
        quantity: float,
        capital_usdt: float,
        leverage: int,
        stop_loss: float,
        take_profit: float,
        strategy: str,
        confidence: float,
        df,
        sym_score,
        feat_vec=None,
    ) -> None:
        try:
            # Set leverage on Binance
            try:
                set_leverage(symbol, leverage)
                set_margin_type(symbol, "CROSSED")
            except Exception as e:
                log.warning(f"Leverage/margin set failed for {symbol}: {e}")

            # Determine side
            side = "BUY" if direction == 1 else "SELL"

            # Place market order
            order_resp = place_order(
                symbol=symbol,
                side=side,
                order_type="MARKET",
                quantity=quantity,
            )

            if not order_resp or order_resp.get("status") not in ("FILLED", "PARTIALLY_FILLED", "NEW"):
                log.warning(f"Order not filled for {symbol}: {order_resp}")
                return

            # Get actual fill price
            fill_price = float(order_resp.get("avgPrice", entry_price) or entry_price)
            if fill_price == 0:
                fill_price = entry_price
            filled_qty = float(order_resp.get("executedQty", quantity) or quantity)
            binance_order_id = str(order_resp.get("orderId", ""))

            # Apply slippage to fill price
            fill_price *= (1 + direction * self._slippage_pct / 100)

            # Recalculate SL/TP based on actual fill price
            sl_distance = abs(fill_price - stop_loss)
            tp_distance = abs(take_profit - entry_price)
            stop_loss   = fill_price - direction * sl_distance
            take_profit = fill_price + direction * tp_distance
            stop_loss, take_profit = self._risk.validate_sl_tp(
                fill_price, stop_loss, take_profit, direction)

            # ── Civilization Council SL tighten (live parity) ────────────────
            if _civ_council_sl_tighten_live > 0.0:
                _sl_dist = abs(stop_loss - fill_price)
                _tighten = _sl_dist * float(_civ_council_sl_tighten_live)
                stop_loss = (stop_loss + _tighten if direction == 1
                             else stop_loss - _tighten)
                stop_loss, take_profit = self._risk.validate_sl_tp(
                    fill_price, stop_loss, take_profit, direction)

            # ── AI Civilization SL/TP world-model override (live parity) ─────
            try:
                from ai_civilization.hooks import adjust_sl_tp as _civ_sltp_live
                _civ_sl, _civ_tp = _civ_sltp_live(stop_loss, take_profit, {
                    "symbol":     symbol,
                    "direction":  direction,
                    "confidence": confidence,
                })
                if abs(_civ_sl - stop_loss) > 1e-9 or abs(_civ_tp - take_profit) > 1e-9:
                    log.info(f"[civ-sltp-LIVE] {symbol} SL {stop_loss:.6f}→{_civ_sl:.6f}")
                stop_loss, take_profit = float(_civ_sl), float(_civ_tp)
            except Exception as _ce:
                log.debug(f"[civ-sltp-LIVE] error [{symbol}]: {_ce}")

            # Place stop-loss order
            sl_order_id = None
            try:
                sl_side = "SELL" if direction == 1 else "BUY"
                sl_resp = place_order(
                    symbol=symbol,
                    side=sl_side,
                    order_type="STOP_MARKET",
                    quantity=filled_qty,
                    stop_price=stop_loss,
                    reduce_only=True,
                )
                sl_order_id = str(sl_resp.get("orderId", ""))
            except Exception as e:
                log.warning(f"SL order failed for {symbol}: {e}")

            # Place take-profit order
            tp_order_id = None
            try:
                tp_side = "SELL" if direction == 1 else "BUY"
                tp_resp = place_order(
                    symbol=symbol,
                    side=tp_side,
                    order_type="TAKE_PROFIT_MARKET",
                    quantity=filled_qty,
                    stop_price=take_profit,
                    reduce_only=True,
                )
                tp_order_id = str(tp_resp.get("orderId", ""))
            except Exception as e:
                log.warning(f"TP order failed for {symbol}: {e}")

            # Create trade record
            trade_id = str(uuid.uuid4())

            # Shadow mode: record variant B's decision for this trade
            try:
                from trading.shadow_mode import get_shadow_tracker
                agg_strats = getattr(agg, "strategies_fired", [strategy]) if "agg" in dir() else [strategy]
                get_shadow_tracker().record_signal(
                    trade_id         = trade_id,
                    symbol           = symbol,
                    direction        = direction,
                    confidence       = confidence,
                    regime           = regime if "regime" in dir() else "unknown",
                    strategies_fired = agg_strats,
                    df               = df,
                )
            except Exception as _e:
                log.debug(f"[shadow_mode] record_signal failed [{symbol}]: {_e}")

            # Detect patterns for DB
            patterns = []
            try:
                pats = get_all_patterns(df.tail(30))
                cs = pats.get("candlestick", {})
                chart = pats.get("chart", [])
                harmonic = pats.get("harmonic", [])
                patterns = list(cs.keys()) + [p["name"] for p in chart + harmonic]
            except Exception as _e:
                log.debug(f"[patterns] {symbol}: {_e}")

            regime = "unknown"
            try:
                regime = str(df.iloc[-1].get("regime", "unknown"))
            except Exception:
                pass

            # Save to DB with session tag
            db_id = save_trade(
                trade_id=trade_id,
                symbol=symbol,
                direction=direction,
                entry_price=fill_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                quantity=filled_qty,
                capital_usdt=capital_usdt,
                leverage=leverage,
                strategy=strategy,
                confidence_score=confidence,
                regime=regime,
                patterns_detected=patterns,
                mode="live",
                binance_order_id=binance_order_id,
                session_id=self._session_id,
            )

            lt = LiveTrade(
                trade_id=trade_id,
                symbol=symbol,
                direction=direction,
                entry_price=fill_price,
                quantity=filled_qty,
                capital_usdt=capital_usdt,
                leverage=leverage,
                stop_loss=stop_loss,
                take_profit=take_profit,
                sl_order_id=sl_order_id,
                tp_order_id=tp_order_id,
                strategy=strategy,
                confidence=confidence,
                db_id=db_id,
                highest_price=fill_price,
                lowest_price=fill_price,
                entry_features=feat_vec,
            )
            lt.mfe_tracker = MFEMAETracker(
                trade_id=trade_id,
                symbol=symbol,
                entry_price=fill_price,
                direction=direction,
                leverage=leverage,
            )

            with self._lock:
                self._open_trades[trade_id] = lt

            self._risk.register_open_trade(trade_id, symbol, capital_usdt, direction)

            # Publish TRADE_OPENED so Reflector, AgentRegistry, ShadowTrader receive it
            try:
                from core.event_bus import publish, Events as _Ev
                publish(_Ev.TRADE_OPENED, {
                    "mode": "live", "symbol": symbol,
                    "direction": direction, "entry_price": fill_price,
                    "strategy": strategy, "confidence": confidence,
                    "trade_id": trade_id,
                })
            except Exception as _epe:
                log.debug(f"[live-event] TRADE_OPENED publish failed: {_epe}")

            self._exit.register_trade(
                trade_id=trade_id,
                symbol=symbol,
                entry_price=fill_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                direction=direction,
                leverage=leverage,
                strategy_name=strategy,
                confidence=float(confidence),        # Fix 2-D2: real confidence
                capital_usdt=float(capital_usdt),    # Fix 2-D1/2-D3
                regime=str(regime or ""),
                is_exploration=False,                # live trades are never exploration
                experiment_idea="",
                trade_type="standard",
            )

            fee = capital_usdt * leverage * (self._fee_pct / 100) * 2

            log.info(
                f"LIVE TRADE OPENED | {symbol} {'LONG' if direction==1 else 'SHORT'} | "
                f"fill={fill_price:.4f} qty={filled_qty} lev={leverage}x "
                f"cap=${capital_usdt:.2f} conf={confidence:.1f}% strat={strategy}"
            )
            publish(Events.TRADE_OPENED, {
                "trade_id":    trade_id,
                "symbol":      symbol,
                "direction":   direction,
                "entry_price": fill_price,
                "quantity":    filled_qty,
                "capital":     capital_usdt,
                "leverage":    leverage,
                "strategy":    strategy,
                "confidence":  confidence,
                "mode":        "live",
                "fee":         fee,
            })

        except Exception as e:
            log.error(f"Failed to open live trade for {symbol}: {e}", exc_info=True)

    # ── Bounce-Back recovery handler ──────────────────────────────────────────

    def _on_bounce_back_signal(self, data: dict) -> None:
        """
        Handler for BOUNCE_BACK_SIGNAL — opens a live recovery trade in the
        same direction as the original losing trade. Wired so the four-
        condition recovery signal published by BounceBackIntelligence is
        actually consumed in live mode (previously it was a dead event).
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

            with self._lock:
                same_sym = sum(1 for t in self._open_trades.values()
                                if t.symbol == symbol)
                inherit_lev = 5
                for t in self._open_trades.values():
                    if t.trade_id == orig_id:
                        inherit_lev = int(t.leverage)
                        break
            if same_sym >= 2:
                log.info(f"[BounceBack-Live] {symbol} skipped — 2 positions already")
                return

            leverage = max(1, min(int(self._risk._max_leverage), int(inherit_lev)))
            try:
                qp = get_quantity_precision(symbol)
            except Exception:
                qp = 3
            notional = capital * leverage
            quantity = max(round(notional / entry_price, qp), 10 ** -qp)

            log.info(
                f"[BounceBack-Live] OPENING RECOVERY {symbol} "
                f"{'LONG' if direction == 1 else 'SHORT'} cap=${capital:.1f} "
                f"{leverage}x target={take_profit:.4f} (orig_entry break-even)"
            )
            self._open_live_trade(
                symbol=symbol, direction=direction, entry_price=entry_price,
                quantity=quantity, capital_usdt=capital, leverage=leverage,
                stop_loss=stop_loss, take_profit=take_profit,
                strategy="bounce_back_recovery", confidence=80.0,
                df=None, sym_score=None, feat_vec=None,
            )
        except Exception as _e:
            log.warning(f"[BounceBack-Live] recovery open failed: {_e}")

    # ── Price tick (WebSocket callback) ───────────────────────────────────────

    def _on_price_tick(self, symbol: str, price: float) -> None:
        with self._lock:
            trade_ids = [
                tid for tid, t in self._open_trades.items()
                if t.symbol == symbol
            ]

        for trade_id in trade_ids:
            with self._lock:
                trade = self._open_trades.get(trade_id)
            if trade is None:
                continue

            # Update MFE/MAE
            if trade.mfe_tracker:
                trade.mfe_tracker.update(price)

            if price > trade.highest_price:
                trade.highest_price = price
            if price < trade.lowest_price:
                trade.lowest_price = price

            unrealized_pnl = (price - trade.entry_price) * trade.quantity * trade.direction
            self._risk.update_trade_pnl(trade_id, unrealized_pnl)

            # Update peak P&L — running max profit / worst loss in USDT (in-memory only)
            if unrealized_pnl > trade.peak_profit_usdt:
                trade.peak_profit_usdt = unrealized_pnl
            if unrealized_pnl < trade.peak_loss_usdt:
                trade.peak_loss_usdt = unrealized_pnl

            # Check exit via ExitEngine (same interface as paper_trader)
            exit_reason = self._exit.on_price_update(trade_id, price)
            if exit_reason:
                self._close_live_trade(trade_id, price, exit_reason)

    # ── Monitor loop (polls Binance for order fills as backup) ────────────────

    def _monitor_loop(self) -> None:
        while self._running:
            try:
                self._check_filled_sl_tp_orders()
                time.sleep(30)
            except Exception as e:
                log.error(f"Monitor loop error: {e}")
                time.sleep(15)

    def _check_filled_sl_tp_orders(self) -> None:
        """
        Poll Binance for position status.
        If a position has been closed on exchange (SL/TP filled externally),
        detect it and update our records.
        """
        with self._lock:
            trade_snapshot = {
                tid: (t.symbol, t.sl_order_id, t.tp_order_id, t.entry_price,
                      t.quantity, t.direction, t.capital_usdt)
                for tid, t in self._open_trades.items()
            }

        if not trade_snapshot:
            return

        try:
            positions = {
                p["symbol"]: p for p in get_position_info()
            }
        except Exception as e:
            log.debug(f"Position info fetch failed: {e}")
            return

        for trade_id, (symbol, sl_oid, tp_oid, entry, qty, direction, capital) in trade_snapshot.items():
            pos = positions.get(symbol)
            if pos is None:
                # Position gone from exchange — was closed externally
                log.info(f"Position {symbol} closed externally (SL/TP filled) — recording close")
                exit_price = self._ws.get_price(symbol) or entry
                self._close_live_trade(trade_id, exit_price, "sl_tp_filled_externally")
                continue

            pos_amt = abs(float(pos.get("positionAmt", 0)))
            if pos_amt < qty * 0.01:
                # Position essentially closed
                exit_price = float(pos.get("markPrice", entry))
                self._close_live_trade(trade_id, exit_price, "sl_tp_filled")

    # ── Close trade ────────────────────────────────────────────────────────────

    def _close_live_trade(self, trade_id: str, exit_price: float, reason: str) -> None:
        with self._lock:
            trade = self._open_trades.pop(trade_id, None)
        if trade is None:
            return

        # Cancel remaining SL/TP orders
        for oid in [trade.sl_order_id, trade.tp_order_id]:
            if oid:
                try:
                    cancel_order(trade.symbol, oid)
                except Exception:
                    pass

        # Place closing market order (only if position still open on exchange)
        actual_exit = exit_price
        try:
            close_side = "SELL" if trade.direction == 1 else "BUY"
            close_resp = place_order(
                symbol=trade.symbol,
                side=close_side,
                order_type="MARKET",
                quantity=trade.quantity,
                reduce_only=True,
            )
            if close_resp and close_resp.get("avgPrice"):
                actual_exit = float(close_resp.get("avgPrice", exit_price))
        except Exception as e:
            log.warning(f"Close order failed for {trade.trade_id} — position may already be closed: {e}")

        # Apply exit slippage
        actual_exit *= (1 - trade.direction * self._slippage_pct / 100)

        # ── Accurate 3-part fee calculation (mirrors paper_trader exactly) ────
        notional    = trade.capital_usdt * trade.leverage
        entry_fee   = notional * (self._fee_pct / 100)   # already charged at open, stored here
        exit_fee    = notional * (self._fee_pct / 100)   # taker fee on close

        funding_fee = 0.0
        try:
            from datetime import timezone as _tz
            opened = (datetime.fromisoformat(trade.opened_at)
                      if isinstance(trade.opened_at, str) else trade.opened_at)
            if hasattr(opened, "tzinfo") and opened.tzinfo is None:
                opened = opened.replace(tzinfo=_tz.utc)
            dur_hours   = (datetime.now(_tz.utc) - opened).total_seconds() / 3600
            fund_periods = int(dur_hours / 8)
            if fund_periods > 0:
                funding_fee = notional * 0.0001 * fund_periods
        except Exception as _e:
            log.debug(f"[funding_fee] {symbol}: {_e}")

        gross_pnl = (actual_exit - trade.entry_price) * trade.quantity * trade.direction
        net_pnl   = gross_pnl - exit_fee - funding_fee   # entry_fee charged at open already
        pnl_pct   = (net_pnl / trade.capital_usdt) * 100 if trade.capital_usdt > 0 else 0

        # MFE/MAE — same order as paper_trader: on_trade_closed FIRST, then deregister
        self._exit.on_trade_closed(trade_id, actual_exit, reason)
        mfe_data  = self._exit.deregister_trade(trade_id)
        mfe_ratio = float(mfe_data.get("max_favorable_excursion", 0)) if mfe_data else 0.0
        mae_ratio = float(mfe_data.get("max_adverse_excursion",   0)) if mfe_data else 0.0

        # Write final peak P&L to DB before closing — uses MAX/MIN SQL for accuracy
        update_peak_pnl(trade_id, trade.peak_profit_usdt, trade.peak_loss_usdt)

        # Arc incomplete when exploration trade cut short by emergency_stop.
        _arc_incomplete = (
            getattr(trade, "trade_type", "standard") == "exploration"
            and reason == "emergency_stop"
        )
        # Close in DB with full fee breakdown
        close_trade(
            trade_id         = trade_id,
            exit_price       = actual_exit,
            exit_reason      = reason,
            pnl_usdt         = net_pnl,
            pnl_pct          = pnl_pct,
            mfe_ratio        = mfe_ratio,
            mae_ratio        = mae_ratio,
            mode             = "live",
            arc_incomplete   = _arc_incomplete,
            entry_fee_usdt   = round(entry_fee,   4),
            exit_fee_usdt    = round(exit_fee,    4),
            funding_fee_usdt = round(funding_fee, 4),
        )
        # Persist exit-side intelligence tag — parity with paper_trader
        try:
            from database.db_manager import append_contributing_intel as _aci
            _aci(trade_id, [f"exit:{reason}"])
        except Exception as _ie:
            log.debug(f"[intel-log-LIVE] persist failed: {_ie}")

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

        # Strategy Coroner — update rolling window
        try:
            from strategies.strategy_coroner import get_strategy_coroner
            get_strategy_coroner().record_outcome(trade.strategy, net_pnl > 0, pnl_pct)
        except Exception as _cne:
            log.debug(f"[Coroner] record_outcome failed: {_cne}")

        # Meta-Failure Predictor — feed outcome into per-strategy trend windows
        try:
            from ml.meta_failure_predictor import get_meta_failure_predictor
            get_meta_failure_predictor().record_outcome(
                strategy   = trade.strategy,
                won        = net_pnl > 0,
                pnl_pct    = pnl_pct,
                mfe        = float(getattr(trade, "peak_profit_usdt", 0) or 0),
                mae        = float(getattr(trade, "peak_loss_usdt",   0) or 0),
                regime     = "unknown",
                confidence = float(getattr(trade, "confidence", 60.0) or 60.0),
            )
        except Exception as _mfpe:
            log.debug(f"[MetaFail] record_outcome failed: {_mfpe}")

        # Debate Council — update reputation
        try:
            from meta_ai.debate_council import get_debate_council
            get_debate_council().record_outcome(trade_id, net_pnl > 0)
        except Exception as _dce:
            log.debug(f"[Debate] record_outcome failed: {_dce}")

        # Shadow mode: record outcome
        try:
            from trading.shadow_mode import get_shadow_tracker
            get_shadow_tracker().record_outcome(trade_id, net_pnl > 0, pnl_pct)
        except Exception as _e:
            log.debug(f"[shadow_mode] record_outcome failed [{trade.symbol}]: {_e}")

        # Online Direction Learner — train on this trade outcome
        try:
            from ml.online_direction_learner import get_direction_learner
            _odl_entry = self._odl_cache.pop(trade.symbol, None)
            _odl_lv  = _odl_entry["long_votes"]  if _odl_entry else {}
            _odl_sv  = _odl_entry["short_votes"]  if _odl_entry else {}
            _odl_reg = _odl_entry["regime"]        if _odl_entry else str(getattr(trade, "regime", "unknown") or "unknown")
            _odl_mkt = _odl_entry["market"]        if _odl_entry else {"confidence": float(getattr(trade, "confidence", 60.0) or 60.0)}
            get_direction_learner().update(
                long_votes=_odl_lv, short_votes=_odl_sv,
                signal_scores={}, regime=_odl_reg, market=_odl_mkt,
                actual_direction=trade.direction, won=net_pnl > 0,
            )
        except Exception as _odl_e:
            log.debug(f"[ODL] live update failed [{trade.symbol}]: {_odl_e}")

        # Inversion check — are rejected trades outperforming accepted trades?
        try:
            from trading.rejection_tracker import get_rejection_tracker
            from database.db_manager import get_closed_trades
            _recent = get_closed_trades(mode="live", limit=50)
            _acc_pnls = [float(t.get("pnl_pct", 0.0)) for t in _recent
                         if t.get("pnl_pct") is not None]
            if _acc_pnls:
                get_rejection_tracker().check_inversion(_acc_pnls)
        except Exception as _ie:
            log.debug(f"[inversion_check] live failed: {_ie}")

        # Risk manager deregister
        self._risk.deregister_trade(trade_id, net_pnl)

        # Update capital — set risk manager to total portfolio value
        # (liquid cash + capital still locked in remaining open trades)
        self._capital += net_pnl
        with self._lock:
            _remaining_locked = sum(
                t.capital_usdt for t in self._open_trades.values()
                if hasattr(t, "capital_usdt")
            )
        self._risk.set_capital(self._capital + _remaining_locked)

        # Update portfolio DD tracker
        try:
            from portfolio.advanced_risk import get_advanced_risk_manager
            get_advanced_risk_manager().update(self._capital)
        except Exception as _e:
            log.debug(f"[advanced_risk] update failed: {_e}")

        won = net_pnl > 0

        # Feed outcome to ensemble accuracy tracking (same as paper_trader)
        try:
            if self._ensemble is not None:
                pred_dir = 0.5 + (trade.direction * trade.confidence / 200.0)
                actual_dir = 1 if net_pnl > 0 else 0
                for model_key in ("lstm_bilstm", "gru_model", "cnn_bilstm", "tree_ens"):
                    self._ensemble.record_outcome(model_key, pred_dir, actual_dir)
        except Exception as _e:
            log.warning(f"[post-trade] ensemble.record_outcome failed [{trade.symbol}]: {_e}")

        # Update strategy performance (corrected signature: won, pnl_pct, mfe, mae)
        try:
            update_strategy_performance(trade.strategy, won, pnl_pct, mfe_ratio, mae_ratio)
            self._selector.record_trade_outcome([trade.strategy], won, pnl_pct, mfe_ratio, mae_ratio)
            self._scanner.update_symbol_performance(trade.symbol, pnl_pct / 100)
        except Exception as e:
            log.debug(f"Strategy perf update error: {e}")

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

        # Survival Governor — session P&L tracking (live trades never exploration)
        try:
            from trading.survival_governor import get_survival_governor
            get_survival_governor().record_trade(
                is_exploration = False,
                won            = won,
                pnl_usdt       = net_pnl,
            )
        except Exception as _gve:
            log.debug(f"[SurvivalGov] record_trade failed: {_gve}")

        # Signal Ranker — calibrate EV → win correlation
        try:
            from trading.signal_ranker import get_signal_ranker
            _approx_ev = get_signal_ranker().compute_ev_score(
                confidence = float(getattr(trade, "confidence", 60.0) or 60.0),
                symbol     = trade.symbol,
                direction  = getattr(trade, "direction", 0),
                strategy   = getattr(trade, "strategy", ""),
            ).get("ev_score", 50.0)
            get_signal_ranker().record_outcome(_approx_ev, won)
        except Exception as _sre:
            log.debug(f"[SignalRanker] record_outcome failed: {_sre}")

        # Save training record WITH entry feature vector
        try:
            _feats = None
            if trade.entry_features is not None:
                try:
                    _feats = {"vec": trade.entry_features.tolist()}
                except Exception:
                    pass
            save_training_record(
                symbol           = trade.symbol,
                strategy         = trade.strategy,
                entry_price      = trade.entry_price,
                exit_price       = actual_exit,
                direction        = trade.direction,
                pnl_pct          = pnl_pct,
                mfe_ratio        = mfe_ratio,
                mae_ratio        = mae_ratio,
                confidence_score = trade.confidence,
                mode             = "live",
                features         = _feats,
                capital_usdt     = float(getattr(trade, "capital_usdt", 0.0) or 0.0),
                leverage         = int(getattr(trade, "leverage", 1) or 1),
                duration_minutes = int(getattr(trade, "bar_count", 0) or 0),
                trade_type       = "standard",
            )
        except Exception as e:
            log.debug(f"Training record save error: {e}")

        # Record today's daily performance (same as paper_trader)
        try:
            import sqlite3 as _sq3
            from datetime import date as _date
            from database.db_manager import save_daily_performance as _sdp
            _today = _date.today().isoformat()
            with _sq3.connect("storage/trading_bot.db") as _conn:
                _cur = _conn.cursor()
                _cur.execute(
                    "SELECT COUNT(*), COALESCE(SUM(pnl_usdt),0), "
                    "COALESCE(SUM(CASE WHEN pnl_usdt > 0 THEN 1 ELSE 0 END),0) "
                    "FROM trades WHERE status='closed' AND mode='live' "
                    "AND DATE(closed_at)=? AND exit_reason != 'session_restart'",
                    (_today,)
                )
                _row = _cur.fetchone()
            if _row and _row[0] > 0:
                _cap = self._capital if self._capital > 0 else 1000.0
                _sdp(pnl_usdt=float(_row[1]),
                     pnl_pct=float(_row[1]) / _cap * 100,
                     trades=int(_row[0]), wins=int(_row[2]), capital=_cap)
        except Exception as _e:
            log.debug(f"[post-trade] daily_performance save failed: {_e}")

        # Concept drift feedback
        try:
            from ml.concept_drift import get_drift_monitor
            dm = get_drift_monitor()
            dm.record_prediction_outcome(trade.symbol, trade.direction,
                                         1 if net_pnl > 0 else -1)
            if trade.entry_price > 0:
                ret = (actual_exit - trade.entry_price) / trade.entry_price * trade.direction
                dm.record_price_return(trade.symbol, float(ret))
        except Exception as _e:
            log.debug(f"[post-trade] concept_drift.record failed [{trade.symbol}]: {_e}")

        # Dreamer v3 world model recording
        try:
            from ml.models.world_model import get_dreamer_trainer
            dreamer = get_dreamer_trainer()
            trade_state = {
                "pnl_pct":       pnl_pct,
                "mfe_pct":       mfe_ratio * 100,
                "mae_pct":       mae_ratio * 100,
                "bars_held":     trade.bar_count,
                "atr_pct":       0.02,
                "volume_ratio":  1.0,
                "rsi":           50.0,
                "regime_encoded": 0.0,
            }
            action = np.array([0.5, 0.0, 1.0], dtype=np.float32)
            dreamer.record_trade(trade_state, action, pnl_pct, mfe_ratio * 100)
        except Exception as _e:
            log.debug(f"[post-trade] dreamer.record_trade failed [{trade.symbol}]: {_e}")

        # MFE Capture Learner recording
        try:
            from ml.models.mfe_capture_learner import get_mfe_capture_learner
            learner = get_mfe_capture_learner()
            learner._db.record_trade(
                symbol       = trade.symbol,
                strategy     = trade.strategy,
                entry_price  = trade.entry_price,
                exit_price   = actual_exit,
                mfe_pct      = mfe_ratio,
                mae_pct      = mae_ratio,
                exit_pnl_pct = pnl_pct,
                bars_held    = trade.bar_count,
                exit_reason  = reason,
                confidence   = trade.confidence,
                regime       = "unknown",
            )
            n_records = len(learner._db._records)
            if n_records >= learner._min_samples and n_records % 10 == 0:
                threading.Thread(target=learner.train, daemon=True,
                                 name="mfe-retrain-live").start()
        except Exception as _e:
            log.debug(f"[post-trade] mfe_capture_learner.record failed [{trade.symbol}]: {_e}")

        # Counterfactual analysis
        try:
            from ml.causal_inference import get_counterfactual_analyzer
            from data.market_data import get_ohlcv
            cf = get_counterfactual_analyzer()
            df_cf = get_ohlcv(trade.symbol, "15m", limit=25, futures=True)
            if df_cf is not None and len(df_cf) > 3:
                cf.analyze_trade(
                    trade_data={
                        "entry_price": trade.entry_price,
                        "exit_price":  actual_exit,
                        "direction":   trade.direction,
                        "stop_loss":   trade.stop_loss,
                        "take_profit": trade.take_profit,
                        "capital":     trade.capital_usdt,
                        "leverage":    trade.leverage,
                    },
                    price_history=df_cf["close"],
                )
        except Exception as _e:
            log.debug(f"[causal_inference] analyze_trade failed [{trade.symbol}]: {_e}")

        # Meta-AI: propagate outcome to ATC, MAML, Circuit Breaker
        try:
            from meta_ai.controller import get_meta_ai
            get_meta_ai().on_trade_closed(
                trade_id   = trade_id,
                won        = net_pnl > 0,
                pnl_pct    = pnl_pct,
                trade_data = {
                    "symbol":           trade.symbol,
                    "direction":        trade.direction,
                    "pnl_usdt":         net_pnl,
                    "pnl_pct":          pnl_pct,
                    "confidence_score": trade.confidence,
                    "exit_reason":      reason,
                },
            )
        except Exception as _e:
            log.warning(f"[meta_ai] on_trade_closed failed [{trade.symbol}]: {_e}")

        # Publish TRADE_CLOSED so Reflector, AgentRegistry, ShadowTrader receive it
        try:
            from core.event_bus import publish, Events as _Ev
            publish(_Ev.TRADE_CLOSED, {
                "mode":             "live",
                "symbol":           trade.symbol,
                "trade_id":         trade_id,
                "strategy":         trade.strategy,
                "direction":        trade.direction,
                "pnl_usdt":         net_pnl,
                "pnl_pct":          pnl_pct,
                "mfe_ratio":        mfe_ratio,
                "mae_ratio":        mae_ratio,
                "confidence_score": trade.confidence,
                "exit_reason":      reason,
                "won":              net_pnl > 0,
            })
        except Exception as _epe:
            log.debug(f"[live-event] TRADE_CLOSED publish failed: {_epe}")

        # Check leverage unlock every 10 live trades
        try:
            from database.db_manager import get_trade_stats
            stats = get_trade_stats(mode="live")
            if stats["total"] > 0 and stats["total"] % 10 == 0:
                self._risk.check_leverage_unlock(stats["win_rate"], stats["total"])
        except Exception as _e:
            log.debug(f"[leverage_unlock] check failed: {_e}")

        # Update checkpoint capital
        try:
            cp = load_cp()
            cp["capital"]["current"] = self._capital
            cp["trading"]["total_trades"] = cp["trading"].get("total_trades", 0) + 1
            if net_pnl > 0:
                cp["trading"]["winning_trades"] = cp["trading"].get("winning_trades", 0) + 1
            save_cp(cp)
        except Exception as e:
            log.debug(f"Checkpoint update error: {e}")

        log.info(
            f"LIVE TRADE CLOSED | {trade.symbol} {'LONG' if trade.direction==1 else 'SHORT'} | "
            f"exit={actual_exit:.4f} PnL=${net_pnl:.2f} ({pnl_pct:.2f}%) reason={reason}"
        )
        publish(Events.TRADE_CLOSED, {
            "trade_id":    trade_id,
            "symbol":      trade.symbol,
            "direction":   trade.direction,
            "entry_price": trade.entry_price,
            "exit_price":  actual_exit,
            "pnl_usdt":    net_pnl,
            "pnl_pct":     pnl_pct,
            "reason":      reason,
            "strategy":    trade.strategy,
            "mode":        "live",
            "mfe_ratio":   mfe_ratio,
            "mae_ratio":   mae_ratio,
        })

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
        Mirrors paper_trader._check_opportunity_interrupt for paper=live parity.
        Live trades are always standard (real SL/TP on Binance), so in practice
        no exploration trades exist here — but the logic runs for full parity.

        Conditions (ALL required):
          1. Exploration trade open ≥ 15 min
          2. Trade unrealized PnL ≤ 0
          3. Scanner has a new symbol scoring ≥ 75/100  (Fix 3-D1)
          4. New signal expected value > hold EV via RecoveryPredictor  (Fix 3-D2)
        """
        if self._scanner is None:
            return

        with self._lock:
            open_trades = list(self._open_trades.values())

        if not open_trades:
            return

        now = datetime.now(timezone.utc)
        open_symbols = {t.symbol for t in open_trades}

        # Condition 3: Fix 3-D1 — threshold 75 (was 65)
        top_signals = self._scanner.get_top_symbols(15)
        best_new = next(
            (s for s in top_signals
             if s.symbol not in open_symbols and s.total_score >= 75.0),
            None,
        )
        if best_new is None:
            return

        # Condition 4 prep: new signal expected value
        try:
            from database.db_manager import get_strategy_performance
            perfs = get_strategy_performance()
            avg_pnl_pct = (
                float(sum(p.get("avg_pnl", 0) for p in perfs) / len(perfs))
                if perfs else 0.02
            )
        except Exception:
            avg_pnl_pct = 0.02

        candidate = None
        worst_pnl = 0.0

        for trade in open_trades:
            if trade.trade_type != "exploration":
                continue

            try:
                from datetime import timezone as _tz
                opened = (datetime.fromisoformat(trade.opened_at)
                          if isinstance(trade.opened_at, str) else trade.opened_at)
                if hasattr(opened, "tzinfo") and opened.tzinfo is None:
                    opened = opened.replace(tzinfo=_tz.utc)
                age_s = (datetime.now(_tz.utc) - opened).total_seconds()
            except Exception:
                continue

            if age_s < 900:
                continue

            price = self._ws.get_price(trade.symbol) or trade.entry_price
            pnl   = (price - trade.entry_price) * trade.quantity * trade.direction
            if pnl > 0:
                continue

            if candidate is None or pnl < worst_pnl:
                candidate = trade
                worst_pnl = pnl

        if candidate is None:
            return

        # Condition 4: RecoveryPredictor EV comparison (Fix 3-D2)
        hold_prob = 0.35
        exit_stats = self._exit.get_trade_stats(candidate.trade_id)
        if exit_stats is not None:
            rp = getattr(self._exit, "_recovery_pred", None)
            if rp is not None and getattr(rp, "is_trained", False):
                try:
                    price_now = self._ws.get_price(candidate.symbol) or candidate.entry_price
                    pnl_pct   = ((price_now - candidate.entry_price)
                                 / candidate.entry_price * candidate.direction * 100)
                    rec = rp.predict(
                        mae_pct         = float(exit_stats.get("mae_pct", 0)),
                        mfe_pct         = float(exit_stats.get("mfe_pct", 0)),
                        current_pnl_pct = pnl_pct,
                        bars_held       = int(exit_stats.get("bars", 0)),
                        confidence      = float(candidate.confidence),
                        strategy        = candidate.strategy,
                        regime          = "unknown",
                        direction       = candidate.direction,
                    )
                    hold_prob = float(rec.get("recovery_prob", 0.35))
                except Exception as _rp_e:
                    log.debug(f"[opp_interrupt] RecoveryPredictor error: {_rp_e}")

        hold_ev      = hold_prob * abs(worst_pnl)
        new_signal_ev = (best_new.total_score / 100.0) * abs(avg_pnl_pct / 100.0 * candidate.capital_usdt)

        if new_signal_ev <= hold_ev:
            log.debug(
                f"[OPP_INTERRUPT] Skipping: hold_ev=${hold_ev:.2f} "
                f"(prob={hold_prob:.2f}) >= new_ev=${new_signal_ev:.2f}"
            )
            return

        price = self._ws.get_price(candidate.symbol) or candidate.entry_price
        log.info(
            f"[OPP_INTERRUPT] Releasing exploration {candidate.symbol} "
            f"(pnl=${worst_pnl:.2f} hold_ev=${hold_ev:.2f}) → "
            f"{best_new.symbol} (score={best_new.total_score:.1f} "
            f"new_ev=${new_signal_ev:.2f})"
        )
        self._close_live_trade(candidate.trade_id, price, "opportunity_interrupt")

    def _snapshot_loop(self) -> None:
        """Record enriched price snapshots every 60s for ExitPredictor training.
        Mirrors paper_trader._snapshot_loop exactly so live data is training-ready."""
        while self._running:
            time.sleep(60)
            with self._lock:
                trades = list(self._open_trades.values())
            for trade in trades:
                try:
                    price = self._ws.get_price(trade.symbol) or trade.entry_price
                    ret   = (price - trade.entry_price) / trade.entry_price * trade.direction
                    upnl  = trade.capital_usdt * ret * trade.leverage
                    upnl_pct = ret * trade.leverage * 100

                    mfe_pct  = 0.0
                    mae_pct  = 0.0
                    bars_held = 0
                    es = self._exit.get_trade_stats(trade.trade_id)
                    if es:
                        mfe_pct   = float(es.get("mfe_pct",  0))
                        mae_pct   = float(es.get("mae_pct",  0))
                        bars_held = int(es.get("bars",       0))

                    atr_pct = 0.0
                    rsi_14  = 50.0
                    try:
                        df_snap = get_ohlcv(trade.symbol, "15m", limit=20, futures=True)
                        if df_snap is not None and len(df_snap) >= 15:
                            h = df_snap["high"].values
                            l = df_snap["low"].values
                            c = df_snap["close"].values
                            tr = np.maximum(h[1:] - l[1:], np.maximum(
                                np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
                            atr_v   = float(tr[-14:].mean())
                            atr_pct = (atr_v / price * 100) if price > 0 else 0.0
                            deltas  = np.diff(c)
                            gains   = np.where(deltas > 0, deltas, 0.0)
                            losses  = np.where(deltas < 0, -deltas, 0.0)
                            avg_g   = gains[-14:].mean()
                            avg_l   = losses[-14:].mean()
                            rsi_14  = float(100.0 - 100.0 / (1.0 + avg_g / (avg_l + 1e-10)))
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

    def _force_close_trade(self, trade_id: str, reason: str) -> None:
        with self._lock:
            trade = self._open_trades.get(trade_id)
        if not trade:
            return
        price = self._ws.get_price(trade.symbol) or trade.entry_price
        self._close_live_trade(trade_id, price, reason)

    # ── Event handlers ─────────────────────────────────────────────────────────

    def _on_kill_switch(self, data: dict) -> None:
        log.critical(f"Kill switch received in live trader: {data}")
        # Close all positions immediately
        with self._lock:
            trade_ids = list(self._open_trades.keys())
        for tid in trade_ids:
            try:
                self._force_close_trade(tid, reason="kill_switch")
            except Exception as e:
                log.error(f"Kill switch close error {tid}: {e}")

    def _on_mode_change(self, data: dict) -> None:
        new_mode = data.get("mode", "")
        if new_mode == "paper":
            log.info("Mode changed to paper — stopping live trader without closing positions")
            self._running = False
