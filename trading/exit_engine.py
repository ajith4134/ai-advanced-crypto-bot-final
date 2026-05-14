"""
Exit Engine — manages all trade exits with profit tailgating.

Core feature: MFE/MAE-based adaptive exit system.
  - Tracks peak profit (MFE) and max loss (MAE) for every open trade
  - Uses historical MFE/MAE profiles to set dynamic trailing stops
  - Tightens trailing stop as trade approaches historical MFE boundary
  - AI-predicted optimal exit window overrides static TP targets
  - Records all data back to DB for future model training

Exit methods (in priority order):
  1. AI-predicted exit signal (highest priority)
  2. Hard stop-loss hit
  3. Take-profit hit
  4. Trailing stop (MFE-adaptive)
  5. Time-based exit (configurable max hold time)
  6. Regime change exit
  7. Manual/emergency exit
"""
import threading
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path
import json

from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import publish, Events
from ml.models.tailgate_calibrator import get_tailgate_calibrator

log = get_logger("exit_engine")

_MFE_PROFILES_DIR = Path("storage/mfe_mae_profiles")
_MFE_PROFILES_DIR.mkdir(parents=True, exist_ok=True)


class MFEMAETracker:
    """
    Tracks MFE (Max Favorable Excursion) and MAE (Max Adverse Excursion)
    for every open trade in real time. The data is used to:
      1. Tighten trailing stop when close to historical MFE boundary
      2. Train exit AI model on optimal vs actual exit timing
      3. Build per-symbol, per-strategy exit profiles
    """

    def __init__(self, trade_id: str, symbol: str, entry_price: float,
                 direction: int, leverage: int, strategy_name: str = ""):
        self.trade_id      = trade_id
        self.symbol        = symbol
        self.entry_price   = entry_price
        self.direction     = direction
        self.leverage      = leverage
        self.strategy_name = strategy_name

        self.current_mfe       = 0.0   # max profit seen (% unleveraged)
        self.current_mae       = 0.0   # max loss seen   (% unleveraged)
        self.current_mfe_lev   = 0.0   # with leverage
        self.current_mae_lev   = 0.0   # with leverage
        self.peak_price        = entry_price
        self.trough_price      = entry_price
        self.price_at_mfe      = entry_price
        self.price_at_mae      = entry_price
        self.bars_since_open   = 0
        self.bars_at_mfe       = 0
        self.snapshots: List[Dict] = []

    def update(self, current_price: float) -> Dict:
        """
        Update tracker with the current price.
        Returns dict with current MFE, MAE, unrealized PnL.
        """
        self.bars_since_open += 1
        ret = (current_price - self.entry_price) / self.entry_price * self.direction

        if ret > self.current_mfe:
            self.current_mfe   = ret
            self.current_mfe_lev = ret * self.leverage
            self.peak_price    = current_price
            self.price_at_mfe  = current_price
            self.bars_at_mfe   = self.bars_since_open

        if ret < -self.current_mae:
            self.current_mae   = abs(ret)
            self.current_mae_lev = abs(ret) * self.leverage
            self.trough_price  = current_price
            self.price_at_mae  = current_price

        snapshot = {
            "bar":   self.bars_since_open,
            "price": current_price,
            "ret":   ret,
            "mfe":   self.current_mfe,
            "mae":   self.current_mae,
        }
        self.snapshots.append(snapshot)
        if len(self.snapshots) > 1440:  # max 24h of 1-min bars
            self.snapshots.pop(0)

        return {
            "unrealized_pnl_pct": ret * self.leverage * 100,
            "mfe_pct":   self.current_mfe * 100,
            "mae_pct":   self.current_mae * 100,
            "mfe_price": self.price_at_mfe,
            "mae_price": self.price_at_mae,
            "bars":      self.bars_since_open,
        }

    def to_db_dict(self) -> Dict:
        return {
            "max_favorable_excursion": self.current_mfe * 100,
            "max_adverse_excursion":   self.current_mae * 100,
            "mfe_time_minutes":        self.bars_at_mfe,
        }


class MFEProfileLibrary:
    """
    Stores and retrieves historical MFE/MAE profiles per (symbol, strategy).
    Profiles tell the exit engine: "historically, after this setup,
    the trade typically reaches X% MFE before reversing."
    """

    def __init__(self):
        self._profiles: Dict[str, Dict] = {}
        self._load_all()

    def _key(self, symbol: str, strategy: str = "") -> str:
        return f"{symbol}_{strategy}" if strategy else symbol

    def _load_all(self) -> None:
        for f in _MFE_PROFILES_DIR.glob("*.json"):
            try:
                with open(f) as fp:
                    data = json.load(fp)
                    self._profiles[f.stem] = data
            except Exception:
                pass

    def update(self, symbol: str, strategy: str, mfe: float, mae: float,
                exit_reason: str, won: bool,
                direction: int = 0, regime: str = "", bars_at_mfe: int = 0) -> None:
        key  = self._key(symbol, strategy)
        prof = self._profiles.setdefault(key, {
            "symbol": symbol, "strategy": strategy,
            "mfe_samples": [], "mae_samples": [],
            "avg_mfe": 0.0, "avg_mae": 0.0,
            "p75_mfe": 0.0, "p25_mae": 0.0,
            "count": 0,
            "long_mfe_samples": [], "long_mae_samples": [], "long_bar_of_mfe": [],
            "short_mfe_samples": [], "short_mae_samples": [], "short_bar_of_mfe": [],
            "long_count": 0, "short_count": 0,
            "regime_splits": {},
        })

        prof["mfe_samples"].append(mfe)
        prof["mae_samples"].append(mae)
        if len(prof["mfe_samples"]) > 200:
            prof["mfe_samples"].pop(0)
            prof["mae_samples"].pop(0)

        mfe_arr = np.array(prof["mfe_samples"])
        mae_arr = np.array(prof["mae_samples"])
        prof["avg_mfe"]  = float(np.mean(mfe_arr))
        prof["avg_mae"]  = float(np.mean(mae_arr))
        prof["p75_mfe"]  = float(np.percentile(mfe_arr, 75)) if len(mfe_arr) >= 4 else mfe
        prof["p25_mae"]  = float(np.percentile(mae_arr, 25)) if len(mae_arr) >= 4 else mae
        prof["count"]   += 1

        # Direction-split tracking
        if direction == 1:
            prof.setdefault("long_mfe_samples", []).append(mfe)
            prof.setdefault("long_mae_samples", []).append(mae)
            prof.setdefault("long_bar_of_mfe",  []).append(bars_at_mfe)
            prof["long_count"] = prof.get("long_count", 0) + 1
            for lst in ("long_mfe_samples", "long_mae_samples", "long_bar_of_mfe"):
                if len(prof[lst]) > 200:
                    prof[lst].pop(0)
        elif direction == -1:
            prof.setdefault("short_mfe_samples", []).append(mfe)
            prof.setdefault("short_mae_samples", []).append(mae)
            prof.setdefault("short_bar_of_mfe",  []).append(bars_at_mfe)
            prof["short_count"] = prof.get("short_count", 0) + 1
            for lst in ("short_mfe_samples", "short_mae_samples", "short_bar_of_mfe"):
                if len(prof[lst]) > 200:
                    prof[lst].pop(0)

        # Per-regime direction splits (running averages to keep JSON small)
        if regime and direction in (1, -1):
            rsplits = prof.setdefault("regime_splits", {})
            rsplit  = rsplits.setdefault(regime, {
                "long_mfe": 0.0, "long_mae": 0.0, "long_n": 0,
                "short_mfe": 0.0, "short_mae": 0.0, "short_n": 0,
            })
            alpha = 0.15
            if direction == 1:
                n = rsplit["long_n"]
                rsplit["long_mfe"] = mfe if n == 0 else rsplit["long_mfe"] * (1 - alpha) + mfe * alpha
                rsplit["long_mae"] = mae if n == 0 else rsplit["long_mae"] * (1 - alpha) + mae * alpha
                rsplit["long_n"]   = n + 1
            else:
                n = rsplit["short_n"]
                rsplit["short_mfe"] = mfe if n == 0 else rsplit["short_mfe"] * (1 - alpha) + mfe * alpha
                rsplit["short_mae"] = mae if n == 0 else rsplit["short_mae"] * (1 - alpha) + mae * alpha
                rsplit["short_n"]   = n + 1

        try:
            path = _MFE_PROFILES_DIR / f"{key}.json"
            with open(path, "w") as fp:
                json.dump(prof, fp)
        except Exception:
            pass

    def get_expected_mfe(self, symbol: str, strategy: str = "") -> float:
        """Return the 75th-percentile historical MFE for this setup."""
        key  = self._key(symbol, strategy)
        prof = self._profiles.get(key) or self._profiles.get(symbol, {})
        return float(prof.get("p75_mfe", 2.0))  # default 2% if no history

    def get_profile(self, symbol: str, strategy: str = "") -> Dict:
        key = self._key(symbol, strategy)
        return self._profiles.get(key, {})


class ExitEngine:
    """
    Manages dynamic exits for all open trades.
    Runs in a background thread, checking prices every second.
    """

    def __init__(self):
        self._lock          = threading.Lock()
        self._trackers:     Dict[str, MFEMAETracker]    = {}
        self._trailing_stops: Dict[str, float]          = {}  # trade_id → current TSL price
        self._hard_stops:     Dict[str, float]          = {}  # trade_id → hard SL
        self._take_profits:   Dict[str, float]          = {}  # trade_id → TP
        self._entry_prices:   Dict[str, float]          = {}
        self._directions:     Dict[str, int]            = {}
        self._strategies:     Dict[str, str]            = {}  # trade_id → strategy name
        self._symbols:        Dict[str, str]            = {}  # trade_id → symbol
        self._leverages:      Dict[str, int]            = {}
        # Fix 2-D2 + 2-D3: store per-trade confidence and capital for advisor
        self._confidences:    Dict[str, float]          = {}  # trade_id → entry confidence
        self._capitals:       Dict[str, float]          = {}  # trade_id → capital_usdt
        self._regimes:        Dict[str, str]            = {}  # trade_id → regime at entry
        self._is_exploration: Dict[str, bool]           = {}  # trade_id → exploration flag
        self._profitable_bars:Dict[str, int]            = {}  # trade_id → consecutive profitable bars
        self._trade_types:    Dict[str, str]            = {}  # trade_id → "standard"|"exploration"|"recovery"
        self._experiment_ideas: Dict[str, str]          = {}  # trade_id → named exploration idea
        # Per-trade learned tailgate thresholds (from AdaptiveTailgateCalibrator)
        self._learned_act_pct:  Dict[str, float]        = {}  # activation % threshold
        self._learned_act_usdt: Dict[str, float]        = {}  # activation USDT threshold
        self._learned_trail:    Dict[str, float]        = {}  # trail distance %

        # Exploration-trade trailing stop thresholds (much lower than standard)
        # Standard: 2.0% or $5 USDT.  Exploration: 0.5% or $1 USDT.
        # Exploration trades often have small capital ($10-30) and never hit
        # the standard 2%/$5 threshold, so the trailing stop never fires and
        # the trade runs 1500 bars until a large loss accumulates.
        self._expl_activation_pct  = 0.50   # % unleveraged
        self._expl_activation_usdt = 1.00   # USDT absolute
        self._expl_be_lock_bars    = 20     # bars in profit → lock at break-even
        self._profile_lib   = MFEProfileLibrary()
        self._exit_callbacks: Dict[str, callable]       = {}  # trade_id → close_fn
        self._running       = False
        self._thread:       Optional[threading.Thread]  = None

        # ── Conformal Exit Bands ──────────────────────────────────────────────
        # When the AI exit predictor first signals "exit" at bar N, we set a
        # conformal deadline = N + conformal_width. If TP hasn't been hit by
        # that deadline, we force exit (the prediction interval has expired).
        # conformal_width starts at 30 bars; adapts as the ConformalPredictor
        # accumulates calibration data from historical exit timings.
        self._conformal_deadlines: Dict[str, int]  = {}  # trade_id → deadline bar
        self._ai_exit_first_bar:   Dict[str, int]  = {}  # trade_id → bar when AI first signalled
        self._conformal_predictor  = None
        self._conformal_width_default = 30   # bars of grace period after AI exit signal
        try:
            from ml.uncertainty import ConformalPredictor as _CP
            self._conformal_predictor = _CP(score_type="absolute")
        except Exception:
            pass

        # Config
        # Trailing stop recalibrated from trade data (55 closed trades):
        # Old 1.5% activation + 0.8% distance → locked profit = 0.7%.
        # After fees (≈0.16% RT) break-even = 0.86%. Avg MFE = 0.52% so most
        # trades never reached 1.5% — when they did, the 0.8% gap was too tight
        # for volatile markets and exit was a net loss.
        # New 2.0% activation + 1.2% distance → locked profit = 0.8%, real
        # break-even = 0.96%. Only genuine moves trigger it; gap gives breathing room.
        self._trailing_activation_pct  = cfg.get("risk_management.trailing_stop_activation_pct", 2.0)
        # USDT-based activation: $5+ unrealized profit also activates trailing.
        self._trailing_activation_usdt = cfg.get("risk_management.trailing_stop_activation_usdt", 5.0)
        self._trailing_distance_pct    = cfg.get("risk_management.trailing_stop_distance_pct", 1.2)
        self._max_hold_bars            = 300  # default; overridden per trade
        self._trade_max_hold: Dict[str, int] = {}   # trade_id → per-trade max hold

        # RecoveryPredictor — adaptive SL for standard trades, hold guidance for exploration
        self._recovery_pred = None
        try:
            from ml.models.recovery_predictor import get_recovery_predictor
            self._recovery_pred = get_recovery_predictor()
            log.info(f"RecoveryPredictor loaded "
                     f"(trained={self._recovery_pred.is_trained})")
        except Exception as _e:
            log.debug(f"RecoveryPredictor unavailable: {_e}")

        # ── Optimal Stopping (Bellman equation exit) ───────────────────────────
        self._opt_stop = None
        try:
            from ml.models.optimal_stopping import OptimalStoppingExit
            self._opt_stop = OptimalStoppingExit()
            log.info("OptimalStoppingExit loaded → active in exit pipeline")
        except Exception as _e:
            log.debug(f"OptimalStopping unavailable: {_e}")

        # ── Peak Drawdown Advisor — dynamic trailing stop width ───────────────
        self._peak_advisor = None
        try:
            from ml.models.peak_drawdown_advisor import get_peak_drawdown_advisor
            self._peak_advisor = get_peak_drawdown_advisor()
            log.info(
                f"PeakDrawdownAdvisor loaded "
                f"(trained={self._peak_advisor.is_trained}, "
                f"trades={self._peak_advisor._trained_on})"
            )
        except Exception as _e:
            log.debug(f"PeakDrawdownAdvisor unavailable: {_e}")

        # ── Adaptive Tailgate Calibrator ──────────────────────────────────────
        try:
            self._calibrator = get_tailgate_calibrator()
            self._calibrator.bootstrap_from_db()
            log.info("AdaptiveTailgateCalibrator loaded and bootstrapped")
        except Exception as _tc_e:
            self._calibrator = None
            log.debug(f"TailgateCalibrator unavailable: {_tc_e}")

        # ── AI Exit Predictors ─────────────────────────────────────────────────
        self._quantile_exit = None
        self._lstm_exit     = None
        try:
            from ml.models.exit_predictor import QuantileExitPredictor, LSTMExitTrainer
            qep = QuantileExitPredictor()
            if qep.load():
                self._quantile_exit = qep
                log.info("QuantileExitPredictor loaded → active in exit pipeline")
            lep = LSTMExitTrainer()
            if lep.load():
                self._lstm_exit = lep
                log.info("LSTMExitTrainer loaded → active in exit pipeline")
        except Exception as _e:
            log.debug(f"ExitPredictors unavailable: {_e}")

    # ── Control ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(target=self._monitor_loop,
                                          daemon=True, name="exit-engine")
        self._thread.start()
        log.info("Exit engine started")

    def stop(self) -> None:
        self._running = False

    # ── Trade registration ─────────────────────────────────────────────────────

    def register_trade(self, trade_id: str, symbol: str, entry_price: float,
                        stop_loss: float, take_profit: float, direction: int,
                        leverage: int, strategy_name: str = "",
                        close_callback: callable = None,
                        max_hold_bars: int = None,
                        confidence: float = 60.0,    # Fix 2-D2: real confidence per trade
                        capital_usdt: float = 0.0,   # Fix 2-D1/2-D3: capital for USDT estimates
                        regime: str = "",             # regime at entry for direction-bias tracking
                        is_exploration: bool = False, # exploration trades use lower trailing thresholds
                        experiment_idea: str = "",    # named exploration idea (e.g. WYCKOFF_SPRING)
                        trade_type: str = "",         # "standard"|"exploration"|"recovery"
                        ) -> None:
        # Fix 2-D5: for standard trades (no explicit max_hold), use ConfidenceDecayCurve
        # to set a data-driven hold limit. Exploration trades keep their 1500-bar arc.
        resolved_max_hold = max_hold_bars
        if resolved_max_hold is None and self._peak_advisor is not None:
            curve_bars = self._peak_advisor.get_max_hold_bars(confidence)
            if curve_bars is not None:
                resolved_max_hold = curve_bars

        with self._lock:
            self._trackers[trade_id]       = MFEMAETracker(trade_id, symbol, entry_price,
                                                             direction, leverage, strategy_name)
            self._hard_stops[trade_id]     = stop_loss
            self._take_profits[trade_id]   = take_profit
            self._trailing_stops[trade_id] = stop_loss
            self._entry_prices[trade_id]   = entry_price
            self._directions[trade_id]     = direction
            self._strategies[trade_id]     = strategy_name
            self._symbols[trade_id]        = symbol
            self._leverages[trade_id]      = leverage
            self._confidences[trade_id]    = confidence    # Fix 2-D2
            self._capitals[trade_id]       = capital_usdt  # Fix 2-D1/2-D3
            self._regimes[trade_id]        = regime
            self._is_exploration[trade_id] = is_exploration
            self._profitable_bars[trade_id]= 0
            self._trade_max_hold[trade_id] = resolved_max_hold or self._max_hold_bars
            # Resolve trade_type: explicit param > is_exploration flag > "standard"
            _ttype = trade_type or ("exploration" if is_exploration else "standard")
            self._trade_types[trade_id]      = _ttype
            self._experiment_ideas[trade_id] = experiment_idea or ""
            if close_callback:
                self._exit_callbacks[trade_id] = close_callback

        # Query calibrator for per-trade learned thresholds (outside lock — calibrator is thread-safe)
        if self._calibrator is not None:
            try:
                _act_pct, _act_usdt, _trail = self._calibrator.get_activation(
                    strategy     = strategy_name,
                    trade_type   = _ttype,
                    idea         = experiment_idea or "",
                    symbol       = symbol,
                    capital_usdt = capital_usdt,
                    direction    = direction,
                )
                with self._lock:
                    self._learned_act_pct[trade_id]  = _act_pct
                    self._learned_act_usdt[trade_id] = _act_usdt
                    self._learned_trail[trade_id]    = _trail
                log.debug(
                    f"Tailgate [{trade_id}] seg={strategy_name}|{_ttype}|{experiment_idea or 'none'} "
                    f"act={_act_pct:.2f}%/${_act_usdt:.2f} trail={_trail:.2f}%"
                )
            except Exception as _tc_e:
                log.debug(f"TailgateCalibrator.get_activation failed: {_tc_e}")

        # ── Genome Bridge: blend evolved trail_pct with calibrator baseline ──
        # Reads the best active genome for this strategy and blends its
        # evolved trail_pct (40%) with the calibrator's value (60%).
        # No-op when genome has < 8 trades or trust < 0.35 (cold-start safe).
        if strategy_name and not is_exploration:
            try:
                from ai_civilization.evolution.genome_trade_bridge import (
                    get_exit_genes_for_strategy)
                _cal_trail = self._learned_trail.get(
                    trade_id, self._trailing_distance_pct)
                _gene_result = get_exit_genes_for_strategy(
                    strategy_name, _cal_trail)
                if _gene_result["source"] == "genome_blend":
                    with self._lock:
                        self._learned_trail[trade_id] = _gene_result["trail_pct"]
                    log.debug(f"[GenomeBridge-Exit] {trade_id} "
                              f"{_gene_result['reasoning']}")
            except Exception as _gbe:
                log.debug(f"[GenomeBridge-Exit] error [{trade_id}]: {_gbe}")

        log.debug(f"Exit engine: registered {trade_id} ({symbol} {direction:+d} @{entry_price})")

    def deregister_trade(self, trade_id: str) -> Optional[Dict]:
        """Remove trade and return its final MFE/MAE data."""
        with self._lock:
            tracker = self._trackers.pop(trade_id, None)
            self._hard_stops.pop(trade_id, None)
            self._take_profits.pop(trade_id, None)
            self._trailing_stops.pop(trade_id, None)
            self._entry_prices.pop(trade_id, None)
            self._directions.pop(trade_id, None)
            self._strategies.pop(trade_id, None)
            self._symbols.pop(trade_id, None)
            self._leverages.pop(trade_id, None)
            self._confidences.pop(trade_id, None)   # Fix 2-D2
            self._capitals.pop(trade_id, None)       # Fix 2-D1/2-D3
            self._regimes.pop(trade_id, None)
            self._is_exploration.pop(trade_id, None)
            self._profitable_bars.pop(trade_id, None)
            self._trade_types.pop(trade_id, None)
            self._experiment_ideas.pop(trade_id, None)
            self._learned_act_pct.pop(trade_id, None)
            self._learned_act_usdt.pop(trade_id, None)
            self._learned_trail.pop(trade_id, None)
            self._exit_callbacks.pop(trade_id, None)
            self._trade_max_hold.pop(trade_id, None)
            self._conformal_deadlines.pop(trade_id, None)
            self._ai_exit_first_bar.pop(trade_id, None)
        if tracker:
            return tracker.to_db_dict()
        return None

    def update_stop_loss(self, trade_id: str, new_sl: float) -> None:
        """Externally update hard stop (e.g. from dashboard manual control)."""
        with self._lock:
            if trade_id in self._hard_stops:
                self._hard_stops[trade_id] = new_sl
                self._trailing_stops[trade_id] = new_sl

    def update_take_profit(self, trade_id: str, new_tp: float) -> None:
        with self._lock:
            if trade_id in self._take_profits:
                self._take_profits[trade_id] = new_tp

    # ── Price update (called by paper/live engine on each tick) ───────────────

    def on_price_update(self, trade_id: str, current_price: float) -> Optional[str]:
        """
        Process a price update for one trade.
        Returns exit_reason if trade should close, else None.
        """
        with self._lock:
            if trade_id not in self._trackers:
                return None

            tracker    = self._trackers[trade_id]
            direction  = self._directions[trade_id]
            symbol     = self._symbols[trade_id]
            strategy   = self._strategies[trade_id]
            hard_sl    = self._hard_stops[trade_id]
            tp         = self._take_profits[trade_id]
            trail_sl   = self._trailing_stops[trade_id]
            entry      = self._entry_prices[trade_id]

            # Update MFE/MAE tracker
            stats = tracker.update(current_price)
            mfe_pct  = stats["mfe_pct"]
            mae_pct  = stats["mae_pct"]
            bars     = stats["bars"]

        # ── 1. Hard stop-loss + RecoveryPredictor adaptive override ─────────
        sl_triggered = ((direction == 1 and current_price <= hard_sl) or
                        (direction == -1 and current_price >= hard_sl))

        if sl_triggered:
            # Ask RecoveryPredictor: is this worth holding through?
            if self._recovery_pred is not None and self._recovery_pred.is_trained and bars >= 3:
                try:
                    with self._lock:
                        _t2 = self._trackers.get(trade_id)
                    if _t2 is not None:
                        _pnl_pct = ((current_price - entry) / entry * direction * 100)
                        rec = self._recovery_pred.predict(
                            mae_pct         = _t2.current_mae * 100,
                            mfe_pct         = _t2.current_mfe * 100,
                            current_pnl_pct = _pnl_pct,
                            bars_held       = bars,
                            confidence      = 60.0,  # default if not available
                            strategy        = strategy,
                            regime          = "unknown",
                            direction       = direction,
                        )
                        # High recovery probability — widen stop instead of exiting
                        if rec["recovery_prob"] >= 0.65 and bars < 100:
                            widen_pct = 0.005   # widen SL by 0.5%
                            new_sl = (current_price * (1 - widen_pct) if direction == 1
                                      else current_price * (1 + widen_pct))
                            with self._lock:
                                if trade_id in self._hard_stops:
                                    self._hard_stops[trade_id]    = new_sl
                                    self._trailing_stops[trade_id] = new_sl
                            log.debug(
                                f"RecoveryPredictor widened SL for {trade_id} "
                                f"(prob={rec['recovery_prob']:.2f}) → {new_sl:.4f}")
                            return None   # don't exit yet
                except Exception as _re:
                    log.debug(f"RecoveryPredictor SL override error: {_re}")
            return "stop_loss"

        # ── 2. Take-profit ────────────────────────────────────────────────
        if direction == 1 and current_price >= tp:
            return "take_profit"
        if direction == -1 and current_price <= tp:
            return "take_profit"

        # ── 2b. Exit Timing Reversal — loser fingerprint detection ───────────
        # Loser fingerprint: MFE stays near 0 while MAE grows → cut early.
        # Applied at bars 3-12 for standard trades (not exploration).
        # _is_expl is the authoritative flag set at registration time —
        # replaces the old unreliable heuristic (hard_sl < 0.5×entry).
        with self._lock:
            _is_expl = self._is_exploration.get(trade_id, False)
            _profitable_bars_cur = self._profitable_bars.get(trade_id, 0)

        if not _is_expl and 3 <= bars <= 12:
            _ret_pct = (current_price - entry) / entry * direction * 100

            # Classic early-loss cut (bars 3-8, down 0.5%)
            if bars <= 8 and _ret_pct <= -0.5:
                return "early_loss_cut"

            # Extended loser fingerprint (bars 8-12): MFE still zero AND MAE growing
            if bars > 8 and mfe_pct < 0.1 and mae_pct > 0.8:
                return "loser_fingerprint_cut"

        # ── 2c. Exit Timing Reversal — winner momentum extension ─────────────
        # If a winning trade still has strong momentum (not decelerating),
        # defer tightening the trailing stop to let profit run further.
        # Applied BEFORE section 3 to set the extension flag.
        # ── Update profitable-bars counter (for exploration break-even lock) ──
        ret_pct_current = ((current_price - entry) / entry) * direction * 100
        if ret_pct_current > 0:
            _profitable_bars_new = _profitable_bars_cur + 1
        else:
            _profitable_bars_new = 0
        with self._lock:
            if trade_id in self._profitable_bars:
                self._profitable_bars[trade_id] = _profitable_bars_new

        # ── Break-even lock for exploration trades ─────────────────────────────
        # After _expl_be_lock_bars consecutive profitable bars, ratchet the
        # trailing stop to entry price so the trade cannot end at a loss.
        if _is_expl and _profitable_bars_new >= self._expl_be_lock_bars:
            with self._lock:
                current_trail = self._trailing_stops.get(trade_id, hard_sl)
                if direction == 1 and entry > current_trail:
                    self._trailing_stops[trade_id] = entry
                    log.info(f"[ExitEngine] {trade_id} exploration break-even locked "
                             f"@ {entry:.5f} (profit for {_profitable_bars_new} bars)")
                elif direction == -1 and entry < current_trail:
                    self._trailing_stops[trade_id] = entry
                    log.info(f"[ExitEngine] {trade_id} exploration break-even locked "
                             f"@ {entry:.5f} (profit for {_profitable_bars_new} bars)")

        _winner_momentum_strong = False
        if (ret_pct_current > 0 and mfe_pct > 0 and bars >= 5
                and not _is_expl):
            # Momentum still strong if current ret is close to MFE peak
            # (meaning the trade hasn't pulled back significantly)
            _mfe_retention = ret_pct_current / max(mfe_pct, 0.01)
            if _mfe_retention >= 0.80:   # still within 80% of MFE peak
                _winner_momentum_strong = True   # signal to section 3: don't tighten yet

        # ── 3. MFE-adaptive trailing stop ─────────────────────────────────
        ret_pct = ((current_price - entry) / entry) * direction * 100

        # USDT-based activation companion: with leverage, a 1.5% price move
        # corresponds to very different USDT profits. A trade with $20 capital
        # at 10× leverage holding $90 of profit is at 45% leveraged, only 4.5%
        # unleveraged — fine. But a 50× trade with $5 capital holding $90 is
        # 1800% leveraged, 36% unleveraged. The %-only gate is sound for those.
        # The case the user reported is a high-capital low-leverage trade with
        # large USDT profit but small price move — fix that by activating on
        # absolute USDT profit too.
        capital_for_usdt = self._capitals.get(trade_id, 0.0) or 0.0
        leverage_for_usdt = self._leverages.get(trade_id, 1) or 1
        unrealized_pnl_usdt = (capital_for_usdt
                                * ((current_price - entry) / entry)
                                * direction * leverage_for_usdt)

        # ALWAYS check whether price has touched the persisted trailing stop —
        # even when ret_pct has retraced below activation. Once a trailing
        # level has been ratcheted (locking profit), retracing back to that
        # level MUST close the trade. Previously this hit-check was nested
        # inside the activation block, so a trade that locked $30 of profit
        # would not exit when price bounced back below the activation
        # threshold — the lock was just a number on the dashboard with no
        # execution behind it.
        with self._lock:
            _persistent_trail = self._trailing_stops.get(trade_id, hard_sl)
            _persistent_hard  = self._hard_stops.get(trade_id, hard_sl)
        if direction == 1 and _persistent_trail > _persistent_hard \
                and current_price <= _persistent_trail:
            return "trailing_stop"
        if direction == -1 and _persistent_trail < _persistent_hard \
                and current_price >= _persistent_trail:
            return "trailing_stop"

        # Exploration trades use lower activation thresholds because their
        # capital is often $10–30 after size reductions. The standard $5 USDT
        # or 2.0% threshold is never reached, so without this the trailing
        # stop never fires and the trade runs 1500 bars to a large loss.
        # Use per-trade learned thresholds from AdaptiveTailgateCalibrator.
        # Falls back to hardcoded defaults automatically when calibrator has
        # insufficient data for this segment (n < 5).
        with self._lock:
            _act_pct   = self._learned_act_pct.get(
                trade_id,
                self._expl_activation_pct if _is_expl else self._trailing_activation_pct
            )
            _act_usdt  = self._learned_act_usdt.get(
                trade_id,
                self._expl_activation_usdt if _is_expl else self._trailing_activation_usdt
            )
            _trail_base = self._learned_trail.get(
                trade_id, self._trailing_distance_pct
            )

        _trailing_should_run = (
            ret_pct >= _act_pct
            or unrealized_pnl_usdt >= _act_usdt
        )
        if _trailing_should_run:
            trail_dist = _trail_base
            # Safety: if learned trail is wider than 85% of current profit
            # the stop would sit at or below entry — scale it down to lock
            # in at least 45% of current profit (mirrors the old proportional
            # formula but applies universally, not just to exploration trades).
            if trail_dist >= ret_pct * 0.85:
                trail_dist = max(0.05, ret_pct * 0.55)

            # Dynamic trail width: ask PeakDrawdownAdvisor how wide to trail
            # based on how likely a recovery is at this drawdown level.
            # Passes real confidence + USDT estimates (Fix 2-D1, 2-D2, 2-D3).
            # Only run advisor for standard trades (or exploration above the standard threshold).
            # Exploration below the standard threshold already has adaptive trail_dist above.
            if (self._peak_advisor is not None and self._peak_advisor.is_trained
                    and (not _is_expl or ret_pct >= self._trailing_activation_pct)):
                try:
                    conf_val    = self._confidences.get(trade_id, 60.0)
                    capital_val = self._capitals.get(trade_id, 0.0)
                    lev_val     = self._leverages.get(trade_id, 1)
                    strat_val   = strategy

                    # Estimate USDT peaks from % excursions and capital
                    est_peak_profit_usdt = capital_val * (mfe_pct / 100.0) * lev_val
                    est_peak_loss_usdt   = -capital_val * (mae_pct / 100.0) * lev_val

                    trail_dist = self._peak_advisor.recommend_trail_pct(
                        mfe_pct          = mfe_pct,
                        current_pnl_pct  = ret_pct,
                        mae_pct          = mae_pct,
                        bars_held        = bars,
                        confidence       = conf_val,
                        peak_profit_usdt = est_peak_profit_usdt,
                        peak_loss_usdt   = est_peak_loss_usdt,
                        capital_usdt     = capital_val,
                        strategy         = strat_val,
                    )
                except Exception:
                    trail_dist = self._trailing_distance_pct

            # Calculate new trailing stop using advisor-recommended distance
            if direction == 1:
                new_trail = current_price * (1 - trail_dist / 100)
                with self._lock:
                    if trade_id in self._trailing_stops:
                        if new_trail > self._trailing_stops[trade_id]:
                            self._trailing_stops[trade_id] = new_trail
                            trail_sl = new_trail
            else:
                new_trail = current_price * (1 + trail_dist / 100)
                with self._lock:
                    if trade_id in self._trailing_stops:
                        if new_trail < self._trailing_stops[trade_id]:
                            self._trailing_stops[trade_id] = new_trail
                            trail_sl = new_trail

            # MFE boundary tightening: if MFE > 75% of historical expectation,
            # override to half the (already-advised) distance to lock in profit.
            # SKIP tightening if winner momentum is still strong (Exit Timing Reversal):
            # strong momentum means the trade can still run — don't cut it short.
            expected_mfe = self._profile_lib.get_expected_mfe(symbol, strategy)
            if mfe_pct > 0 and expected_mfe > 0 and not _winner_momentum_strong:
                mfe_progress = mfe_pct / expected_mfe  # 0-1+ how far along expected MFE
                if mfe_progress >= 0.75:
                    # At 75%+ of expected MFE → tighten to lock in gains
                    tight_dist = trail_dist * 0.5
                    if direction == 1:
                        tight_trail = current_price * (1 - tight_dist / 100)
                        with self._lock:
                            if trade_id in self._trailing_stops:
                                if tight_trail > self._trailing_stops[trade_id]:
                                    self._trailing_stops[trade_id] = tight_trail
                    else:
                        tight_trail = current_price * (1 + tight_dist / 100)
                        with self._lock:
                            if trade_id in self._trailing_stops:
                                if tight_trail < self._trailing_stops[trade_id]:
                                    self._trailing_stops[trade_id] = tight_trail

            # Check trailing stop hit
            with self._lock:
                trail_sl = self._trailing_stops.get(trade_id, hard_sl)
            if direction == 1 and current_price <= trail_sl:
                return "trailing_stop"
            if direction == -1 and current_price >= trail_sl:
                return "trailing_stop"

        # ── 4. Optimal Stopping (Bellman-equation dynamic programming) ────────
        # Only runs when: in profit AND trade has been open ≥10 bars AND every 5 bars
        # to avoid excessive computation on every tick.
        if (self._opt_stop is not None and bars >= 10 and bars % 5 == 0):
            try:
                # Capture snapshot data inside lock
                with self._lock:
                    tracker_snaps = list(self._trackers[trade_id].snapshots) \
                        if trade_id in self._trackers else []

                if len(tracker_snaps) >= 5:
                    rets = [s["ret"] for s in tracker_snaps[-30:]]
                    vol   = float(np.std(rets))  if len(rets) > 1 else 0.01
                    drift = float(np.mean(rets)) if rets else 0.0
                    actual_pnl_pct = ((current_price - entry) / entry
                                      * direction * 100)
                    _per_trade_max = self._trade_max_hold.get(trade_id, self._max_hold_bars)
                    time_remaining = max(1, _per_trade_max - bars)

                    # OptimalStopping: exit only when in meaningful profit
                    if actual_pnl_pct > 0.3 and self._opt_stop.should_exit_now(
                            actual_pnl_pct, max(vol, 1e-5), drift, time_remaining):
                        log.debug(
                            f"OptimalStop triggered for {trade_id}: "
                            f"pnl={actual_pnl_pct:.2f}% vol={vol:.5f} "
                            f"bars_left={time_remaining}")
                        return "optimal_stop"
            except Exception as _e:
                log.debug(f"OptimalStop error {trade_id}: {_e}")

        # ── 5. AI Exit Predictor (QuantileRegressor + LSTM reversal) ──────────
        # Only runs every 10 bars to keep CPU load minimal.
        if bars >= 5 and bars % 10 == 0:
            # --- QuantileExitPredictor ---
            if self._quantile_exit is not None:
                try:
                    with self._lock:
                        _t = self._trackers.get(trade_id)
                        _hs = self._hard_stops.get(trade_id, 0)
                        _tp_val = self._take_profits.get(trade_id, 0)
                        _exp_mfe = self._profile_lib.get_expected_mfe(
                            symbol, strategy)
                    if _t is not None:
                        _pnl_pct = ((current_price - entry) / entry
                                    * direction * 100)
                        _sl_dist = (abs(current_price - _hs) / current_price * 100
                                    if current_price > 0 and _hs > 0 else 5.0)
                        _tp_dist = (abs(_tp_val - current_price) / current_price * 100
                                    if current_price > 0 and _tp_val > 0 else 5.0)
                        _mfe_prog = (_t.current_mfe * 100 / max(_exp_mfe, 0.01))
                        state = np.array([
                            _t.current_mfe * 100,   # mfe_pct
                            _t.current_mae * 100,   # mae_pct
                            _pnl_pct,               # pnl_pct
                            float(bars),            # bars_held
                            max(0.01, float(np.std([s["ret"] for s in _t.snapshots[-10:]])
                                            if len(_t.snapshots) >= 2 else 0.01)),  # atr_ratio
                            1.0,                    # volume_ratio (not tracked here)
                            50.0,                   # rsi_14 (not tracked here)
                            25.0,                   # adx (not tracked here)
                            float(direction),       # trend_direction
                            _sl_dist,               # sl_distance_pct
                            _tp_dist,               # tp_distance_pct
                            min(2.0, _mfe_prog),    # mfe_progress
                        ], dtype=np.float32)
                        qr_result = self._quantile_exit.predict(state)
                        action = qr_result.get("recommended_action", "hold")
                        rr     = float(qr_result.get("risk_reward_ratio", 1.0))
                        # Exit when predictor says exit AND risk/reward confirms
                        if action == "exit" and rr < 0.8:
                            log.debug(
                                f"QuantileExit triggered {trade_id}: "
                                f"action={action} rr={rr:.2f}")
                            # Record first AI exit signal — set conformal deadline
                            if trade_id not in self._ai_exit_first_bar:
                                self._ai_exit_first_bar[trade_id] = bars
                                _width = self._conformal_width_default
                                # If conformal predictor is calibrated, use its interval
                                if (self._conformal_predictor is not None
                                        and self._conformal_predictor._is_calibrated):
                                    try:
                                        _, hi = self._conformal_predictor.predict_interval(
                                            float(bars), alpha=0.10)   # 90% coverage
                                        _width = max(10, int(hi - bars))
                                    except Exception:
                                        pass
                                self._conformal_deadlines[trade_id] = bars + _width
                                log.debug(f"[ConformalExit] {trade_id}: AI exit at bar {bars}, "
                                          f"deadline bar {bars + _width}")
                            return "ai_exit_predictor"
                except Exception as _e:
                    log.debug(f"QuantileExit error {trade_id}: {_e}")

            # --- LSTMExitPredictor ---
            if self._lstm_exit is not None:
                try:
                    with self._lock:
                        _t2 = self._trackers.get(trade_id)
                    if _t2 is not None and len(_t2.snapshots) >= 10:
                        _snaps = _t2.snapshots[-20:]
                        _rets = [s["ret"] for s in _snaps]
                        _seq = np.array([
                            [s["mfe"],                      # mfe_pct
                             s["mae"],                      # mae_pct
                             (_rets[i] - _rets[i-1] if i > 0 else 0.0),  # price_velocity
                             max(1e-5, float(np.std(_rets[max(0, i-5):i+1])
                                             if i >= 1 else 1e-5)),       # atr_ratio
                             float(s["bar"]),               # bars_held
                             s["ret"],                      # pnl_pct
                             1.0,                           # volume_ratio
                             50.0,                          # rsi_14
                             ]
                            for i, s in enumerate(_snaps)
                        ], dtype=np.float32)
                        lstm_result = self._lstm_exit.predict_single(_seq)
                        rev_prob = float(lstm_result.get("reversal_prob", 0))
                        tighten  = lstm_result.get("tighten_signal", False)
                        if rev_prob > 0.72:
                            log.debug(
                                f"LSTMExit triggered {trade_id}: "
                                f"reversal_prob={rev_prob:.2f}")
                            return "ai_lstm_exit"
                        elif tighten:
                            # Don't exit, but tighten the trailing stop
                            with self._lock:
                                if trade_id in self._trailing_stops and current_price > 0:
                                    current_ts = self._trailing_stops[trade_id]
                                    if direction == 1:
                                        tighter = current_price * (1 - 0.003)
                                        if tighter > current_ts:
                                            self._trailing_stops[trade_id] = tighter
                                    else:
                                        tighter = current_price * (1 + 0.003)
                                        if tighter < current_ts:
                                            self._trailing_stops[trade_id] = tighter
                except Exception as _e:
                    log.debug(f"LSTMExit error {trade_id}: {_e}")

        # ── 5b. Conformal Exit Deadline ────────────────────────────────────────
        # When the AI exit predictor first signals "exit" at bar N, set a
        # deadline = N + conformal_width. If TP hasn't been hit by the deadline,
        # exit regardless — the prediction interval has expired.
        #
        # This prevents the AI predictor from signalling "exit" at bar 50 and
        # then the trade drifting to bar 200 with no resolution.
        if trade_id in self._ai_exit_first_bar:
            _deadline = self._conformal_deadlines.get(trade_id, 0)
            if bars >= _deadline:
                # Check TP hasn't been hit (if so we'd have already exited)
                with self._lock:
                    _tp_check = self._take_profits.get(trade_id, 0)
                _pnl_now = (current_price - entry) / entry * direction * 100
                if _pnl_now < 0.5:   # not close to TP — deadline applies
                    log.debug(f"[ConformalExit] {trade_id}: deadline bar {_deadline} "
                              f"reached at bar {bars} — forcing exit")
                    return "conformal_exit_deadline"

        # ── 5c. Momentum Decay Exit ─────────────────────────────────────────────
        # Recovers -$912 from 362 time_exit losses. When a trade's entry momentum
        # has decayed and the position is negative, exit before the timer fires.
        # Only applies to standard trades (not exploration), after bar 25.
        _max_hold = self._trade_max_hold.get(trade_id, self._max_hold_bars)
        if not _is_exploration and bars >= 25 and bars >= _max_hold * 0.4:
            with self._lock:
                _snaps = list(self._trackers[trade_id].snapshots) if trade_id in self._trackers else []
            if len(_snaps) >= 10:
                _ret_now = ((current_price - entry) / entry) * direction * 100
                if _ret_now < -0.25:  # only trigger when negative
                    _recent_v = [_snaps[i]["ret"] - _snaps[i-1]["ret"]
                                 for i in range(max(1, len(_snaps)-5), len(_snaps))]
                    _early_v  = [_snaps[i]["ret"] - _snaps[i-1]["ret"]
                                 for i in range(1, min(6, len(_snaps)))]
                    _recent_vel = float(np.mean(_recent_v)) if _recent_v else 0.0
                    _early_vel  = float(np.mean(_early_v))  if _early_v  else 0.0
                    # Momentum decayed: initially positive velocity, now negative
                    if _early_vel > 0.0001 and _recent_vel < -abs(_early_vel) * 0.5:
                        return "momentum_decay_exit"
                    # Also trigger if MFE has never moved and we're past 60% of hold time
                    if mfe_pct < 0.05 and bars >= _max_hold * 0.6 and _ret_now < -0.15:
                        return "momentum_decay_exit"

        # ── 6. Time-based exit (per-trade limit — exploration trades hold 5× longer) ──
        if bars >= _max_hold:
            return "time_exit"

        # ── 7. AI Civilization should_exit (every 10 bars, low-cost check) ────
        # Civ consults its world-model awareness; if state is "abstain" mid-trade
        # (e.g. regime flipped to high-uncertainty), it recommends exit.
        # Returns None → defer to bot logic (already resolved above).
        if bars > 0 and bars % 10 == 0:
            try:
                from ai_civilization.hooks import should_exit as _civ_exit
                _civ_decision = _civ_exit(
                    {"trade_id": trade_id, "symbol": symbol,
                     "strategy": strategy, "direction": direction,
                     "bars_held": bars, "mfe_pct": mfe_pct, "mae_pct": mae_pct},
                    None,
                )
                if _civ_decision is True:
                    log.debug(f"civ_exit triggered for {trade_id}")
                    return "civ_exit"
            except Exception as _ce:
                log.debug(f"civ_exit error {trade_id}: {_ce}")

        return None

    def on_trade_closed(self, trade_id: str, exit_price: float,
                         exit_reason: str) -> None:
        """Record the closed trade outcome to MFE profile library and tailgate calibrator."""
        tracker = None
        with self._lock:
            tracker  = self._trackers.get(trade_id)
            symbol   = self._symbols.get(trade_id, "")
            strategy = self._strategies.get(trade_id, "")
            regime   = self._regimes.get(trade_id, "")
            ttype    = self._trade_types.get(trade_id, "standard")
            idea     = self._experiment_ideas.get(trade_id, "")
            capital  = self._capitals.get(trade_id, 0.0)
            direction = self._directions.get(trade_id, 0)

        if tracker and symbol:
            pnl_pct = ((exit_price - tracker.entry_price)
                       / tracker.entry_price * tracker.direction * 100)
            won = pnl_pct > 0
            mfe_pct = tracker.current_mfe * 100
            mae_pct = tracker.current_mae * 100

            self._profile_lib.update(
                symbol, strategy,
                mfe_pct, mae_pct,
                exit_reason, won,
                direction=tracker.direction,
                regime=regime,
                bars_at_mfe=tracker.bars_at_mfe,
            )

            # Feed calibrator — uses real pnl_pct as pnl_at_exit for drawback calc
            if self._calibrator is not None:
                try:
                    # peak_profit_usdt tracked by paper/live_trader; use MFE estimate here
                    _est_peak_usdt = capital * (mfe_pct / 100.0) * self._leverages.get(trade_id, 1)
                    _pnl_usdt      = capital * (pnl_pct  / 100.0) * self._leverages.get(trade_id, 1)
                    self._calibrator.record_closed_trade(
                        strategy          = strategy,
                        trade_type        = ttype,
                        idea              = idea,
                        symbol            = symbol,
                        mfe_pct           = mfe_pct,
                        mae_pct           = mae_pct,
                        capital_usdt      = capital,
                        pnl_usdt          = _pnl_usdt,
                        peak_profit_usdt  = _est_peak_usdt,
                        exit_reason       = exit_reason,
                        direction         = direction,
                        mfe_at_exit_pct   = mfe_pct,
                        pnl_at_exit_pct   = pnl_pct,
                    )
                except Exception as _tc_e:
                    log.debug(f"TailgateCalibrator record failed: {_tc_e}")

    def get_trade_stats(self, trade_id: str) -> Optional[Dict]:
        """Get current MFE/MAE stats for an open trade."""
        with self._lock:
            tracker = self._trackers.get(trade_id)
            if not tracker:
                return None
            return {
                "mfe_pct":     tracker.current_mfe * 100,
                "mae_pct":     tracker.current_mae * 100,
                "bars":        tracker.bars_since_open,
                "trailing_sl": self._trailing_stops.get(trade_id, 0),
                "hard_sl":     self._hard_stops.get(trade_id, 0),
                "take_profit": self._take_profits.get(trade_id, 0),
            }

    def get_all_trade_stats(self) -> Dict[str, Dict]:
        with self._lock:
            return {
                tid: {
                    "mfe_pct":     t.current_mfe * 100,
                    "mae_pct":     t.current_mae * 100,
                    "bars":        t.bars_since_open,
                    "trailing_sl": self._trailing_stops.get(tid, 0),
                    "symbol":      self._symbols.get(tid, ""),
                }
                for tid, t in self._trackers.items()
            }

    def _monitor_loop(self) -> None:
        """Background loop — not used directly; price updates come from trade engines."""
        while self._running:
            time.sleep(1)
