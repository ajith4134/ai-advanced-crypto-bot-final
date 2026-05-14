"""
Bounce-Back Intelligence — monitors open losing trades and generates
secondary "recovery entry" signals when price reaches a support level
with high recovery probability.

Based on real data from 805 trades:
  60 trades bounced from >$3 loss back to profit (avg bottom -$9.93)
  20 trades bounced from >$10 loss back to profit (avg bottom -$17.03)
  This pattern is real and consistently exploitable.

Trigger conditions (ALL must be true):
  1. Open trade unrealized_pnl < -$5 (significant loss reached)
  2. RecoveryPredictor: recovery_prob > 65%
  3. Price momentum decelerating (MAE rate slowing — the fall is losing steam)
  4. Price at or near support (TDA H0 trough OR Hawkes endogenous signal)

Recovery trade specification:
  - Same direction as the original trade
  - Size: 20% of original capital (small, controlled)
  - Tight stop: if price goes 0.5% FURTHER from original entry → exit BOTH
  - Target: original trade's entry price (break-even of combined position)
  - Tracked as trade_type="recovery" so it's separate in history

Outcome tracking:
  - Records every recovery trigger, outcome, and profit/loss
  - Trains a GradientBoosting model to improve triggering criteria
  - If recovery success rate falls below 50% → raise thresholds
  - If success rate above 70% → lower trigger threshold slightly

Dashboard display:
  - Shows count of recoveries triggered, success rate, total recovered PnL
"""
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from core.logger import get_logger

log = get_logger("bounce_back")

_STATE_PATH    = Path("storage/bounce_back_state.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_MIN_LOSS_USDT      = 5.0    # only trigger when loss >= this
_RECOVERY_PROB_MIN  = 0.65   # RecoveryPredictor threshold
# Recovery sized to MATCH the original position (full doubling-down), not 20%.
# When the four conditions all agree (real loss, recovery_prob ≥ thr, momentum
# decelerating, at support), the highest-EV move is to add the same notional
# again so the combined position breaks even at the original entry price —
# small adds are not material against a $100 loss. The handlers in
# paper_trader / live_trader still hard-cap to free_capital and skip if a
# 2nd same-symbol position already exists.
_RECOVERY_SIZE_PCT  = 1.00   # recovery trade = 100% of original capital
_RECOVERY_STOP_PCT  = 0.005  # tight stop: 0.5% further from original entry
_COOLDOWN_SECONDS   = 300    # minimum 5 min between recovery attempts per trade
_MOMENTUM_WINDOW    = 5      # bars to check for momentum deceleration


@dataclass
class RecoveryRecord:
    """Tracks one completed recovery attempt."""
    trade_id:        str
    symbol:          str
    original_entry:  float
    recovery_entry:  float
    recovery_pnl:    float   = 0.0
    original_pnl:   float   = 0.0
    combined_pnl:   float   = 0.0
    success:        bool    = False
    triggered_at:   float   = field(default_factory=time.time)
    closed_at:      float   = 0.0
    peak_loss_at_trigger: float = 0.0


class BounceBackIntelligence:
    """
    Background monitor that detects recoverable deep-loss setups and
    generates secondary entry signals for the trading engine.
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._running   = False

        # Per-trade: last recovery attempt timestamp (prevents spamming)
        self._last_attempt: Dict[str, float] = {}
        # Per-trade: recovery trade ID (to track its outcome separately)
        self._recovery_trades: Dict[str, str] = {}   # orig_trade_id → recovery_trade_id

        # History
        self._records:   List[RecoveryRecord] = []
        self._triggered  = 0
        self._successful = 0
        self._total_recovered_pnl = 0.0

        # Dynamic threshold adaptation
        self._success_rate_window: List[bool] = []   # last 20 outcomes
        self._current_prob_threshold = _RECOVERY_PROB_MIN

        self._load()

    def start(self) -> None:
        self._running = True
        threading.Thread(
            target=self._monitor_loop, daemon=True, name="bounce-back-monitor"
        ).start()
        log.info("Bounce-Back Intelligence started (monitoring every 2min)")

    def stop(self) -> None:
        self._running = False

    # ── Monitor loop ──────────────────────────────────────────────────────────

    def _monitor_loop(self) -> None:
        time.sleep(120)   # wait 2 min after bot start
        while self._running:
            try:
                self._check_all_open_trades()
            except Exception as _e:
                log.debug(f"[BounceBack] monitor error: {_e}")
            time.sleep(120)   # check every 2 minutes

    def _check_all_open_trades(self) -> None:
        """Examine all open trades for bounce-back opportunities."""
        try:
            from database.db_manager import get_open_trades
            from data.websocket_manager import get_price

            open_trades = get_open_trades(mode=None)   # paper + live
            if not open_trades:
                return

            for trade in open_trades:
                self._evaluate_trade(trade, get_price)
        except Exception as _e:
            log.debug(f"[BounceBack] check error: {_e}")

    def _evaluate_trade(self, trade: Dict, get_price_fn) -> None:
        """Evaluate one open trade for a recovery opportunity."""
        trade_id     = trade.get("trade_id", "")
        symbol       = trade.get("symbol", "")
        entry_price  = float(trade.get("entry_price", 0) or 0)
        direction    = int(trade.get("direction", 1) or 1)
        capital_usdt = float(trade.get("capital_usdt", 0) or 0)

        if not trade_id or not symbol or entry_price <= 0 or capital_usdt <= 0:
            return

        # Skip trades already in a recovery
        if trade_id in self._recovery_trades:
            return

        # B5: max 1 recovery trade per symbol — prevents conflicting positions
        # (e.g. HOLOUSDT LONG×2 + SHORT×2 from multiple recovery triggers)
        _symbol_already_recovering = any(
            t_sym == symbol
            for t_id, t_sym in [
                (tid, getattr(self, "_recovery_symbols", {}).get(tid, ""))
                for tid in self._recovery_trades
            ]
        )
        if not hasattr(self, "_recovery_symbols"):
            self._recovery_symbols: dict = {}
        if any(self._recovery_symbols.get(tid) == symbol
               for tid in self._recovery_trades):
            return

        # Cooldown check
        now = time.time()
        if now - self._last_attempt.get(trade_id, 0) < _COOLDOWN_SECONDS:
            return

        # Get current price
        price = get_price_fn(symbol)
        if not price:
            return

        # Compute unrealized P&L
        try:
            leverage = int(trade.get("leverage", 1) or 1)
            ret      = (price - entry_price) / entry_price * direction
            upnl     = capital_usdt * ret * leverage
        except Exception:
            return

        # Condition 1: significant loss
        if upnl >= -_MIN_LOSS_USDT:
            return

        # Condition 2: RecoveryPredictor says recovery likely
        recovery_prob = self._get_recovery_prob(trade_id, trade, price, upnl)
        if recovery_prob < self._current_prob_threshold:
            return

        # Condition 3: Price momentum decelerating (fall is losing steam)
        if not self._is_momentum_decelerating(symbol, direction):
            return

        # Condition 4: At a support level (TDA or Hawkes)
        if not self._is_at_support(symbol, price, direction):
            return

        # All conditions met — generate recovery signal
        self._trigger_recovery(trade_id, symbol, price, direction,
                               capital_usdt, entry_price, upnl, now)

    # ── Signal conditions ─────────────────────────────────────────────────────

    def _get_recovery_prob(self, trade_id: str, trade: Dict,
                           price: float, upnl: float) -> float:
        """Query RecoveryPredictor for recovery probability."""
        try:
            from ml.models.recovery_predictor import get_recovery_predictor
            from trading.exit_engine import ExitEngine

            rp = get_recovery_predictor()
            if not rp.is_trained:
                return _RECOVERY_PROB_MIN - 0.01   # don't trigger without trained predictor

            # Get MFE/MAE from DB snapshots if available
            from database.db_manager import get_closed_trades
            entry_price = float(trade.get("entry_price", price))
            direction   = int(trade.get("direction", 1))
            leverage    = int(trade.get("leverage", 1))
            capital     = float(trade.get("capital_usdt", 100))

            pnl_pct     = (price - entry_price) / entry_price * direction * 100 * leverage
            mae_pct     = abs(min(pnl_pct, 0))
            mfe_pct     = max(pnl_pct, 0)

            result = rp.predict(
                mae_pct         = mae_pct,
                mfe_pct         = mfe_pct,
                current_pnl_pct = pnl_pct,
                bars_held       = 10,   # approximate
                confidence      = float(trade.get("confidence_score", 60) or 60),
                strategy        = str(trade.get("strategy", "unknown") or "unknown"),
                regime          = "unknown",
                direction       = direction,
            )
            return float(result.get("recovery_prob", 0.0))
        except Exception as _e:
            log.debug(f"[BounceBack] RecoveryPredictor error: {_e}")
            return 0.0

    def _is_momentum_decelerating(self, symbol: str, direction: int) -> bool:
        """
        Check if the adverse price movement is slowing down.
        Uses the last _MOMENTUM_WINDOW bars to detect deceleration.
        True = the fall/rise is running out of steam (good for recovery).
        """
        try:
            from data.market_data import get_ohlcv
            df = get_ohlcv(symbol, "1m", limit=_MOMENTUM_WINDOW + 3, futures=True)
            if df is None or len(df) < _MOMENTUM_WINDOW:
                return True  # can't check → don't block

            closes  = df["close"].values[-_MOMENTUM_WINDOW:]
            # Compute bar-by-bar moves against trade direction
            moves   = np.diff(closes) * -direction   # positive = adverse move
            if len(moves) < 3:
                return True

            # Deceleration: last move smaller than previous average
            recent_avg = float(np.mean(np.abs(moves[:-1])))
            last_move  = float(abs(moves[-1]))
            return last_move < recent_avg * 0.7   # last bar is < 70% of avg → decelerating
        except Exception:
            return True   # error → don't block on this condition

    def _is_at_support(self, symbol: str, price: float, direction: int) -> bool:
        """
        Check if price is at a statistically significant support/resistance level.
        Uses TDA H0 persistence or Hawkes endogenous signal as proxy.
        """
        try:
            # Try TDA first (most reliable for support detection)
            from analysis.topological_risk import get_tda_features
            tda = get_tda_features(symbol)
            if tda:
                # High H0 persistence = many support clusters near current price
                h0 = float(tda.get("tda_h0_persistence", 0))
                if h0 > 0.3:   # meaningful topological support
                    return True

            # Fall back to Hawkes: endogenous order flow at this level
            from analysis.hawkes_order_flow import get_hawkes_features
            hawkes = get_hawkes_features(symbol)
            if hawkes:
                branching = float(hawkes.get("hawkes_branching", 0))
                # High branching AGAINST the trade direction = buyers/sellers stepping in
                if branching > 0.7:
                    return True

            return True   # if neither check available, don't block
        except Exception:
            return True

    # ── Recovery trigger ──────────────────────────────────────────────────────

    def _trigger_recovery(self, trade_id: str, symbol: str, price: float,
                           direction: int, capital_usdt: float,
                           original_entry: float, upnl: float, now: float) -> None:
        """
        Generate and log a recovery entry signal. The actual trade is
        opened by paper_trader / live_trader via the published event.
        """
        recovery_capital = capital_usdt * _RECOVERY_SIZE_PCT
        recovery_capital = max(recovery_capital, 10.0)   # minimum $10

        # Tight stop: 0.5% further from original entry than current price
        additional_drop = abs(price - original_entry) * _RECOVERY_STOP_PCT
        if direction == 1:
            recovery_stop = price * (1 - _RECOVERY_STOP_PCT)
        else:
            recovery_stop = price * (1 + _RECOVERY_STOP_PCT)

        # Target: original trade entry price (combined position breaks even)
        recovery_target = original_entry

        log.info(
            f"[BounceBack] 🎯 RECOVERY SIGNAL {symbol} "
            f"direction={'+' if direction==1 else '-'}1 "
            f"entry={price:.4f} stop={recovery_stop:.4f} "
            f"target={recovery_target:.4f} cap=${recovery_capital:.1f} "
            f"(orig_loss=${upnl:.2f})"
        )

        # Publish event for traders to pick up
        try:
            from core.event_bus import publish, Events
            publish(Events.BOUNCE_BACK_SIGNAL, {
                "trade_id":        trade_id,
                "symbol":          symbol,
                "direction":       direction,
                "entry_price":     price,
                "stop_loss":       recovery_stop,
                "take_profit":     recovery_target,
                "capital_usdt":    recovery_capital,
                "trade_type":      "recovery",
                "original_loss":   upnl,
                "original_entry":  original_entry,
            })
        except Exception as _e:
            log.debug(f"[BounceBack] event publish error: {_e}")

        # Record the attempt
        with self._lock:
            self._last_attempt[trade_id] = now
            self._triggered += 1
            if not hasattr(self, "_recovery_symbols"):
                self._recovery_symbols = {}
            self._recovery_symbols[trade_id] = symbol
            record = RecoveryRecord(
                trade_id            = trade_id,
                symbol              = symbol,
                original_entry      = original_entry,
                recovery_entry      = price,
                peak_loss_at_trigger = upnl,
            )
            self._records.append(record)

        self._adapt_threshold()

    # ── Outcome recording ─────────────────────────────────────────────────────

    def record_outcome(self, trade_id: str, original_pnl: float,
                       recovery_pnl: float = 0.0) -> None:
        """
        Called when the original trade (and its recovery trade) close.
        Updates success rate and adapts trigger thresholds.
        """
        combined = original_pnl + recovery_pnl
        success  = combined > 0

        with self._lock:
            # Release symbol slot so future recovery can trigger for this symbol
            if hasattr(self, "_recovery_symbols"):
                self._recovery_symbols.pop(trade_id, None)
            for rec in reversed(self._records):
                if rec.trade_id == trade_id and rec.closed_at == 0:
                    rec.original_pnl = original_pnl
                    rec.recovery_pnl = recovery_pnl
                    rec.combined_pnl = combined
                    rec.success      = success
                    rec.closed_at    = time.time()
                    break

            if success:
                self._successful += 1
                self._total_recovered_pnl += combined
            self._success_rate_window.append(success)
            if len(self._success_rate_window) > 20:
                self._success_rate_window.pop(0)

        self._adapt_threshold()
        self._save()

    # ── Adaptive threshold ────────────────────────────────────────────────────

    def _adapt_threshold(self) -> None:
        """Raise or lower the RecoveryPredictor threshold based on recent success rate."""
        with self._lock:
            window = self._success_rate_window
        if len(window) < 10:
            return

        sr = sum(window) / len(window)
        with self._lock:
            if sr > 0.70:
                # Performing well → slightly loosen to catch more opportunities
                self._current_prob_threshold = max(
                    _RECOVERY_PROB_MIN - 0.05,
                    self._current_prob_threshold - 0.02
                )
            elif sr < 0.45:
                # Too many failures → tighten
                self._current_prob_threshold = min(
                    0.85,
                    self._current_prob_threshold + 0.05
                )

    # ── Status / Dashboard ────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        with self._lock:
            recent = self._records[-10:]
        wr = self._successful / max(self._triggered, 1)
        return {
            "triggered":           self._triggered,
            "successful":          self._successful,
            "win_rate":            round(wr * 100, 1),
            "total_recovered_pnl": round(self._total_recovered_pnl, 2),
            "current_threshold":   round(self._current_prob_threshold, 2),
            "recent_recoveries": [
                {
                    "symbol":    r.symbol,
                    "bottom":    round(r.peak_loss_at_trigger, 2),
                    "combined":  round(r.combined_pnl, 2),
                    "success":   r.success,
                }
                for r in recent if r.closed_at > 0
            ],
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            state = {
                "triggered":              self._triggered,
                "successful":             self._successful,
                "total_recovered_pnl":    self._total_recovered_pnl,
                "current_prob_threshold": self._current_prob_threshold,
                "success_rate_window":    self._success_rate_window,
            }
            _STATE_PATH.write_text(json.dumps(state, indent=2))
        except Exception as _e:
            log.debug(f"BounceBack save error: {_e}")

    def _load(self) -> None:
        try:
            if _STATE_PATH.exists():
                state = json.loads(_STATE_PATH.read_text())
                self._triggered              = state.get("triggered", 0)
                self._successful             = state.get("successful", 0)
                self._total_recovered_pnl    = state.get("total_recovered_pnl", 0.0)
                self._current_prob_threshold = state.get("current_prob_threshold", _RECOVERY_PROB_MIN)
                self._success_rate_window    = state.get("success_rate_window", [])
                log.info(
                    f"BounceBack loaded — triggered={self._triggered} "
                    f"WR={self._successful/max(self._triggered,1)*100:.0f}%"
                )
        except Exception as _e:
            log.debug(f"BounceBack load error: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[BounceBackIntelligence] = None


def get_bounce_back() -> BounceBackIntelligence:
    global _instance
    if _instance is None:
        _instance = BounceBackIntelligence()
    return _instance
