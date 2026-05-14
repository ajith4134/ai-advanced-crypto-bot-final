"""
Funding Rate Arbitrage Strategy
================================
Pure alpha — near-zero directional risk, collects funding payments.

How perpetual futures funding works:
  - Every 8 hours, Binance settles a "funding rate" between longs and shorts
  - If funding > 0: LONGS pay SHORTS (longs are too leveraged relative to shorts)
  - If funding < 0: SHORTS pay LONGS (shorts are too leveraged)
  - Funding rate is quoted as % per 8h (annualized ≈ rate × 3 × 365)

The arbitrage:
  When funding is VERY POSITIVE (+0.1%+ per 8h = 109%+ annualized):
    → Go SHORT perpetual futures
    → Every 8h you RECEIVE the funding payment from the overleveraged longs
    → If price moves against you (rises), funding rate should normalize or
      you exit. The funding income cushions the directional loss.

  When funding is VERY NEGATIVE (-0.1%+ per 8h):
    → Go LONG perpetual futures
    → Every 8h you RECEIVE funding from overleveraged shorts

  In full arbitrage (not implemented here — needs spot API):
    → Go SHORT perp + BUY spot = delta neutral + pure funding income
    → This is what funds like Ethena ($USDe) do at institutional scale

For paper trading (futures only):
    → Use funding as a directional BIAS signal
    → When funding is extreme, market is over-leveraged in one direction
      → fade that direction (contra-trend) or go with normalization

Additional signals:
  1. Funding rate momentum: accelerating → position building → trend
  2. Funding rate reversal: peaked → imminent squeeze
  3. Cross-symbol funding divergence: which symbol has most opportunity

Annualized yields typical in crypto:
  - Normal: 10-30% annualized
  - Hot market: 100-300% annualized
  - Crisis/squeeze: -50% to -200% annualized (shorts getting paid huge)
"""
import numpy as np
import pandas as pd
import threading
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("funding_arb")

# Funding thresholds (per 8h period, in decimal: 0.0001 = 0.01%/8h)
# Lowered from 0.0005 → 0.0003: typical rates 0.0001-0.0002, 3× = notable crowding
FUNDING_HIGH_THRESHOLD  = 0.0003   # 0.03% per 8h = 33% annualized — go short
FUNDING_LOW_THRESHOLD   = -0.0003  # -0.03% per 8h — go long
FUNDING_EXTREME_HIGH    = 0.001    # 0.1% per 8h = 109% annualized — strong signal
FUNDING_EXTREME_LOW     = -0.001   # -0.1% per 8h

# Pre-payment urgency: entering < this many minutes before funding settlement
# guarantees collecting the next payment regardless of small price moves
PRE_FUNDING_URGENCY_MINS = 90      # boost window: 90 → 0 minutes to payment
PRE_FUNDING_MAX_BOOST    = 0.15    # max +15% confidence when payment is imminent


# ── Funding Rate Monitor ──────────────────────────────────────────────────────

class FundingRateMonitor:
    """
    Tracks funding rates across all symbols.
    Fetches from Binance and maintains historical data for trend analysis.
    """

    def __init__(self, history_bars: int = 24):
        """history_bars: how many 8h funding periods to track."""
        self._history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=history_bars))
        self._current: Dict[str, float] = {}
        self._predicted: Dict[str, float] = {}   # next period prediction
        self._lock = threading.Lock()
        self._last_fetch: Dict[str, float] = {}
        self._fetch_cooldown = 300   # 5 minute cooldown

    def update(self, symbol: str, funding_rate: float,
               next_funding_rate: float = None,
               timestamp: int = None) -> None:
        ts = timestamp or int(datetime.now(timezone.utc).timestamp() * 1000)
        with self._lock:
            self._history[symbol].append({
                "rate": funding_rate,
                "ts":   ts,
            })
            self._current[symbol] = funding_rate
            if next_funding_rate is not None:
                self._predicted[symbol] = next_funding_rate

    def fetch_all(self) -> Dict[str, float]:
        """Fetch funding rates for all futures symbols."""
        try:
            from data.binance_client import get_client
            data = get_client().futures_premium_index()
            result = {}
            for item in data:
                sym  = item.get("symbol", "")
                rate = float(item.get("lastFundingRate", 0))
                next_r = float(item.get("nextFundingRate", 0)) \
                    if "nextFundingRate" in item else None
                if sym.endswith("USDT"):
                    self.update(sym, rate, next_r)
                    result[sym] = rate
            return result
        except Exception as e:
            log.debug(f"Funding fetch error: {e}")
            return {}

    def fetch_symbol(self, symbol: str) -> Optional[float]:
        """Fetch funding rate for a single symbol."""
        now = time.time()
        if now - self._last_fetch.get(symbol, 0) < self._fetch_cooldown:
            return self._current.get(symbol)

        try:
            from data.binance_client import get_client
            data = get_client().futures_mark_price(symbol=symbol)
            rate = float(data.get("lastFundingRate", 0))
            self.update(symbol, rate)
            self._last_fetch[symbol] = now
            return rate
        except Exception as e:
            log.debug(f"Funding fetch {symbol} error: {e}")
            return self._current.get(symbol)

    def get_rate(self, symbol: str) -> float:
        with self._lock:
            return self._current.get(symbol, 0.0)

    def get_predicted_rate(self, symbol: str) -> float:
        with self._lock:
            return self._predicted.get(symbol, self._current.get(symbol, 0.0))

    def get_history(self, symbol: str) -> List[float]:
        with self._lock:
            return [d["rate"] for d in self._history.get(symbol, [])]

    def get_funding_momentum(self, symbol: str, periods: int = 3) -> float:
        """
        Funding momentum: is the funding rate accelerating or decelerating?
        Positive = funding increasing (longs building up more)
        Negative = funding decreasing (de-leveraging)
        """
        history = self.get_history(symbol)
        if len(history) < periods + 1:
            return 0.0
        recent = history[-periods:]
        if len(recent) < 2:
            return 0.0
        return float(np.polyfit(range(len(recent)), recent, 1)[0])

    def get_top_funding_opportunities(self, n: int = 10) -> List[Dict]:
        """Returns top N symbols by absolute funding rate (best arb opportunities)."""
        with self._lock:
            rates = dict(self._current)

        opps = []
        for sym, rate in rates.items():
            if abs(rate) >= FUNDING_HIGH_THRESHOLD:
                annualized = rate * 3 * 365 * 100  # % annualized
                opps.append({
                    "symbol":      sym,
                    "rate_8h":     rate,
                    "rate_pct":    rate * 100,
                    "annualized":  annualized,
                    "direction":   "short" if rate > 0 else "long",
                    "signal":      -1 if rate > 0 else 1,   # fade over-leveraged side
                })

        return sorted(opps, key=lambda x: abs(x["rate_8h"]), reverse=True)[:n]

    def compute_market_wide_funding(self) -> Dict:
        """
        Compute market-wide funding sentiment.
        When most symbols have high positive funding → market is over-leveraged long.
        """
        with self._lock:
            rates = list(self._current.values())

        if not rates:
            return {"avg": 0.0, "median": 0.0, "pct_positive": 0.5}

        arr = np.array(rates)
        return {
            "avg":          float(np.mean(arr)),
            "median":       float(np.median(arr)),
            "std":          float(np.std(arr)),
            "pct_positive": float(np.mean(arr > 0)),
            "pct_extreme":  float(np.mean(np.abs(arr) > FUNDING_HIGH_THRESHOLD)),
            "max_rate":     float(np.max(arr)),
            "min_rate":     float(np.min(arr)),
            "interpretation": (
                "Market heavily long-leveraged — funding arb opportunity on shorts"
                if np.mean(arr) > FUNDING_HIGH_THRESHOLD else
                "Market heavily short-leveraged — funding arb opportunity on longs"
                if np.mean(arr) < FUNDING_LOW_THRESHOLD else
                "Funding rates normal — limited arb opportunity"
            ),
        }


# ── Funding Arbitrage Calculator ─────────────────────────────────────────────

class FundingArbitrageCalculator:
    """
    Calculates expected returns from funding rate arbitrage positions.
    Accounts for: funding income, price risk, fees, liquidation risk.
    """

    def __init__(self):
        self._fee_rate = cfg.get("trading.taker_fee_pct", 0.04) / 100

    def calculate_funding_income(self, symbol: str, rate: float,
                                  position_usdt: float,
                                  leverage: int,
                                  n_periods: int = 3) -> Dict:
        """
        Calculate expected funding income for a position.
        n_periods: how many 8h periods to hold (3 = 24h)
        """
        notional      = position_usdt * leverage
        per_period    = rate * notional
        total_income  = per_period * n_periods
        fee_entry     = notional * self._fee_rate
        fee_exit      = notional * self._fee_rate
        net_income    = total_income - fee_entry - fee_exit
        annualized_pct = rate * 3 * 365 * 100   # convert 8h to annual %

        return {
            "funding_rate_8h":   rate,
            "annualized_pct":    annualized_pct,
            "notional":          notional,
            "income_per_period": per_period,
            "total_income":      total_income,
            "fees":              fee_entry + fee_exit,
            "net_income":        net_income,
            "breakeven_move":    abs(net_income) / notional,  # price can move this much
            "is_profitable":     net_income > 0,
        }

    def estimate_hold_duration(self, rate: float,
                                target_income_pct: float = 0.5) -> int:
        """
        How many 8h periods to hold for target_income_pct return?
        target_income_pct: in % of position capital
        """
        if abs(rate) < 1e-6:
            return 999
        periods_needed = target_income_pct / 100 / abs(rate)
        return int(np.ceil(periods_needed))

    def optimal_leverage(self, rate: float, price_volatility: float,
                          max_leverage: int = 5) -> int:
        """
        Optimal leverage for funding arb given price volatility.
        Higher vol → lower leverage (price risk limits the arb).
        """
        # Risk: price can move against us
        # Income: rate * leverage * position
        # Balance: maximize income / risk
        if price_volatility <= 0:
            return 1

        # Kelly-like: optimal_lev = rate / (vol^2)  (simplified)
        kelly_lev = abs(rate) / (price_volatility ** 2 + 1e-8)
        safe_lev  = int(min(max_leverage, max(1, kelly_lev)))
        return safe_lev


# ── Funding Arbitrage Strategy ────────────────────────────────────────────────

class FundingArbitrageStrategy:
    """
    Generates trading signals from funding rate opportunities.

    Signal logic:
      1. Fetch current funding rate for symbol
      2. If rate > HIGH_THRESHOLD → short signal (will receive funding)
      3. If rate < LOW_THRESHOLD  → long signal (will receive funding)
      4. Adjust confidence by: rate magnitude, momentum, market-wide context
      5. Set stop loss tight (not a momentum trade — small moves OK)
      6. Set take profit = funding income target (not price-based)

    Note: In full arb you'd also hold spot. In futures-only paper trading
    we take the directional position and the funding is bonus income.
    The edge is: over-leveraged side tends to get squeezed, so our
    contra-trade also benefits from the mean-reversion.
    """

    def __init__(self, monitor: FundingRateMonitor = None):
        self._monitor    = monitor or FundingRateMonitor()
        self._calculator = FundingArbitrageCalculator()
        self.name        = "funding_rate_arb"

    def get_signal(self, symbol: str, df: pd.DataFrame = None,
                    extras: Dict = None) -> Dict:
        """
        Generate funding arb signal for a symbol.
        Returns standard signal dict compatible with StrategySelector.
        """
        # Get current funding rate and next payment time
        rate = None
        next_funding_time_ms = 0
        if extras:
            rate = float(extras.get("funding_rate", 0) or 0)
            next_funding_time_ms = int(extras.get("next_funding_time", 0) or 0)
        if rate is None or rate == 0:
            rate = self._monitor.fetch_symbol(symbol) or 0.0

        # Check if funding is notable enough to trade
        if abs(rate) < FUNDING_HIGH_THRESHOLD:
            return {"direction": 0, "confidence": 0.0,
                    "strength": 0.0, "source": self.name,
                    "funding_rate": rate}

        # Direction: fade the over-leveraged side
        # High positive funding → longs over-leveraged → go SHORT
        # High negative funding → shorts over-leveraged → go LONG
        direction = -1 if rate > 0 else 1

        # Confidence scales with rate magnitude
        is_extreme  = abs(rate) >= FUNDING_EXTREME_HIGH
        base_conf   = min(1.0, abs(rate) / FUNDING_EXTREME_HIGH)

        # Boost confidence if rate is accelerating (trend in funding)
        momentum    = self._monitor.get_funding_momentum(symbol)
        mom_boost   = float(np.clip(abs(momentum) * 10000, 0, 0.2))

        # Boost if market-wide funding also extreme (macro confirmation)
        market_wide = self._monitor.compute_market_wide_funding()
        market_avg  = market_wide.get("avg", 0)
        market_alignment = float(np.sign(market_avg) == np.sign(rate))
        market_boost = 0.1 * market_alignment

        # Pre-payment urgency boost: entering < 90 min before settlement guarantees
        # collecting the next funding payment regardless of small price moves.
        # Boost scales linearly from 0 (90 min away) → +15% (payment imminent).
        urgency_boost = 0.0
        minutes_to_funding = None
        if next_funding_time_ms > 0:
            now_ms = int(time.time() * 1000)
            mins   = (next_funding_time_ms - now_ms) / 60_000
            if 0 < mins < PRE_FUNDING_URGENCY_MINS:
                urgency_boost    = PRE_FUNDING_MAX_BOOST * (1.0 - mins / PRE_FUNDING_URGENCY_MINS)
                minutes_to_funding = round(mins, 1)
                log.info(f"[FundingArb] {symbol} payment in {minutes_to_funding:.1f}min → "
                         f"urgency boost +{urgency_boost*100:.1f}%")

        confidence  = float(np.clip(
            base_conf + mom_boost + market_boost + urgency_boost, 0, 1))

        # Calculate expected income
        position_usdt = 100.0  # placeholder
        arb_calc = self._calculator.calculate_funding_income(
            symbol, rate, position_usdt, leverage=3, n_periods=3)

        # Set SL/TP based on funding income, not price targets
        if df is not None and len(df) > 0:
            current_price = float(df.iloc[-1]["close"])
            atr = float(df.iloc[-1].get("atr_14", current_price * 0.02) or current_price * 0.02)
            # Tight SL: 1.5× ATR (funding income is the edge, not directional)
            sl_dist = atr * 1.5
            tp_dist = atr * 3.0   # or until funding normalizes
        else:
            current_price = 0.0
            sl_dist = 0.0
            tp_dist = 0.0

        return {
            "direction":          direction,
            "confidence":         confidence,
            "strength":           confidence,
            "funding_rate":       rate,
            "funding_rate_pct":   rate * 100,
            "annualized_pct":     rate * 3 * 365 * 100,
            "is_extreme":         is_extreme,
            "expected_income":    arb_calc.get("net_income", 0),
            "sl_distance":        sl_dist,
            "tp_distance":        tp_dist,
            "hold_periods":       3,
            "minutes_to_funding": minutes_to_funding,
            "urgency_boost":      round(urgency_boost * 100, 1),
            "source":             self.name,
            "metadata": {
                "funding_momentum":    momentum,
                "market_avg_funding":  market_avg,
                "urgency_boost_pct":   round(urgency_boost * 100, 1),
                "minutes_to_funding":  minutes_to_funding,
                "arb_calc":            arb_calc,
            }
        }

    def get_portfolio_opportunities(self, n: int = 5) -> List[Dict]:
        """
        Get top N funding arb opportunities across all symbols.
        For the scanner to display best opportunities.
        """
        opps = self._monitor.get_top_funding_opportunities(n * 3)
        results = []
        for opp in opps[:n]:
            calc = self._calculator.calculate_funding_income(
                opp["symbol"], opp["rate_8h"],
                position_usdt=100, leverage=3, n_periods=3)
            results.append({**opp, **calc})
        return results


# ── FundingArbitrageMonitor — background thread ───────────────────────────────

class FundingArbitrageMonitor:
    """
    Background monitor that:
    1. Fetches all funding rates every 5 minutes
    2. Identifies top opportunities
    3. Alerts when extreme funding detected
    """

    def __init__(self):
        self._monitor  = FundingRateMonitor()
        self._strategy = FundingArbitrageStrategy(self._monitor)
        self._running  = False
        self._thread:  Optional[threading.Thread] = None
        self._top_opps: List[Dict] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._monitor_loop, daemon=True, name="funding-monitor")
        self._thread.start()
        log.info("Funding rate arbitrage monitor started")

    def stop(self) -> None:
        self._running = False

    def _monitor_loop(self) -> None:
        while self._running:
            try:
                rates = self._monitor.fetch_all()
                if rates:
                    opps = self._strategy.get_portfolio_opportunities(n=10)
                    with self._lock:
                        self._top_opps = opps
                    if opps:
                        best = opps[0]
                        if abs(best.get("rate_8h", 0)) >= FUNDING_EXTREME_HIGH:
                            log.warning(
                                f"EXTREME FUNDING: {best['symbol']} "
                                f"{best['rate_pct']:.4f}%/8h "
                                f"= {best['annualized']:.0f}% annualized → "
                                f"{'SHORT' if best['direction'] == 'short' else 'LONG'}")
            except Exception as e:
                log.debug(f"Funding monitor loop error: {e}")
            time.sleep(300)   # every 5 minutes

    def get_top_opportunities(self) -> List[Dict]:
        with self._lock:
            return list(self._top_opps)

    def get_signal(self, symbol: str, df: pd.DataFrame = None,
                   extras: Dict = None) -> Dict:
        return self._strategy.get_signal(symbol, df, extras)

    def get_monitor(self) -> FundingRateMonitor:
        return self._monitor

    def get_status(self) -> Dict:
        with self._lock:
            opps = list(self._top_opps)
        market = self._monitor.compute_market_wide_funding()
        return {
            "top_opportunities":    opps[:3],
            "market_avg_funding":   market.get("avg", 0),
            "market_interpretation": market.get("interpretation", ""),
            "symbols_tracked":      len(self._monitor._current),
            "running":              self._running,
        }


# ── Module singleton ──────────────────────────────────────────────────────────

_funding_monitor: Optional[FundingArbitrageMonitor] = None
_funding_lock = threading.Lock()


def get_funding_monitor() -> FundingArbitrageMonitor:
    global _funding_monitor
    with _funding_lock:
        if _funding_monitor is None:
            _funding_monitor = FundingArbitrageMonitor()
    return _funding_monitor
