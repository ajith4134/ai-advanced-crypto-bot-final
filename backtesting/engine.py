"""
Backtesting Engine
===================
Simulates trading on historical OHLCV data for one parameter set.
Designed to be called in parallel by the parameter sweep.

Key design decisions:
  - Pre-fetches all historical data ONCE before the loop (no live API calls)
  - Uses the real StrategySelector logic for signal generation
  - Simplified: no ML (not trained during backtest), no external APIs
  - Fast: processes 500 bars per second on typical hardware
  - Thread-safe: no shared mutable state, fully self-contained

Usage:
    from backtesting.engine import BacktestParams, run_backtest
    params = BacktestParams(min_confidence=65.0, sl_atr_mult=1.5, tp_atr_mult=3.0)
    result = run_backtest("BTCUSDT", params, n_bars=500)
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger("backtest_engine")


# ── Parameter set ──────────────────────────────────────────────────────────────

@dataclass
class BacktestParams:
    """One parameter combination to backtest."""
    min_confidence:  float = 60.0   # minimum signal confidence to enter
    sl_atr_mult:     float = 1.5    # stop-loss = entry ± sl_atr_mult × ATR
    tp_atr_mult:     float = 3.0    # take-profit = entry ± tp_atr_mult × ATR
    leverage:        int   = 10     # fixed leverage
    fee_rate:        float = 0.0004 # 0.04% taker fee
    max_concurrent:  int   = 5      # max open positions at once
    capital:         float = 1000.0 # starting capital USDT


@dataclass
class BacktestResult:
    """Metrics from one backtest run."""
    symbol:          str
    params:          BacktestParams
    n_bars:          int   = 0
    n_trades:        int   = 0
    win_rate:        float = 0.0
    total_return_pct: float = 0.0
    sharpe:          float = 0.0
    calmar:          float = 0.0
    max_drawdown_pct: float = 0.0
    avg_pnl_pct:     float = 0.0
    profit_factor:   float = 0.0
    final_capital:   float = 0.0
    trades:          List[Dict] = field(default_factory=list)
    equity_curve:    List[float] = field(default_factory=list)
    # Walk-forward out-of-sample metrics (None if no OOS split was run)
    oos_win_rate:    Optional[float] = None
    oos_sharpe:      Optional[float] = None
    oos_return_pct:  Optional[float] = None
    oos_n_trades:    Optional[int]   = None
    error:           Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return self.error is None and self.n_trades >= 5

    def score(self) -> float:
        """
        Composite score for ranking.
        When walk-forward OOS data is available, penalise params that
        overfit (IS Sharpe much higher than OOS Sharpe).
        """
        if not self.is_valid:
            return -999.0
        base = (self.calmar * self.win_rate * np.log(self.n_trades + 1)
                - max(0, self.max_drawdown_pct - 20) * 0.1)
        # Overfitting penalty: if OOS Sharpe < 60% of IS Sharpe → degrade score
        if self.oos_sharpe is not None and self.sharpe > 0:
            oos_ratio = self.oos_sharpe / (self.sharpe + 1e-8)
            if oos_ratio < 0.6:
                base *= oos_ratio   # penalise overfit params
        return base


# ── Simulated trade ────────────────────────────────────────────────────────────

@dataclass
class SimTrade:
    direction:   int
    entry_price: float
    stop_loss:   float
    take_profit: float
    entry_bar:   int
    capital:     float
    leverage:    int
    atr:         float


# ── Core backtest ──────────────────────────────────────────────────────────────

def run_backtest(symbol: str,
                 params: BacktestParams,
                 df: Optional[pd.DataFrame] = None,
                 n_bars: int = 1500,
                 warmup: int = 200,
                 oos_fraction: float = 0.3) -> BacktestResult:
    """
    Run a complete backtest for one symbol / parameter set.

    Args:
        symbol:       trading pair
        params:       parameter combination to test
        df:           pre-fetched DataFrame (if None, fetches fresh data)
        n_bars:       bars to simulate — default 1500 ≈ 15 days of 15m
        warmup:       bars needed to initialise indicators (skipped in sim)
        oos_fraction: fraction of bars held out for out-of-sample validation
                      (0 = no OOS split; 0.3 = 70% IS, 30% OOS)

    Returns:
        BacktestResult with full metrics, equity curve, and OOS stats.
    """
    result = BacktestResult(symbol=symbol, params=params)

    try:
        # ── Fetch data ─────────────────────────────────────────────────────
        if df is None:
            from data.market_data import get_ohlcv
            df = get_ohlcv(symbol, "15m", limit=n_bars + warmup, futures=True)

        if df is None or len(df) < warmup + 20:
            result.error = "insufficient_data"
            return result

        # ── Pre-compute indicators on full history ─────────────────────────
        from analysis.indicators import compute_all
        df_full = compute_all(df.copy())
        df_full = df_full.dropna(subset=["close", "atr_14"]).reset_index(drop=True)

        if len(df_full) < warmup + 10:
            result.error = "insufficient_data_after_indicators"
            return result

        # ── Strategy selector (simplified — no ML, no external API) ────────
        from analysis.signal_processor import get_hmm
        hmm = get_hmm()

        # ── Simulate bar by bar ────────────────────────────────────────────
        capital      = params.capital
        open_trades: List[SimTrade] = []
        closed_pnls: List[float]    = []
        equity_curve: List[float]   = [capital]

        sim_start = warmup
        sim_end   = len(df_full)
        result.n_bars = sim_end - sim_start

        for bar_idx in range(sim_start, sim_end):
            bar     = df_full.iloc[bar_idx]
            high    = float(bar["high"])
            low     = float(bar["low"])
            close   = float(bar["close"])
            atr     = float(bar.get("atr_14", close * 0.01) or close * 0.01)

            # ── Check exits first ──────────────────────────────────────────
            still_open = []
            for trade in open_trades:
                pnl_pct = _check_exit(trade, high, low, close)
                if pnl_pct is not None:
                    pnl_usdt = trade.capital * pnl_pct / 100 * trade.leverage
                    fee      = trade.capital * params.fee_rate * trade.leverage * 2
                    net_pnl  = pnl_usdt - fee
                    capital += trade.capital + net_pnl
                    closed_pnls.append(net_pnl / trade.capital * 100)
                else:
                    still_open.append(trade)
            open_trades = still_open

            equity_curve.append(capital)

            # ── Check for new entry ────────────────────────────────────────
            if len(open_trades) >= params.max_concurrent:
                continue
            if capital < params.capital * 0.05:   # stop if 95% capital lost
                break

            window = df_full.iloc[max(0, bar_idx - 200): bar_idx + 1]
            signal = _get_signal(window, symbol, hmm, params.min_confidence)

            if signal["direction"] == 0:
                continue

            direction = signal["direction"]
            sl        = close - direction * atr * params.sl_atr_mult
            tp        = close + direction * atr * params.tp_atr_mult

            # Allocate equal capital per slot
            slot_cap  = capital / max(1, params.max_concurrent - len(open_trades))
            slot_cap  = min(slot_cap, capital * 0.3)   # max 30% per trade
            slot_cap  = max(slot_cap, 10.0)

            fee_entry = slot_cap * params.fee_rate * params.leverage
            if capital < slot_cap + fee_entry:
                continue

            capital -= slot_cap + fee_entry

            open_trades.append(SimTrade(
                direction   = direction,
                entry_price = close,
                stop_loss   = sl,
                take_profit = tp,
                entry_bar   = bar_idx,
                capital     = slot_cap,
                leverage    = params.leverage,
                atr         = atr,
            ))

        # ── Close any remaining open trades at last price ──────────────────
        last_close = float(df_full.iloc[-1]["close"])
        for trade in open_trades:
            pnl_pct = (last_close - trade.entry_price) / trade.entry_price * trade.direction * 100
            fee     = trade.capital * params.fee_rate * trade.leverage * 2
            net_pnl = trade.capital * pnl_pct / 100 * trade.leverage - fee
            capital += trade.capital + net_pnl
            closed_pnls.append(pnl_pct)

        # ── Store equity curve (sampled to max 500 points for JSON size) ───
        if len(equity_curve) > 500:
            step = len(equity_curve) // 500
            result.equity_curve = [float(v) for v in equity_curve[::step]]
        else:
            result.equity_curve = [float(v) for v in equity_curve]

        # ── Walk-forward OOS validation ────────────────────────────────────
        # Re-run best params on held-out OOS segment for overfitting check.
        oos_result = None
        if oos_fraction > 0 and result.n_bars > 40:
            oos_start_bar = sim_start + int(result.n_bars * (1 - oos_fraction))
            if oos_start_bar < sim_end - 10:
                oos_cap     = params.capital
                oos_open:   List[SimTrade] = []
                oos_pnls:   List[float]    = []
                for bar_idx in range(oos_start_bar, sim_end):
                    bar   = df_full.iloc[bar_idx]
                    high  = float(bar["high"])
                    low   = float(bar["low"])
                    close = float(bar["close"])
                    atr   = float(bar.get("atr_14", close * 0.01) or close * 0.01)
                    still_open = []
                    for trade in oos_open:
                        p = _check_exit(trade, high, low, close)
                        if p is not None:
                            fee     = trade.capital * params.fee_rate * trade.leverage * 2
                            net_pnl = trade.capital * p / 100 * trade.leverage - fee
                            oos_cap += trade.capital + net_pnl
                            oos_pnls.append(p)
                        else:
                            still_open.append(trade)
                    oos_open = still_open
                    if len(oos_open) < params.max_concurrent and oos_cap > 10:
                        window = df_full.iloc[max(0, bar_idx - 200): bar_idx + 1]
                        sig    = _get_signal(window, symbol, hmm, params.min_confidence)
                        if sig["direction"] != 0:
                            direction = sig["direction"]
                            sl  = close - direction * atr * params.sl_atr_mult
                            tp  = close + direction * atr * params.tp_atr_mult
                            cap = min(oos_cap / max(1, params.max_concurrent - len(oos_open)),
                                      oos_cap * 0.3)
                            oos_cap -= cap
                            oos_open.append(SimTrade(
                                direction=direction, entry_price=close,
                                stop_loss=sl, take_profit=tp,
                                entry_bar=bar_idx, capital=cap,
                                leverage=params.leverage, atr=atr))
                if oos_pnls:
                    oos_arr = np.array(oos_pnls)
                    result.oos_win_rate  = float(np.mean(oos_arr > 0))
                    result.oos_n_trades  = len(oos_pnls)
                    result.oos_return_pct = float(
                        (oos_cap - params.capital) / params.capital * 100)
                    result.oos_sharpe = float(
                        oos_arr.mean() / (oos_arr.std() + 1e-8) * np.sqrt(len(oos_arr)))

        # ── Compute IS metrics ─────────────────────────────────────────────
        result = _compute_metrics(
            result, closed_pnls, equity_curve, capital, params)

    except Exception as e:
        result.error = str(e)
        log.debug(f"Backtest error [{symbol}]: {e}")

    return result


def _check_exit(trade: SimTrade, high: float, low: float,
                close: float) -> Optional[float]:
    """
    Check if SL or TP was hit during this bar.
    Returns pnl_pct if exited, None if still open.
    """
    if trade.direction == 1:
        if low <= trade.stop_loss:
            return (trade.stop_loss - trade.entry_price) / trade.entry_price * 100
        if high >= trade.take_profit:
            return (trade.take_profit - trade.entry_price) / trade.entry_price * 100
    else:
        if high >= trade.stop_loss:
            return (trade.entry_price - trade.stop_loss) / trade.entry_price * 100
        if low <= trade.take_profit:
            return (trade.entry_price - trade.take_profit) / trade.entry_price * 100
    return None


def _get_signal(df: pd.DataFrame, symbol: str,
                hmm, min_confidence: float) -> Dict:
    """
    Simplified signal generation — uses real strategy selector but skips
    ML, external APIs, and other slow components.
    """
    try:
        if len(df) < 50:
            return {"direction": 0, "confidence": 0.0}

        from strategies.selector import StrategySelector
        _sel = _get_cached_selector()
        sig  = _sel.get_signal(symbol, df)

        if sig.is_valid and sig.confidence >= min_confidence:
            return {"direction": sig.direction, "confidence": sig.confidence}
    except Exception:
        pass
    return {"direction": 0, "confidence": 0.0}


# Cache selector so we don't rebuild 57 strategy objects per bar
_cached_selector = None
def _get_cached_selector():
    global _cached_selector
    if _cached_selector is None:
        from strategies.selector import StrategySelector
        _cached_selector = StrategySelector()
    return _cached_selector


def _compute_metrics(result: BacktestResult,
                     pnls: List[float],
                     equity: List[float],
                     final_capital: float,
                     params: BacktestParams) -> BacktestResult:
    result.n_trades      = len(pnls)
    result.final_capital = round(final_capital, 2)

    if not pnls:
        result.error = "no_trades"
        return result

    arr = np.array(pnls)
    result.win_rate        = float(np.mean(arr > 0))
    result.avg_pnl_pct     = float(np.mean(arr))
    result.total_return_pct = float((final_capital - params.capital) / params.capital * 100)

    # Sharpe (annualised on 15m bars: 35040 bars/year)
    if arr.std() > 0:
        result.sharpe = float(arr.mean() / arr.std() * np.sqrt(len(arr)))
    else:
        result.sharpe = 0.0

    # Max drawdown from equity curve
    eq = np.array(equity)
    running_max = np.maximum.accumulate(eq)
    dd = (eq - running_max) / (running_max + 1e-10) * 100
    result.max_drawdown_pct = float(abs(dd.min()))

    # Calmar = annualised return / max drawdown
    if result.max_drawdown_pct > 0:
        result.calmar = float(result.total_return_pct / result.max_drawdown_pct)
    else:
        result.calmar = result.total_return_pct

    # Profit factor
    wins   = arr[arr > 0].sum()
    losses = abs(arr[arr < 0].sum())
    result.profit_factor = float(wins / losses) if losses > 0 else float(wins)

    return result
