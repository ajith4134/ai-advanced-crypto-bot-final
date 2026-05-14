"""
Volatility Surface Trading Strategy
=====================================
Compares Deribit implied volatility (IV) to realized volatility (RV) on the
underlying futures price. The IV/RV ratio is a leading indicator:

  IV >> RV (ratio > 1.5):
    Options are expensive → market is pricing in more vol than is happening.
    This is a FEAR PREMIUM — often peaks at local bottoms.
    Signal: contrarian LONG (fear is at extremes, smart money accumulates).

  IV << RV (ratio < 0.7):
    Options are cheap → market is complacent while actual vol is elevated.
    Big moves are happening but options traders aren't pricing them in.
    Signal: BEARISH / avoid (complacency often precedes sharp drops).

  IV ≈ RV (ratio 0.7–1.5):
    Vol is fairly priced. No edge from this signal.
    Signal: NEUTRAL.

Only fires for BTC and ETH (the only crypto assets with liquid Deribit options).
For all other symbols it returns None.

Term structure bonus:
  Backwardation (near IV > far IV) → fear, elevated near-term risk → bearish
  Contango (near IV < far IV)      → calm, market expects recovery → bullish
"""
import numpy as np
import pandas as pd
from typing import Optional, Dict

from strategies.base_strategy import BaseStrategy, TradeSignal
from core.logger import get_logger

log = get_logger("vol_surface_strategy")

# Symbols with liquid Deribit options — only these get vol surface signals
_DERIBIT_SYMBOLS = {"BTCUSDT", "ETHUSDT"}

# Annualisation factor for 15-minute bars (crypto trades 24/7/365)
_ANNUAL_FACTOR_15M = np.sqrt(365 * 24 * 4)   # ≈ 187.2


def _realized_vol(df: pd.DataFrame, window: int = 20) -> float:
    """
    Compute annualized realized volatility from the last `window` 15m closes.
    Returns annualized vol as a decimal (e.g., 0.80 = 80% annual vol).
    """
    if len(df) < window + 1:
        return 0.0
    closes = df["close"].values.astype(float)[-window - 1:]
    log_rets = np.diff(np.log(closes + 1e-10))
    rv = float(np.std(log_rets)) * _ANNUAL_FACTOR_15M
    return max(rv, 1e-6)


class VolatilitySurfaceStrategy(BaseStrategy):
    """
    IV vs RV divergence strategy — only fires for BTC and ETH.

    Parameters
    ----------
    rv_window:        bars of price history to compute realized vol (default 20 = 5h)
    iv_rv_bull_ratio: IV/RV above this → fear premium → contrarian LONG signal
    iv_rv_bear_ratio: IV/RV below this → complacency → BEARISH / skip signal
    min_iv:           skip signal if IV is unrealistically low (data issue)
    """

    name     = "vol_surface"
    min_bars = 30

    def __init__(self,
                 rv_window: int        = 20,
                 iv_rv_bull_ratio: float = 1.5,
                 iv_rv_bear_ratio: float = 0.7,
                 min_iv: float          = 0.10):
        self.rv_window        = rv_window
        self.iv_rv_bull_ratio = iv_rv_bull_ratio
        self.iv_rv_bear_ratio = iv_rv_bear_ratio
        self.min_iv           = min_iv

    def generate_signal(self, df: pd.DataFrame,
                        symbol: str, regime: str) -> Optional[TradeSignal]:
        # Only for symbols with Deribit options
        base = symbol.replace("USDT", "").replace("PERP", "")
        target = f"{base}USDT"
        if target not in _DERIBIT_SYMBOLS:
            return None

        close = self._last(df, "close")
        if close <= 0:
            return None

        # ── Get implied volatility from Deribit monitor ──────────────────────
        iv = self._get_iv(base)
        if iv is None or iv < self.min_iv:
            return None

        # ── Compute realized volatility from price history ───────────────────
        rv = _realized_vol(df, self.rv_window)
        if rv <= 0:
            return None

        iv_rv_ratio = iv / rv

        # ── Term structure bonus ─────────────────────────────────────────────
        ts_bias = self._term_structure_bias(base)  # +1 contango, -1 backwardation

        # ── Signal logic ─────────────────────────────────────────────────────
        if iv_rv_ratio >= self.iv_rv_bull_ratio:
            # Fear premium: IV much higher than RV → contrarian LONG
            # Strength scales with how extreme the ratio is
            raw_strength = min(0.85, (iv_rv_ratio - self.iv_rv_bull_ratio) * 0.4 + 0.55)
            # Term structure contango adds confidence (market expects calm)
            strength = float(np.clip(raw_strength + ts_bias * 0.05, 0.40, 0.85))
            log.debug(
                f"[vol_surface] {symbol} LONG: IV={iv*100:.1f}% RV={rv*100:.1f}% "
                f"ratio={iv_rv_ratio:.2f} ts_bias={ts_bias:+.1f} strength={strength:.2f}"
            )
            return TradeSignal(
                direction  = 1,
                strength   = strength,
                strategy   = self.name,
                entry_price= close,
                stop_loss  = self._atr_stop(df, 1, close, mult=1.2),
                take_profit= self._atr_target(df, 1, close, mult=2.5),
                metadata   = {
                    "iv":          iv,
                    "rv":          rv,
                    "iv_rv_ratio": iv_rv_ratio,
                    "ts_bias":     ts_bias,
                    "signal_type": "fear_premium_long",
                },
            )

        if iv_rv_ratio <= self.iv_rv_bear_ratio:
            # Complacency: IV much lower than RV → bearish / short
            raw_strength = min(0.75, (self.iv_rv_bear_ratio - iv_rv_ratio) * 0.5 + 0.45)
            strength = float(np.clip(raw_strength - ts_bias * 0.05, 0.35, 0.75))
            log.debug(
                f"[vol_surface] {symbol} SHORT: IV={iv*100:.1f}% RV={rv*100:.1f}% "
                f"ratio={iv_rv_ratio:.2f} ts_bias={ts_bias:+.1f} strength={strength:.2f}"
            )
            return TradeSignal(
                direction  = -1,
                strength   = strength,
                strategy   = self.name,
                entry_price= close,
                stop_loss  = self._atr_stop(df, -1, close, mult=1.2),
                take_profit= self._atr_target(df, -1, close, mult=2.0),
                metadata   = {
                    "iv":          iv,
                    "rv":          rv,
                    "iv_rv_ratio": iv_rv_ratio,
                    "ts_bias":     ts_bias,
                    "signal_type": "complacency_short",
                },
            )

        return None   # IV/RV fairly priced — no edge

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_currency_monitor(self, base: str):
        """Return the per-currency OptionsSignalGenerator for BTC or ETH."""
        from analysis.options_signals import get_options_monitor
        mc = get_options_monitor()
        return mc.get_btc() if base == "BTC" else mc.get_eth()

    def _get_iv(self, base: str) -> Optional[float]:
        """Fetch ATM implied vol (annualized decimal) from Deribit monitor."""
        try:
            gen = self._get_currency_monitor(base)
            iv  = gen.get_iv()   # returns annualized decimal e.g. 0.75
            return float(iv) if iv and iv > 0 else None
        except Exception:
            return None

    def _term_structure_bias(self, base: str) -> float:
        """
        +1.0 if term structure is in contango (near IV < far IV → calm)
        -1.0 if in backwardation (near IV > far IV → fear)
         0.0 if unavailable
        """
        try:
            gen     = self._get_currency_monitor(base)
            signals = gen.get_signals()
            ts      = signals.get("term_structure", {})
            if len(ts) < 2:
                return 0.0
            # Handle both dict {expiry: iv} and list of (expiry, iv) tuples
            ivs = sorted(ts.items() if isinstance(ts, dict) else ts)
            near_iv = ivs[0][1]
            far_iv  = ivs[-1][1]
            if near_iv <= 0:
                return 0.0
            ratio = far_iv / near_iv
            if ratio > 1.05:
                return 1.0    # contango → calm
            if ratio < 0.95:
                return -1.0   # backwardation → fear
            return 0.0
        except Exception:
            return 0.0
