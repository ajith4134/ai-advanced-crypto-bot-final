"""
Statistical Pairs Trading — Cointegration-Based Mean Reversion
===============================================================
Market-neutral strategy that trades the spread between two cointegrated
crypto assets. When the spread widens beyond its historical norm, short
the outperformer and long the underperformer — profit when it reverts.

Why cointegration (not just correlation):
  - BTC and ETH are highly correlated (both go up in bull markets)
  - But they are also COINTEGRATED — their prices share a long-run
    equilibrium relationship that pulls them back together when they diverge
  - Correlation: two series move together
  - Cointegration: two series are pulled toward each other by a common force

Mathematical foundation:
  If X and Y are cointegrated: Y = α + β*X + ε
  where ε is stationary (mean-reverting) even though X and Y individually aren't
  β = hedge ratio (how much X to hold per unit of Y)
  Spread = Y - β*X (this is what we trade)

Trading logic:
  1. Find cointegrated pairs using Engle-Granger test
  2. Estimate hedge ratio β using OLS (or Kalman Filter for dynamic β)
  3. Compute normalized spread = (spread - mean) / std = z-score
  4. Entry: z > +2σ → short Y, long X (spread too wide, will narrow)
  5. Entry: z < -2σ → long Y, short X (spread too narrow, will widen)
  6. Exit: z crosses 0 (spread reverted to mean)
  7. Stop: z > ±4σ (cointegration may have broken)

Known cointegrated pairs in crypto:
  - BTC/ETH (strongest, most liquid)
  - SOL/AVAX (L1 competitors)
  - LINK/BAND (oracle tokens)
  - UNI/AAVE (DeFi blue chips)
  - BNB/HTX (exchange tokens)
  - 1000SHIB/PEPE (meme coins)

Dynamic hedge ratio (Kalman Filter):
  Unlike static OLS, the Kalman Filter updates β in real-time as the
  cointegration relationship evolves. Critical for crypto where relationships
  shift with market regimes.
"""
import numpy as np
import pandas as pd
import threading
import time
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
from pathlib import Path
import json

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("pairs_trading")

_PAIRS_DIR = Path("storage/pairs_analysis")
_PAIRS_DIR.mkdir(parents=True, exist_ok=True)

try:
    from statsmodels.tsa.stattools import coint, adfuller
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
    _STATSMODELS = True
except ImportError:
    _STATSMODELS = False
    log.warning("statsmodels not installed — cointegration tests disabled")


# ── Known Crypto Pairs ────────────────────────────────────────────────────────

KNOWN_PAIRS = [
    ("BTCUSDT",  "ETHUSDT"),
    ("SOLUSDT",  "AVAXUSDT"),
    ("UNIUSDT",  "AAVEUSDT"),
    ("BNBUSDT",  "OPUSDT"),
    ("DOGEUSDT", "SHIBUSDT"),
    ("ATOMUSDT", "DOTUSDT"),
    ("XRPUSDT",  "XLMUSDT"),
    ("ADAUSDT",  "DOTUSDT"),
    ("LTCUSDT",  "BCHUSDT"),
]


# ── Cointegration Tester ──────────────────────────────────────────────────────

class CointegrationTester:
    """
    Tests pairs of crypto assets for cointegration.
    Uses Engle-Granger two-step method:
      1. Regress Y on X → estimate residuals
      2. Test residuals for stationarity (ADF test)
      If residuals are stationary → pair is cointegrated
    """

    def __init__(self, significance: float = 0.05):
        self.significance = significance

    def test_pair(self, y: pd.Series, x: pd.Series,
                   name_y: str = "Y", name_x: str = "X") -> Dict:
        """
        Test if series Y and X are cointegrated.
        Returns dict with: is_cointegrated, p_value, hedge_ratio, half_life
        """
        if not _STATSMODELS:
            return self._simple_correlation_test(y, x, name_y, name_x)

        try:
            # Align series
            df   = pd.DataFrame({"y": y, "x": x}).dropna()
            if len(df) < 60:
                return {"is_cointegrated": False, "reason": "insufficient_data",
                        "name_y": name_y, "name_x": name_x}

            y_clean = df["y"].values
            x_clean = df["x"].values

            # Engle-Granger cointegration test
            coint_stat, p_value, crit_values = coint(y_clean, x_clean)

            # Estimate hedge ratio via OLS
            X_const    = add_constant(x_clean)
            ols_result = OLS(y_clean, X_const).fit()
            hedge_ratio = float(ols_result.params[1])
            alpha       = float(ols_result.params[0])

            # Compute spread and half-life of mean reversion
            spread     = y_clean - hedge_ratio * x_clean - alpha
            half_life  = self._compute_half_life(spread)

            # ADF test on spread for additional confirmation
            adf_stat, adf_pval, *_ = adfuller(spread, maxlag=5)

            is_cointegrated = (p_value < self.significance and
                               half_life > 1 and half_life < 200)

            return {
                "is_cointegrated": is_cointegrated,
                "coint_p_value":   float(p_value),
                "adf_p_value":     float(adf_pval),
                "hedge_ratio":     hedge_ratio,
                "alpha":           alpha,
                "half_life":       half_life,
                "spread_mean":     float(np.mean(spread)),
                "spread_std":      float(np.std(spread)),
                "name_y":          name_y,
                "name_x":          name_x,
                "n_obs":           len(df),
                "coint_stat":      float(coint_stat),
                "interpretation": (
                    f"{name_y}/{name_x} cointegrated (p={p_value:.3f}, "
                    f"half-life={half_life:.1f} bars)"
                    if is_cointegrated else
                    f"{name_y}/{name_x} NOT cointegrated (p={p_value:.3f})"
                ),
            }

        except Exception as e:
            log.debug(f"Cointegration test error {name_y}/{name_x}: {e}")
            return {"is_cointegrated": False, "error": str(e),
                    "name_y": name_y, "name_x": name_x}

    def _simple_correlation_test(self, y: pd.Series, x: pd.Series,
                                   name_y: str, name_x: str) -> Dict:
        """Fallback when statsmodels not available: use correlation proxy."""
        try:
            df = pd.DataFrame({"y": y, "x": x}).dropna()
            if len(df) < 30:
                return {"is_cointegrated": False}
            corr    = float(df["y"].corr(df["x"]))
            hedge   = float(np.cov(df["y"], df["x"])[0, 1] / np.var(df["x"]))
            spread  = (df["y"] - hedge * df["x"]).values
            hl      = self._compute_half_life(spread)
            return {
                "is_cointegrated": abs(corr) > 0.85 and hl < 100,
                "coint_p_value":   1.0 - abs(corr),
                "hedge_ratio":     hedge,
                "half_life":       hl,
                "spread_mean":     float(np.mean(spread)),
                "spread_std":      float(np.std(spread)),
                "name_y": name_y, "name_x": name_x,
            }
        except Exception:
            return {"is_cointegrated": False, "name_y": name_y, "name_x": name_x}

    def _compute_half_life(self, spread: np.ndarray) -> float:
        """
        Compute the half-life of mean reversion using AR(1) regression.
        Half-life = -log(2) / log(ρ) where ρ is the AR coefficient.
        Lower = faster reversion = better for trading.
        """
        try:
            spread_lag  = spread[:-1]
            spread_diff = np.diff(spread)
            beta = float(np.cov(spread_diff, spread_lag)[0, 1] /
                         np.var(spread_lag))
            half_life = -np.log(2) / np.log(1 + beta)
            return float(np.clip(half_life, 1, 500))
        except Exception:
            return 50.0


# ── Kalman Filter Hedge Ratio ─────────────────────────────────────────────────

class KalmanHedgeRatio:
    """
    Dynamic hedge ratio estimation using Kalman Filter.
    Unlike static OLS, the hedge ratio β(t) updates at each bar.
    Critical for crypto where BTC/ETH relationship changes with regimes.

    State: [β(t), α(t)]  (slope and intercept)
    Observation: Y(t) = β(t)*X(t) + α(t) + ε(t)
    """

    def __init__(self, delta: float = 1e-4, noise_obs: float = 1e-3):
        """
        delta:     process noise — how fast β can change (higher = more adaptive)
        noise_obs: observation noise variance
        """
        self._delta     = delta
        self._R         = noise_obs
        self._P         = np.eye(2)        # state covariance
        self._theta     = np.array([1.0, 0.0])  # [beta, alpha]
        self._initialized = False

    def update(self, y: float, x: float) -> Tuple[float, float]:
        """
        Update Kalman Filter with new observation.
        Returns (beta, alpha) — current hedge ratio and intercept.
        """
        F = np.array([[x, 1.0]])   # observation matrix [x, 1]
        Q = self._delta * np.eye(2)

        # Predict
        self._P = self._P + Q

        # Update
        S      = float(F @ self._P @ F.T) + self._R
        K      = self._P @ F.T / S
        y_hat  = float(F @ self._theta)
        innov  = y - y_hat

        self._theta = self._theta + (K.flatten() * innov)
        self._P     = (np.eye(2) - K @ F) @ self._P
        self._initialized = True

        return float(self._theta[0]), float(self._theta[1])

    def update_series(self, y_series: pd.Series,
                       x_series: pd.Series) -> pd.DataFrame:
        """Update with full series, return dynamic hedge ratios."""
        betas, alphas = [], []
        for y_val, x_val in zip(y_series, x_series):
            b, a = self.update(float(y_val), float(x_val))
            betas.append(b)
            alphas.append(a)
        return pd.DataFrame({"beta": betas, "alpha": alphas},
                             index=y_series.index)

    def reset(self) -> None:
        self._P     = np.eye(2)
        self._theta = np.array([1.0, 0.0])


# ── Spread Calculator ─────────────────────────────────────────────────────────

class SpreadCalculator:
    """
    Computes and normalizes the spread between two cointegrated assets.
    Spread = log(Y) - β*log(X) - α
    Z-score = (spread - mean) / std
    """

    def __init__(self, use_log: bool = True, window: int = 60):
        self.use_log = use_log
        self.window  = window

    def compute_spread(self, y: pd.Series, x: pd.Series,
                        hedge_ratio: float, alpha: float = 0.0,
                        dynamic_betas: pd.Series = None) -> pd.Series:
        """Compute raw spread series."""
        if self.use_log:
            y_t = np.log(y.clip(lower=1e-8))
            x_t = np.log(x.clip(lower=1e-8))
        else:
            y_t = y
            x_t = x

        if dynamic_betas is not None:
            spread = y_t - dynamic_betas * x_t
        else:
            spread = y_t - hedge_ratio * x_t - alpha

        return spread

    def compute_zscore(self, spread: pd.Series,
                        window: int = None) -> pd.Series:
        """Normalize spread to z-score using rolling statistics."""
        w    = window or self.window
        mean = spread.rolling(w).mean()
        std  = spread.rolling(w).std()
        return ((spread - mean) / (std + 1e-8)).clip(-5, 5)

    def current_zscore(self, y: pd.Series, x: pd.Series,
                        hedge_ratio: float, alpha: float = 0.0,
                        window: int = None) -> float:
        """Compute current z-score for a pair."""
        spread  = self.compute_spread(y, x, hedge_ratio, alpha)
        zscores = self.compute_zscore(spread, window)
        return float(zscores.iloc[-1]) if not zscores.empty else 0.0


# ── Pairs Trading Strategy ────────────────────────────────────────────────────

class PairsTradingStrategy:
    """
    Full statistical pairs trading strategy.

    For each known pair:
    1. Fetch price history
    2. Test cointegration
    3. Compute dynamic hedge ratio (Kalman)
    4. Monitor z-score in real-time
    5. Signal when z-score exceeds entry threshold
    6. Generate two-sided trade: short Y + long X (or vice versa)
    """

    def __init__(self,
                 entry_z:  float = 2.0,
                 exit_z:   float = 0.5,
                 stop_z:   float = 4.0,
                 window:   int   = 60,
                 use_kalman: bool = True):
        self.entry_z    = entry_z
        self.exit_z     = exit_z
        self.stop_z     = stop_z
        self.window     = window
        self.use_kalman = use_kalman

        self._tester    = CointegrationTester()
        self._spread_c  = SpreadCalculator(use_log=True, window=window)
        self._kalman:   Dict[str, KalmanHedgeRatio] = {}

        # Cache cointegration results (expensive to compute every bar)
        self._coint_cache: Dict[str, Dict] = {}
        self._cache_expiry: Dict[str, float] = {}
        self._cache_ttl = 3600   # 1 hour

        self._active_pairs: Dict[str, Dict] = {}   # pair_key → pair info
        self._lock = threading.Lock()

    def analyze_pair(self, sym_y: str, sym_x: str,
                      prices_y: pd.Series,
                      prices_x: pd.Series) -> Dict:
        """
        Full analysis of a trading pair.
        Returns current z-score, signal, and pair metadata.
        """
        pair_key = f"{sym_y}_{sym_x}"

        # Check cache
        now = time.time()
        if (pair_key in self._coint_cache and
                now - self._cache_expiry.get(pair_key, 0) < self._cache_ttl):
            coint_info = self._coint_cache[pair_key]
        else:
            coint_info = self._tester.test_pair(
                prices_y, prices_x, sym_y, sym_x)
            self._coint_cache[pair_key]  = coint_info
            self._cache_expiry[pair_key] = now

        if not coint_info.get("is_cointegrated", False):
            return {"is_cointegrated": False, "pair": pair_key,
                    "z_score": 0.0, "signal": 0}

        hedge_ratio = coint_info.get("hedge_ratio", 1.0)
        alpha       = coint_info.get("alpha", 0.0)
        half_life   = coint_info.get("half_life", 30.0)

        # Dynamic hedge ratio via Kalman Filter
        if self.use_kalman:
            if pair_key not in self._kalman:
                self._kalman[pair_key] = KalmanHedgeRatio(delta=1e-4)
            kf = self._kalman[pair_key]
            # Update Kalman with recent prices
            recent_n = min(100, len(prices_y))
            kf_results = kf.update_series(
                np.log(prices_y.tail(recent_n).clip(lower=1e-8)),
                np.log(prices_x.tail(recent_n).clip(lower=1e-8))
            )
            dynamic_beta = kf_results["beta"]
            spread = self._spread_c.compute_spread(
                prices_y, prices_x, hedge_ratio, alpha,
                dynamic_betas=dynamic_beta.reindex(prices_y.index))
        else:
            spread = self._spread_c.compute_spread(
                prices_y, prices_x, hedge_ratio, alpha)

        zscore = self._spread_c.compute_zscore(spread, self.window)
        current_z = float(zscore.iloc[-1]) if not zscore.empty else 0.0

        # Generate signal
        signal = 0
        if current_z >  self.entry_z:
            signal = -1   # spread too wide: short Y, long X
        elif current_z < -self.entry_z:
            signal = 1    # spread too narrow: long Y, short X

        # Stop loss signal
        if abs(current_z) > self.stop_z:
            signal = 0    # relationship may have broken — don't trade

        # Exit signal (for open positions)
        is_exit = abs(current_z) < self.exit_z

        return {
            "is_cointegrated":   True,
            "pair":              pair_key,
            "sym_y":             sym_y,
            "sym_x":             sym_x,
            "z_score":           current_z,
            "signal":            signal,
            "is_exit":           is_exit,
            "hedge_ratio":       hedge_ratio,
            "half_life":         half_life,
            "spread_mean":       coint_info.get("spread_mean", 0.0),
            "spread_std":        coint_info.get("spread_std", 1.0),
            "coint_p_value":     coint_info.get("coint_p_value", 1.0),
            "price_y":           float(prices_y.iloc[-1]),
            "price_x":           float(prices_x.iloc[-1]),
            "interpretation": (
                f"Z={current_z:.2f}: "
                f"{'SHORT ' + sym_y + ' / LONG ' + sym_x if signal == -1 else ''}"
                f"{'LONG ' + sym_y + ' / SHORT ' + sym_x if signal == 1 else ''}"
                f"{'NEUTRAL' if signal == 0 else ''} "
                f"(half-life={half_life:.0f} bars)"
            ),
        }

    def scan_all_pairs(self, price_data: Dict[str, pd.Series]) -> List[Dict]:
        """
        Scan all known pairs for opportunities.
        price_data: dict of symbol → price series
        Returns list of opportunities sorted by |z-score|.
        """
        opportunities = []
        for sym_y, sym_x in KNOWN_PAIRS:
            if sym_y not in price_data or sym_x not in price_data:
                continue
            try:
                result = self.analyze_pair(
                    sym_y, sym_x,
                    price_data[sym_y], price_data[sym_x])
                if result.get("is_cointegrated") and result.get("signal", 0) != 0:
                    opportunities.append(result)
            except Exception as e:
                log.debug(f"Pair {sym_y}/{sym_x} error: {e}")

        return sorted(opportunities,
                       key=lambda r: abs(r.get("z_score", 0)), reverse=True)

    def get_pair_signal(self, sym_y: str, sym_x: str,
                         price_data: Dict[str, pd.Series]) -> Dict:
        """Get signal for a specific pair."""
        if sym_y not in price_data or sym_x not in price_data:
            return {"signal": 0, "z_score": 0.0}
        return self.analyze_pair(sym_y, sym_x,
                                  price_data[sym_y], price_data[sym_x])


# ── Pairs Trading Monitor ─────────────────────────────────────────────────────

class PairsTradingMonitor:
    """
    Background monitor that:
    1. Fetches price data for all known pairs
    2. Runs cointegration analysis
    3. Identifies active opportunities
    4. Provides signals to the strategy selector
    """

    def __init__(self):
        self._strategy    = PairsTradingStrategy(
            entry_z=2.0, exit_z=0.5, stop_z=4.0, window=60, use_kalman=True)
        self._price_cache: Dict[str, pd.Series] = {}
        self._opportunities: List[Dict] = []
        self._coint_results: Dict[str, Dict] = {}
        self._running     = False
        self._thread:     Optional[threading.Thread] = None
        self._lock        = threading.Lock()

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._monitor_loop, daemon=True, name="pairs-monitor")
        self._thread.start()
        log.info("Pairs trading monitor started")

    def stop(self) -> None:
        self._running = False

    def _monitor_loop(self) -> None:
        while self._running:
            try:
                self._fetch_prices()
                self._run_analysis()
            except Exception as e:
                log.debug(f"Pairs monitor loop error: {e}")
            time.sleep(300)   # every 5 minutes

    def _fetch_prices(self) -> None:
        """Fetch price history for all symbols in known pairs."""
        from data.market_data import get_ohlcv
        symbols = set()
        for sym_y, sym_x in KNOWN_PAIRS:
            symbols.add(sym_y)
            symbols.add(sym_x)

        for sym in symbols:
            try:
                df = get_ohlcv(sym, "1h", limit=120, futures=True)
                if df is not None and len(df) >= 60:
                    with self._lock:
                        self._price_cache[sym] = df["close"]
            except Exception:
                pass

    def _run_analysis(self) -> None:
        """Run cointegration analysis on all known pairs."""
        with self._lock:
            price_data = dict(self._price_cache)

        opps = self._strategy.scan_all_pairs(price_data)
        with self._lock:
            self._opportunities = opps

        if opps:
            log.info(f"Pairs trading: {len(opps)} opportunities. "
                     f"Best: {opps[0]['pair']} z={opps[0]['z_score']:.2f}")

    def get_opportunities(self) -> List[Dict]:
        with self._lock:
            return list(self._opportunities)

    def get_signal_for_symbol(self, symbol: str) -> Optional[Dict]:
        """
        Check if `symbol` is part of any active pair opportunity.
        Returns the signal if found.
        """
        with self._lock:
            opps = list(self._opportunities)

        for opp in opps:
            if opp.get("sym_y") == symbol or opp.get("sym_x") == symbol:
                return opp
        return None

    def get_status(self) -> Dict:
        with self._lock:
            opps  = list(self._opportunities)
            cached = len(self._price_cache)
        return {
            "pairs_tracked":       len(KNOWN_PAIRS),
            "prices_cached":       cached,
            "active_opportunities": len(opps),
            "top_opportunity":     (opps[0]["interpretation"] if opps else "None"),
            "running":             self._running,
        }


# ── Module singleton ──────────────────────────────────────────────────────────

_pairs_monitor: Optional[PairsTradingMonitor] = None
_pairs_lock = threading.Lock()


def get_pairs_monitor() -> PairsTradingMonitor:
    global _pairs_monitor
    with _pairs_lock:
        if _pairs_monitor is None:
            _pairs_monitor = PairsTradingMonitor()
    return _pairs_monitor
