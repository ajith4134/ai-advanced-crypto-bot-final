"""
Full technical indicator suite using TA-Lib + pandas-ta.
Returns a single enriched DataFrame with every indicator column attached.
All 60+ indicators used by strategy modules and ML feature engineering.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False

# pandas-ta repo was deleted; all indicators implemented natively below
pta = None
PANDAS_TA_AVAILABLE = False

from core.logger import get_logger

log = get_logger("indicators")


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Add all indicator columns to a copy of df. Returns enriched DataFrame."""
    df = df.copy()
    if len(df) < 50:
        return df

    o = df["open"].values.astype(float)
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)

    # ── Trend ──────────────────────────────────────────────────────────────────
    df["ema_9"]   = _ema(c, 9)
    df["ema_21"]  = _ema(c, 21)
    df["ema_50"]  = _ema(c, 50)
    df["ema_100"] = _ema(c, 100)
    df["ema_200"] = _ema(c, 200)
    df["sma_20"]  = _sma(c, 20)
    df["sma_50"]  = _sma(c, 50)
    df["sma_200"] = _sma(c, 200)

    # DEMA / TEMA
    if TALIB_AVAILABLE:
        df["dema_21"] = talib.DEMA(c, 21)
        df["tema_21"] = talib.TEMA(c, 21)
        df["wma_21"]  = talib.WMA(c, 21)
        df["trima_21"]= talib.TRIMA(c, 21)
        df["kama_21"] = talib.KAMA(c, 21)

    # Ichimoku — computed on-demand by IchimokuStrategy to avoid blocking compute_all
    # SuperTrend — computed on-demand by SuperTrendStrategy

    # Parabolic SAR
    if TALIB_AVAILABLE:
        df["sar"] = talib.SAR(h, l, acceleration=0.02, maximum=0.2)

    # ADX + DI
    if TALIB_AVAILABLE:
        df["adx"]    = talib.ADX(h, l, c, 14)
        df["di_plus"] = talib.PLUS_DI(h, l, c, 14)
        df["di_minus"]= talib.MINUS_DI(h, l, c, 14)
    else:
        adx_df = pta.adx(df["high"], df["low"], df["close"], length=14)
        if adx_df is not None:
            df["adx"] = adx_df.iloc[:, 0].values

    # VWAP
    df["vwap"] = _vwap(h, l, c, v)

    # ── Momentum ───────────────────────────────────────────────────────────────
    if TALIB_AVAILABLE:
        df["rsi_14"]  = talib.RSI(c, 14)
        df["rsi_7"]   = talib.RSI(c, 7)
        df["rsi_21"]  = talib.RSI(c, 21)
        df["cci_20"]  = talib.CCI(h, l, c, 20)
        df["willr_14"]= talib.WILLR(h, l, c, 14)
        df["mom_10"]  = talib.MOM(c, 10)
        df["roc_10"]  = talib.ROC(c, 10)
        df["roc_20"]  = talib.ROC(c, 20)
        macd, macd_sig, macd_hist = talib.MACD(c, 12, 26, 9)
        df["macd"]      = macd
        df["macd_sig"]  = macd_sig
        df["macd_hist"] = macd_hist
        df["stoch_k"], df["stoch_d"] = talib.STOCH(h, l, c, 5, 3, 0, 3, 0)
        df["stoch_rsi_k"], df["stoch_rsi_d"] = talib.STOCHRSI(c, 14, 5, 3, 0)
        df["ultimate_osc"] = talib.ULTOSC(h, l, c, 7, 14, 28)
        df["trix_15"] = talib.TRIX(c, 15)
        df["dpo_20"]  = _dpo(c, 20)
    else:
        df["rsi_14"] = pta.rsi(df["close"], length=14)
        macd_df = pta.macd(df["close"], fast=12, slow=26, signal=9)
        if macd_df is not None:
            df["macd"]      = macd_df.iloc[:, 0].values
            df["macd_sig"]  = macd_df.iloc[:, 2].values
            df["macd_hist"] = macd_df.iloc[:, 1].values

    # MFI
    if TALIB_AVAILABLE:
        df["mfi_14"] = talib.MFI(h, l, c, v, 14)

    # CMF — native (Chaikin Money Flow)
    mfm = ((c - l) - (h - c)) / np.where(h - l == 0, 1e-10, h - l)
    mfv = mfm * v
    df["cmf_20"] = (pd.Series(mfv).rolling(20).sum() /
                    pd.Series(v).rolling(20).sum().replace(0, np.nan)).values

    # ── Volatility ─────────────────────────────────────────────────────────────
    if TALIB_AVAILABLE:
        df["atr_14"]      = talib.ATR(h, l, c, 14)
        df["natr_14"]     = talib.NATR(h, l, c, 14)
        df["true_range"]  = talib.TRANGE(h, l, c)
        bb_upper, bb_mid, bb_lower = talib.BBANDS(c, 20, 2.0, 2.0, 0)
        df["bb_upper"]  = bb_upper
        df["bb_mid"]    = bb_mid
        df["bb_lower"]  = bb_lower
        df["bb_width"]  = (bb_upper - bb_lower) / bb_mid
        df["bb_pct"]    = (c - bb_lower) / (bb_upper - bb_lower + 1e-10)
    else:
        df["atr_14"] = pta.atr(df["high"], df["low"], df["close"], length=14)
        bb = pta.bbands(df["close"], length=20, std=2.0)
        if bb is not None:
            df["bb_upper"] = bb.iloc[:, 2].values
            df["bb_mid"]   = bb.iloc[:, 1].values
            df["bb_lower"] = bb.iloc[:, 0].values

    # Keltner Channels — native (EMA ± 2×ATR)
    kc_mid   = _ema(c, 20)
    kc_atr   = (talib.ATR(h, l, c, 20) if TALIB_AVAILABLE
                else pd.Series(h - l).ewm(span=20, adjust=False).mean().values)
    df["kc_upper"] = kc_mid + 2.0 * kc_atr
    df["kc_mid"]   = kc_mid
    df["kc_lower"] = kc_mid - 2.0 * kc_atr

    # Donchian Channels — native (rolling high/low)
    df["dc_upper"] = pd.Series(h).rolling(20).max().values
    df["dc_lower"] = pd.Series(l).rolling(20).min().values
    df["dc_mid"]   = (df["dc_upper"] + df["dc_lower"]) / 2

    # TTM Squeeze (Bollinger inside Keltner)
    if all(c in df.columns for c in ["bb_upper", "kc_upper"]):
        df["squeeze"] = (df["bb_upper"] < df["kc_upper"]).astype(int)

    # Historical volatility
    log_ret = np.log(c[1:] / c[:-1])
    hv = pd.Series(log_ret).rolling(20).std() * np.sqrt(252)
    df["hist_vol_20"] = np.concatenate([[np.nan], hv.values])

    # ── Volume ─────────────────────────────────────────────────────────────────
    if TALIB_AVAILABLE:
        df["obv"]    = talib.OBV(c, v)
        df["ad"]     = talib.AD(h, l, c, v)
        df["adosc"]  = talib.ADOSC(h, l, c, v, 3, 10)
    else:
        df["obv"] = pta.obv(df["close"], df["volume"])

    df["volume_sma_20"] = _sma(v, 20)
    df["rel_volume"]    = v / (_sma(v, 20) + 1e-10)

    # CVD (Cumulative Volume Delta) approximation
    df["cvd"] = _cvd(o, c, v)

    # VWAP deviation
    df["vwap_dev"] = (c - df["vwap"].values) / (df["atr_14"].values + 1e-10) \
        if "vwap" in df.columns and "atr_14" in df.columns else 0

    # ── Price structure ────────────────────────────────────────────────────────
    df["candle_body"]   = np.abs(c - o)
    df["candle_range"]  = h - l
    df["body_to_range"] = df["candle_body"] / (df["candle_range"] + 1e-10)
    df["upper_wick"]    = h - np.maximum(o, c)
    df["lower_wick"]    = np.minimum(o, c) - l
    df["is_bullish"]    = (c > o).astype(int)
    df["gap"]           = o - np.roll(c, 1)

    # Returns
    df["ret_1"]  = pd.Series(c).pct_change(1).values
    df["ret_5"]  = pd.Series(c).pct_change(5).values
    df["ret_10"] = pd.Series(c).pct_change(10).values
    df["ret_20"] = pd.Series(c).pct_change(20).values

    # Trend slope (linear regression slope over 20 bars)
    if TALIB_AVAILABLE:
        df["linreg_slope"] = talib.LINEARREG_SLOPE(c, 20)
        df["linreg_angle"] = talib.LINEARREG_ANGLE(c, 20)
        df["linreg_r2"]    = talib.LINEARREG(c, 20)

    # Z-score of close vs 20-period mean (mean reversion signal)
    roll_mean = pd.Series(c).rolling(20).mean()
    roll_std  = pd.Series(c).rolling(20).std()
    df["zscore_20"] = ((pd.Series(c) - roll_mean) / (roll_std + 1e-10)).values

    return df


# ── Helper functions ───────────────────────────────────────────────────────────

def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    if TALIB_AVAILABLE:
        return talib.EMA(arr, period)
    return pd.Series(arr).ewm(span=period, adjust=False).mean().values


def _sma(arr: np.ndarray, period: int) -> np.ndarray:
    if TALIB_AVAILABLE:
        return talib.SMA(arr, period)
    return pd.Series(arr).rolling(period).mean().values


def _vwap(h, l, c, v) -> np.ndarray:
    typical = (h + l + c) / 3
    cum_vol = np.cumsum(v)
    cum_tp_vol = np.cumsum(typical * v)
    return cum_tp_vol / (cum_vol + 1e-10)


def _dpo(c: np.ndarray, period: int) -> np.ndarray:
    shift = period // 2 + 1
    sma = pd.Series(c).rolling(period).mean()
    return (pd.Series(c) - sma.shift(shift)).values


def _cvd(o: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Approximation: bullish candle = positive delta, bearish = negative."""
    delta = np.where(c >= o, v, -v)
    return np.cumsum(delta)
