"""
ML Feature Engineering Pipeline.

Builds a rich feature vector from:
  - All technical indicators (100+ columns)
  - Signal processing outputs (Kalman, Wavelet, Fourier cycles, RQA)
  - Multi-timeframe features (1m, 5m, 15m, 1h, 4h, 1d alignment)
  - Order book microstructure features
  - Futures-specific: funding rate, OI, long/short ratio
  - Sentiment composite score
  - Time features (hour, day-of-week, session)
  - Pattern detection one-hot encoding
  - Rolling statistics at multiple windows
  - Feature normalization and selection
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import mutual_info_classif
import joblib
from pathlib import Path

from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe, get_hmm
from analysis.patterns import get_all_patterns, detect_support_resistance
from data.market_data import get_multi_timeframe, get_futures_extras, get_orderbook_features
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("features")

_SCALER_PATH = Path("storage/models/feature_scaler.pkl")
_scaler: Optional[RobustScaler] = None
_feature_names: List[str] = []


def build_feature_vector(symbol: str, primary_df: pd.DataFrame,
                          mtf_data: Optional[Dict[str, pd.DataFrame]] = None,
                          extras: Optional[Dict] = None,
                          sentiment_score: float = 0.0) -> Optional[np.ndarray]:
    """
    Build a complete feature vector for one symbol at the current moment.
    Returns 1D numpy array ready for model inference or training.
    """
    if primary_df is None or len(primary_df) < 50:
        return None

    features = {}

    # ── Enriched primary dataframe ─────────────────────────────────────────
    df = compute_all(primary_df)
    df = enrich_dataframe(df)

    if len(df) < 2:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(last["close"])

    # ── Price action features ──────────────────────────────────────────────
    for col in ["ret_1", "ret_5", "ret_10", "ret_20",
                "candle_body", "candle_range", "body_to_range",
                "upper_wick", "lower_wick", "is_bullish", "gap"]:
        features[col] = float(last.get(col, 0) or 0)

    # ── Trend features ─────────────────────────────────────────────────────
    for col in ["ema_9", "ema_21", "ema_50", "ema_100", "ema_200",
                "sma_20", "sma_50", "adx", "di_plus", "di_minus"]:
        val = float(last.get(col, 0) or 0)
        features[f"{col}_norm"] = (close - val) / (close + 1e-10)

    # EMA alignment score (-1 to 1)
    ema_cols = ["ema_9", "ema_21", "ema_50", "ema_100", "ema_200"]
    ema_vals = [float(last.get(c, close) or close) for c in ema_cols]
    features["ema_alignment"] = np.mean([1 if close > e else -1 for e in ema_vals])
    features["ema_9_21_cross"] = float(last.get("ema_9", 0)) - float(last.get("ema_21", 0))

    # ADX
    features["adx"] = float(last.get("adx", 0) or 0)
    features["adx_prev"] = float(prev.get("adx", 0) or 0)
    features["adx_trend"] = features["adx"] - features["adx_prev"]

    # Ichimoku
    for col in [c for c in df.columns if c.startswith("ichi_")]:
        val = float(last.get(col, 0) or 0)
        features[f"{col}_norm"] = (close - val) / (close + 1e-10)

    # SuperTrend
    for col in [c for c in df.columns if c.startswith("supertrend_")]:
        features[col] = float(last.get(col, 0) or 0)

    # VWAP deviation
    features["vwap_dev"] = float(last.get("vwap_dev", 0) or 0)

    # ── Momentum features ──────────────────────────────────────────────────
    for col in ["rsi_14", "rsi_7", "rsi_21", "cci_20", "willr_14",
                "mom_10", "roc_10", "roc_20", "mfi_14", "cmf_20",
                "macd", "macd_sig", "macd_hist",
                "stoch_k", "stoch_d", "ultimate_osc"]:
        features[col] = float(last.get(col, 0) or 0)

    # RSI slope
    if len(df) >= 5:
        rsi_series = df["rsi_14"].dropna().values
        if len(rsi_series) >= 5:
            features["rsi_slope"] = float(np.polyfit(range(5), rsi_series[-5:], 1)[0])
        else:
            features["rsi_slope"] = 0.0
    features["rsi_overbought"] = float(features.get("rsi_14", 50) > 70)
    features["rsi_oversold"]   = float(features.get("rsi_14", 50) < 30)

    # MACD crossover
    features["macd_cross_up"]   = float(float(last.get("macd_hist", 0) or 0) > 0
                                          and float(prev.get("macd_hist", 0) or 0) <= 0)
    features["macd_cross_down"] = float(float(last.get("macd_hist", 0) or 0) < 0
                                          and float(prev.get("macd_hist", 0) or 0) >= 0)

    # ── Volatility features ────────────────────────────────────────────────
    for col in ["atr_14", "natr_14", "bb_width", "bb_pct", "hist_vol_20",
                "squeeze"]:
        features[col] = float(last.get(col, 0) or 0)

    # ATR normalized to price
    atr = float(last.get("atr_14", 0) or 0)
    features["atr_pct"] = atr / close if close > 0 else 0

    # Bollinger position
    bb_upper = float(last.get("bb_upper", close) or close)
    bb_lower = float(last.get("bb_lower", close) or close)
    bb_range = bb_upper - bb_lower
    features["bb_position"] = (close - bb_lower) / (bb_range + 1e-10)

    # ── Volume features ────────────────────────────────────────────────────
    for col in ["rel_volume", "obv", "cvd"]:
        features[col] = float(last.get(col, 0) or 0)

    # OBV slope (5 bars)
    if "obv" in df.columns and len(df) >= 5:
        obv_vals = df["obv"].dropna().values
        if len(obv_vals) >= 5:
            features["obv_slope"] = float(np.polyfit(range(5), obv_vals[-5:], 1)[0])
        else:
            features["obv_slope"] = 0.0

    # Volume vs SMA
    features["vol_vs_sma"] = float(last.get("rel_volume", 1) or 1)

    # ── Kalman filter features ─────────────────────────────────────────────
    features["kalman_velocity"] = float(last.get("kalman_velocity", 0) or 0)
    features["kalman_signal"]   = float(last.get("kalman_signal", 0) or 0)
    kalman_price = float(last.get("kalman_price", close) or close)
    features["kalman_dev"] = (close - kalman_price) / (close + 1e-10)

    # ── Wavelet features ───────────────────────────────────────────────────
    features["wavelet_volatility"] = float(last.get("wavelet_volatility", 0) or 0)
    wavelet_denoised = float(last.get("wavelet_denoised", close) or close)
    features["wavelet_dev"] = (close - wavelet_denoised) / (close + 1e-10)
    wavelet_trend = float(last.get("wavelet_trend", close) or close)
    features["wavelet_trend_dir"] = float(np.sign(close - wavelet_trend))

    # ── Fourier cycle features ─────────────────────────────────────────────
    for i in range(1, 4):
        features[f"cycle_{i}_period"] = float(last.get(f"cycle_{i}_period", 0) or 0)
        features[f"cycle_{i}_amp"]    = float(last.get(f"cycle_{i}_amp", 0) or 0)

    # ── RQA features ──────────────────────────────────────────────────────
    features["rqa_det"] = float(last.get("rqa_det", 0) or 0)
    features["rqa_lam"] = float(last.get("rqa_lam", 0) or 0)

    # ── Z-score / mean reversion ───────────────────────────────────────────
    features["zscore_20"] = float(last.get("zscore_20", 0) or 0)

    # ── Multi-timeframe features ───────────────────────────────────────────
    if mtf_data:
        features.update(_extract_mtf_features(mtf_data))

    # ── Futures extras ─────────────────────────────────────────────────────
    if extras:
        features["funding_rate"]   = float(extras.get("funding_rate", 0))
        features["funding_accel"]  = float(extras.get("funding_accel", 0))
        features["open_interest"]  = float(extras.get("open_interest", 0))
        features["oi_velocity"]    = float(extras.get("oi_velocity", 0))
        features["ls_ratio"]       = float(extras.get("long_short_ratio", 1.0))
        features["long_account"]   = float(extras.get("long_account", 0.5))
        features["short_account"]  = float(extras.get("short_account", 0.5))
        features["crowd_bias"]     = features["long_account"] - 0.5  # positive = crowded long
    else:
        for k in ["funding_rate", "funding_accel", "open_interest", "oi_velocity",
                  "ls_ratio", "long_account", "short_account", "crowd_bias"]:
            features[k] = 0.0

    # ── Order book features ────────────────────────────────────────────────
    try:
        ob = get_orderbook_features(symbol)
        features["ob_imbalance"] = float(ob.get("ob_imbalance", 0))
        features["spread_pct"]   = float(ob.get("spread_pct", 0))
        features["bid_wall"]     = float(ob.get("bid_wall", False))
        features["ask_wall"]     = float(ob.get("ask_wall", False))
    except Exception:
        features["ob_imbalance"] = 0.0
        features["spread_pct"]   = 0.0
        features["bid_wall"]     = 0.0
        features["ask_wall"]     = 0.0

    # ── Tick-level microstructure features (from aggTrade database) ──────────
    try:
        from data.tick_database import get_tick_query
        tq = get_tick_query()
        features["tick_imbalance_1m"] = tq.get_trade_imbalance(symbol, 60_000)
        features["tick_imbalance_5m"] = tq.get_trade_imbalance(symbol, 300_000)
        features["tick_cvd_1m"]       = float(np.tanh(tq.get_cvd(symbol, 60_000)  / 1000))
        features["tick_cvd_5m"]       = float(np.tanh(tq.get_cvd(symbol, 300_000) / 5000))
    except Exception:
        features["tick_imbalance_1m"] = 0.0
        features["tick_imbalance_5m"] = 0.0
        features["tick_cvd_1m"]       = 0.0
        features["tick_cvd_5m"]       = 0.0

    # ── Sentiment ──────────────────────────────────────────────────────────
    features["sentiment_score"] = float(sentiment_score)

    # ── Time features ──────────────────────────────────────────────────────
    now = pd.Timestamp.utcnow()
    features["hour_sin"]    = float(np.sin(2 * np.pi * now.hour / 24))
    features["hour_cos"]    = float(np.cos(2 * np.pi * now.hour / 24))
    features["dow_sin"]     = float(np.sin(2 * np.pi * now.dayofweek / 7))
    features["dow_cos"]     = float(np.cos(2 * np.pi * now.dayofweek / 7))
    features["is_asian_session"]   = float(1 <= now.hour <= 8)
    features["is_london_session"]  = float(8 <= now.hour <= 16)
    features["is_us_session"]      = float(13 <= now.hour <= 21)
    features["session_overlap"]    = float(13 <= now.hour <= 16)

    # ── Rolling statistics (multi-window) ──────────────────────────────────
    close_series = df["close"].values.astype(float)
    for window in [5, 10, 20, 50]:
        if len(close_series) >= window:
            features[f"price_vs_max_{window}"] = close / (np.max(close_series[-window:]) + 1e-10)
            features[f"price_vs_min_{window}"] = close / (np.min(close_series[-window:]) + 1e-10)
            features[f"std_ratio_{window}"]    = float(np.std(close_series[-window:]) / (close + 1e-10))

    # ── Pattern features (one-hot key signals) ─────────────────────────────
    try:
        patterns = get_all_patterns(df.tail(30))
        cs = patterns.get("candlestick", {})
        features["has_bullish_pattern"] = float(any(v > 0 for v in cs.values()))
        features["has_bearish_pattern"] = float(any(v < 0 for v in cs.values()))
        features["pattern_count"]       = float(len(cs))
        features["bullish_pattern_count"] = float(sum(1 for v in cs.values() if v > 0))
        features["bearish_pattern_count"] = float(sum(1 for v in cs.values() if v < 0))

        chart = patterns.get("chart", [])
        features["chart_bullish"] = float(any(p["direction"] == "bullish" for p in chart))
        features["chart_bearish"] = float(any(p["direction"] == "bearish" for p in chart))
        features["chart_strength"] = float(max((p["strength"] for p in chart), default=0))

        harmonic = patterns.get("harmonic", [])
        features["harmonic_bullish"] = float(any(p["direction"] == "bullish" for p in harmonic))
        features["harmonic_bearish"] = float(any(p["direction"] == "bearish" for p in harmonic))

        wyckoff = patterns.get("wyckoff")
        features["wyckoff_markup"]      = float(wyckoff == "markup")
        features["wyckoff_accumulation"]= float(wyckoff == "accumulation")
        features["wyckoff_distribution"]= float(wyckoff == "distribution")

        ew = patterns.get("elliott_wave") or {}
        features["elliott_bullish"] = float(ew.get("wave") == "impulse_bullish")
        features["elliott_bearish"] = float(ew.get("wave") == "impulse_bearish")

        levels = patterns.get("levels", {})
        supports    = levels.get("support", [])
        resistances = levels.get("resistance", [])
        features["near_support"]    = float(bool(supports and abs(close - supports[0]) / close < 0.005))
        features["near_resistance"] = float(bool(resistances and abs(close - resistances[0]) / close < 0.005))
    except Exception as e:
        log.debug(f"Pattern feature error: {e}")
        for k in ["has_bullish_pattern", "has_bearish_pattern", "pattern_count",
                  "bullish_pattern_count", "bearish_pattern_count",
                  "chart_bullish", "chart_bearish", "chart_strength",
                  "harmonic_bullish", "harmonic_bearish",
                  "wyckoff_markup", "wyckoff_accumulation", "wyckoff_distribution",
                  "elliott_bullish", "elliott_bearish",
                  "near_support", "near_resistance"]:
            features[k] = 0.0

    # ── Market regime ──────────────────────────────────────────────────────
    hmm = get_hmm()
    if hmm.is_trained:
        regime, conf = hmm.predict(df)
        features["regime_bull"]      = float(regime == "bull")
        features["regime_bear"]      = float(regime == "bear")
        features["regime_volatile"]  = float(regime == "high_volatility")
        features["regime_ranging"]   = float(regime == "ranging")
        features["regime_conf"]      = float(conf)
    else:
        for k in ["regime_bull", "regime_bear", "regime_volatile",
                  "regime_ranging", "regime_conf"]:
            features[k] = 0.0

    # ── Fractional differencing of close price ────────────────────────────
    # Preserves memory (d=0.4) while achieving approximate stationarity.
    try:
        from analysis.advanced_math import fractional_diff
        close_series = df["close"].values.astype(float)
        fd_series = fractional_diff(close_series, d=0.4)
        features["frac_diff_close"] = float(fd_series[-1]) if len(fd_series) > 0 else 0.0
    except Exception:
        features["frac_diff_close"] = 0.0

    # ── Advanced features (computed with timeout to prevent blocking) ─────────
    # GARCH, OFI (REST call), Volume Profile, Transfer Entropy are all
    # wrapped with a 3-second timeout so they CANNOT block the strategy loop.
    import concurrent.futures as _cf
    import time as _time

    _FEAT_TIMEOUT = 5.0   # GCP 4-vCPU: extra headroom for GARCH/OFI/entropy

    def _compute_garch():
        _garch_cache = globals().setdefault("_garch_vol_cache", {})
        _garch_ts    = globals().setdefault("_garch_ts_cache",  {})
        now_ts = _time.monotonic()
        if symbol not in _garch_cache or (now_ts - _garch_ts.get(symbol, 0)) > 1800:
            from analysis.advanced_math import GARCHVolatility
            _ret = df["close"].pct_change().dropna().values.astype(float)
            _gv  = GARCHVolatility()
            _gv.fit(_ret)
            _garch_cache[symbol] = float(_gv.forecast(horizon=1))
            _garch_ts[symbol]    = now_ts
        return _garch_cache[symbol]

    def _compute_ofi():
        from data.market_data import get_orderbook_depth
        depth = get_orderbook_depth(symbol, levels=5)
        if not depth:
            return 0.0
        bid_vol = sum(qty for _, qty in depth.get("bids", []))
        ask_vol = sum(qty for _, qty in depth.get("asks", []))
        total   = bid_vol + ask_vol
        return (bid_vol - ask_vol) / (total + 1e-10)

    def _compute_vp():
        from analysis.volume_profile import compute_volume_profile
        vp  = compute_volume_profile(df)
        poc = float(vp.get("poc", close))
        vah = float(vp.get("vah", close))
        val = float(vp.get("val", close))
        return poc, vah, val

    def _compute_te():
        _te_cache = globals().setdefault("_te_cache",    {})
        _te_ts    = globals().setdefault("_te_ts_cache", {})
        now_ts = _time.monotonic()
        if symbol not in _te_cache or (now_ts - _te_ts.get(symbol, 0)) > 1800:
            from data.market_data import get_ohlcv as _get_ohlcv
            from analysis.advanced_math import transfer_entropy
            _btc_df  = _get_ohlcv("BTCUSDT", "15m", limit=len(df))
            _sym_ret = df["close"].pct_change().dropna().values.astype(float)
            _btc_ret = _btc_df["close"].pct_change().dropna().values.astype(float)
            _min_len = min(len(_sym_ret), len(_btc_ret))
            _te_cache[symbol] = float(transfer_entropy(_btc_ret[-_min_len:], _sym_ret[-_min_len:]))
            _te_ts[symbol]    = now_ts
        return _te_cache[symbol]

    # ── Additional analysis modules (previously orphaned, now connected) ────────

    def _compute_entropy():
        from analysis.entropy_features import compute_entropy_features
        return compute_entropy_features(df, symbol)

    def _compute_vpin():
        from analysis.vpin import get_vpin_generator
        return get_vpin_generator().analyze(symbol, df)

    def _compute_rough_vol():
        from analysis.rough_volatility import get_rough_vol_analyzer
        return get_rough_vol_analyzer().analyze(symbol, df)

    # Run all advanced features in parallel with a shared timeout
    with _cf.ThreadPoolExecutor(max_workers=7) as _pool:
        _f_garch     = _pool.submit(_compute_garch)
        _f_ofi       = _pool.submit(_compute_ofi)
        _f_vp        = _pool.submit(_compute_vp)
        _f_te        = _pool.submit(_compute_te)
        _f_entropy   = _pool.submit(_compute_entropy)
        _f_vpin      = _pool.submit(_compute_vpin)
        _f_rough_vol = _pool.submit(_compute_rough_vol)

        try:
            features["garch_vol_forecast"] = _f_garch.result(timeout=_FEAT_TIMEOUT)
        except Exception:
            features["garch_vol_forecast"] = 0.0

        try:
            features["ofi"] = _f_ofi.result(timeout=_FEAT_TIMEOUT)
        except Exception:
            features["ofi"] = 0.0

        try:
            _poc, _vah, _val = _f_vp.result(timeout=_FEAT_TIMEOUT)
            features["dist_to_poc"]   = (close - _poc) / (close + 1e-10)
            features["dist_to_vah"]   = (close - _vah) / (close + 1e-10)
            features["dist_to_val"]   = (close - _val) / (close + 1e-10)
            features["in_value_area"] = float(_val <= close <= _vah)
        except Exception:
            features["dist_to_poc"] = features["dist_to_vah"] = 0.0
            features["dist_to_val"] = features["in_value_area"] = 0.0

        try:
            features["btc_to_sym_transfer_entropy"] = _f_te.result(timeout=_FEAT_TIMEOUT)
        except Exception:
            features["btc_to_sym_transfer_entropy"] = 0.0

        # ── Entropy features (permutation entropy, sample entropy, tradeable regime)
        try:
            _ent = _f_entropy.result(timeout=_FEAT_TIMEOUT)
            features["entropy_pe_returns"]  = float(_ent.get("pe_returns",   0.8))
            features["entropy_pe_volume"]   = float(_ent.get("pe_volume",    0.8))
            features["entropy_sampen"]      = float(_ent.get("sampen",       2.0))
            features["entropy_trend"]       = float(_ent.get("entropy_trend", 0.0))
            features["entropy_is_tradeable"]= float(_ent.get("is_tradeable", 0.0))
            features["entropy_trade_bias"]  = float(_ent.get("trade_bias",   0.5))
        except Exception:
            for _k in ["entropy_pe_returns", "entropy_pe_volume", "entropy_sampen",
                       "entropy_trend", "entropy_is_tradeable", "entropy_trade_bias"]:
                features[_k] = 0.0

        # ── VPIN features (informed-trading probability, cascade risk, direction bias)
        try:
            _vp = _f_vpin.result(timeout=_FEAT_TIMEOUT)
            features["vpin_value"]        = float(_vp.get("vpin",             0.5))
            features["vpin_percentile"]   = float(_vp.get("vpin_percentile",  50.0)) / 100.0
            features["vpin_dir_bias"]     = float(_vp.get("direction_bias",   0.0))
            features["vpin_cascade_prob"] = float(_vp.get("cascade_prob",     0.3))
            features["vpin_is_high"]      = float(_vp.get("is_high_vpin",    False))
            features["vpin_signal_str"]   = float(_vp.get("signal_strength",  0.0))
        except Exception:
            for _k in ["vpin_value", "vpin_percentile", "vpin_dir_bias",
                       "vpin_cascade_prob", "vpin_is_high", "vpin_signal_str"]:
                features[_k] = 0.0

        # ── Rough volatility features (Hurst exponent, vol forecast, roughness regime)
        try:
            _rv = _f_rough_vol.result(timeout=_FEAT_TIMEOUT)
            features["rough_vol_H_price"]     = float(_rv.get("H_price",           0.5))
            features["rough_vol_H_vol"]       = float(_rv.get("H_vol",             0.3))
            features["rough_vol_is_rough"]    = float(_rv.get("is_rough",         False))
            features["rough_vol_daily"]       = float(_rv.get("current_vol_daily",  0.02))
            features["rough_vol_1h_forecast"] = float(_rv.get("vol_1h_forecast",    0.02))
            features["rough_vol_4h_q95"]      = float(_rv.get("vol_4h_q95",        0.04))
        except Exception:
            for _k in ["rough_vol_H_price", "rough_vol_H_vol", "rough_vol_is_rough",
                       "rough_vol_daily", "rough_vol_1h_forecast", "rough_vol_4h_q95"]:
                features[_k] = 0.0

    # ── Hawkes Process: self-exciting order flow dynamics ────────────────────
    # Fits a Hawkes point process to OHLCV volumes to measure market endogeneity.
    # hawkes_branching > 0.7: trades are self-reinforcing (fragile order book).
    # hawkes_momentum > 0: market is accelerating (momentum trade opportunity).
    # hawkes_intensity > 0: current activity above baseline (information arrival).
    try:
        from analysis.hawkes_order_flow import get_hawkes_features
        _hk = get_hawkes_features(symbol, primary_df)
        features["hawkes_mu"]         = float(_hk.get("hawkes_mu",         0.0))
        features["hawkes_branching"]  = float(_hk.get("hawkes_branching",  0.0))
        features["hawkes_intensity"]  = float(_hk.get("hawkes_intensity",  0.0))
        features["hawkes_endogenous"] = float(_hk.get("hawkes_endogenous", 0.0))
        features["hawkes_momentum"]   = float(_hk.get("hawkes_momentum",   0.0))
    except Exception as _hke:
        for _hkk in ["hawkes_mu", "hawkes_branching", "hawkes_intensity",
                     "hawkes_endogenous", "hawkes_momentum"]:
            features[_hkk] = 0.0

    # ── TDA Persistent Homology: crash risk from price topology ─────────────
    # Detects bubble structure in BTC price attractor using algebraic topology.
    # High tda_risk_score (>0.7) = price dynamics have unstable loop structure
    # historically preceding crashes by 7-14 days.
    # Uses a 1-hour cache (computation is heavy).
    try:
        from analysis.topological_risk import get_tda_features
        _tda = get_tda_features()   # uses cached BTC data
        features["tda_h0_persistence"] = float(_tda.get("tda_h0_persistence", 0.0))
        features["tda_h1_persistence"] = float(_tda.get("tda_h1_persistence", 0.0))
        features["tda_risk_score"]     = float(_tda.get("tda_risk_score",     0.0))
    except Exception as _tdae:
        features["tda_h0_persistence"] = 0.0
        features["tda_h1_persistence"] = 0.0
        features["tda_risk_score"]     = 0.0

    # ── Path Signatures (Rough Path Theory) ──────────────────────────────────
    # Truncated log-signature of the (time, log_price, log_volume, OFI) path.
    # 20 features capturing ALL nonlinear order-dependent interactions between
    # price, volume, and order flow channels over the last 30 bars.
    # Theoretically the most information-dense representation of a price path.
    try:
        from analysis.path_signatures import get_signature_features
        _sig = get_signature_features(symbol, primary_df, window=30)
        for _sk, _sv in _sig.items():
            features[_sk] = float(_sv)
    except Exception as _sige:
        # Zero all signature features on error
        for _sn in ["t", "lp", "lv", "ofi"]:
            features[f"sig_1_{_sn}"] = 0.0
            for _sn2 in ["t", "lp", "lv", "ofi"]:
                features[f"sig_2_{_sn}{_sn2}"] = 0.0
        features["sig_complexity"] = 0.0

    # ── Alpha Factor Zoo: 20 ML-weighted cross-sectional factors ────────────
    # Computes 20 institutional-grade alpha factors (momentum, mean reversion,
    # volatility, liquidity, trend quality). The XGBoost tree ensemble learns
    # which factors matter most in the current regime from closed trade history.
    # Also provides cross_sectional_rank: how this symbol ranks vs all others.
    try:
        from analysis.alpha_factor_zoo import get_alpha_factors, get_cross_sectional_rank
        _af = get_alpha_factors(symbol, primary_df)
        for _afk, _afv in _af.items():
            features[f"af_{_afk}"] = float(_afv)
        features["af_cs_rank"] = float(get_cross_sectional_rank(symbol))
    except Exception as _afe:
        # Fallback: leave all af_ features as 0 (no crash, graceful degrade)
        for _afk in ["mom_1d", "mom_5d", "mom_20d", "mom_60d",
                     "zscore_20", "rsi_14", "bb_pct", "dist_from_52w_high",
                     "vol_20d", "vol_ratio", "atr_pct", "high_low_pct",
                     "volume_sma_ratio", "amihud_est", "turnover_pct",
                     "adx", "trend_slope", "ema_cross", "macd_norm", "obv_slope"]:
            features[f"af_{_afk}"] = 0.0
        features["af_cs_rank"] = 0.0

    # ── Wavelet Coherence: BTC lead-lag at 1h and 4h scales ─────────────────
    # Detects whether BTC is currently LEADING or LAGGING this altcoin.
    # If BTC leads (btc_lead_lag_1h=+1) and BTC just moved up → altcoin
    # will likely follow, boosting confidence in a LONG signal here.
    # Runs on 1-week hourly bars; 30-min cache per symbol.
    try:
        from analysis.wavelet_coherence import get_wavelet_features
        from data.market_data import get_ohlcv as _get_ohlcv_wv
        _btc_df_wv = _get_ohlcv_wv("BTCUSDT", "1h", limit=168)
        _wv = get_wavelet_features(symbol, primary_df, btc_df=_btc_df_wv)
        features["btc_coherence_1h"]  = float(_wv.get("btc_coherence_1h",  0.0))
        features["btc_coherence_4h"]  = float(_wv.get("btc_coherence_4h",  0.0))
        features["btc_coherence_avg"] = float(_wv.get("btc_coherence_avg", 0.0))
        features["btc_phase_1h"]      = float(_wv.get("btc_phase_1h",      0.0))
        features["btc_phase_4h"]      = float(_wv.get("btc_phase_4h",      0.0))
        features["btc_lead_lag_1h"]   = float(_wv.get("btc_lead_lag_1h",   0.0))
        features["btc_lead_lag_4h"]   = float(_wv.get("btc_lead_lag_4h",   0.0))
    except Exception as _wve:
        for _k in ["btc_coherence_1h", "btc_coherence_4h", "btc_coherence_avg",
                   "btc_phase_1h", "btc_phase_4h", "btc_lead_lag_1h", "btc_lead_lag_4h"]:
            features[_k] = 0.0

    # ── Liquid Neural Network Anomaly Score ──────────────────────────────────
    # LTC autoencoder trained on normal OHLCV patterns. High reconstruction error
    # means the current bar is statistically unusual — potential wash trading,
    # spoofing, flash crash precursor, or stop hunt in progress.
    # anomaly_score=0 → normal market, anomaly_score=1 → extreme anomaly.
    try:
        from analysis.liquid_anomaly_detector import get_anomaly_score
        _anom = get_anomaly_score(symbol, primary_df)
        features["lnn_anomaly_score"] = float(_anom.get("anomaly_score", 0.0))
        features["lnn_anomaly_gate"]  = float(_anom.get("anomaly_gate",  False))
    except Exception as _lnne:
        features["lnn_anomaly_score"] = 0.0
        features["lnn_anomaly_gate"]  = 0.0

    # ── Intraday Fourier Seasonality ─────────────────────────────────────────
    # Learns from the bot's OWN closed trade history which hours and days of the
    # week are historically profitable. As more trades accumulate the signal
    # becomes stronger. Returns 3 features trained via Fourier decomposition.
    try:
        from analysis.intraday_seasonality import get_current_season_features
        _season = get_current_season_features()
        features["seasonal_bias"]       = float(_season.get("seasonal_bias",       0.0))
        features["seasonal_confidence"] = float(_season.get("seasonal_confidence", 0.0))
        features["volume_season"]       = float(_season.get("volume_season",       1.0))
    except Exception as _se:
        features["seasonal_bias"]       = 0.0
        features["seasonal_confidence"] = 0.0
        features["volume_season"]       = 1.0

    # ── Market Microstructure: Kyle Lambda + Amihud + Lee-Ready OFI ─────────
    # These signals capture institutional-grade liquidity and order flow information.
    # Kyle lambda detects informed trading; Amihud measures illiquidity;
    # Lee-Ready OFI provides per-bar net buying/selling pressure.
    try:
        from analysis.market_microstructure import get_microstructure_features
        _ms = get_microstructure_features(symbol, primary_df)
        features["kyle_lambda"]        = float(_ms.get("kyle_lambda",        0.0))
        features["amihud_illiquidity"] = float(_ms.get("amihud_illiquidity", 0.0))
        features["lee_ready_ofi"]      = float(_ms.get("lee_ready_ofi",      0.0))
        features["bid_ask_proxy"]      = float(_ms.get("bid_ask_proxy",      0.0))
        features["illiquidity_signal"] = float(_ms.get("illiquidity_signal", 0.0))
    except Exception as _mse:
        for _k in ["kyle_lambda", "amihud_illiquidity", "lee_ready_ofi",
                   "bid_ask_proxy", "illiquidity_signal"]:
            features[_k] = 0.0

    # ── GNN graph signal for this symbol ─────────────────────────────────────
    # GNNTrainer.predict() returns per-node direction/confidence across the full
    # correlation graph. We extract just this symbol's node output.
    # Runs outside the executor (uses cached model, fast inference).
    try:
        import time as _t
        _gnn_cache    = globals().setdefault("_gnn_signal_cache",    {})
        _gnn_cache_ts = globals().setdefault("_gnn_signal_cache_ts", {})
        _now = _t.monotonic()
        if (symbol not in _gnn_cache or
                _now - _gnn_cache_ts.get(symbol, 0) > 1800):
            from ml.models.gnn_model import GNNTrainer, CryptoCorrelationGraph
            import pandas as _gpd
            from data.market_data import get_ohlcv as _gohlcv
            _gnn_tr = GNNTrainer(model_name="gnn_crypto")
            if _gnn_tr.load():
                _top_syms = [symbol, "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
                _pfr = {}
                for _gs in _top_syms:
                    _gdf = _gohlcv(_gs, "1h", limit=60)
                    if _gdf is not None and len(_gdf) >= 30:
                        _pfr[_gs] = _gdf["close"].values[-60:]
                if len(_pfr) >= 3:
                    _min_l = min(len(v) for v in _pfr.values())
                    _pxdf  = _gpd.DataFrame({s: v[-_min_l:] for s, v in _pfr.items()})
                    _graph = CryptoCorrelationGraph(window=30).build_graph(_pxdf)
                    _gnn_out = _gnn_tr.predict(_graph)
                    _syms = _gnn_out.get("symbols", list(_pfr.keys()))
                    if symbol in _syms:
                        _idx = _syms.index(symbol)
                        _gnn_cache[symbol] = {
                            "direction":  float(_gnn_out["direction"][_idx]),
                            "confidence": float(_gnn_out["confidence"][_idx]),
                            "signal":     int(_gnn_out["signal"][_idx]),
                        }
                        _gnn_cache_ts[symbol] = _now

        _gcache = _gnn_cache.get(symbol, {})
        features["gnn_direction"]  = float(_gcache.get("direction",  0.5))
        features["gnn_confidence"] = float(_gcache.get("confidence", 0.0)) / 100.0
        features["gnn_signal"]     = float(_gcache.get("signal",     0))
    except Exception:
        features["gnn_direction"]  = 0.5
        features["gnn_confidence"] = 0.0
        features["gnn_signal"]     = 0.0

    # ── Convert to array ───────────────────────────────────────────────────
    global _feature_names
    _feature_names = list(features.keys())

    arr = np.array([features.get(k, 0.0) for k in _feature_names], dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _extract_mtf_features(mtf_data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Extract alignment and strength features across timeframes."""
    feats = {}
    tf_order = ["1m", "5m", "15m", "1h", "4h", "1d"]

    for tf in tf_order:
        df = mtf_data.get(tf)
        if df is None or len(df) < 10:
            feats[f"tf_{tf}_rsi"]      = 50.0
            feats[f"tf_{tf}_trend"]    = 0.0
            feats[f"tf_{tf}_macd_pos"] = 0.0
            continue

        enriched = compute_all(df)
        last = enriched.iloc[-1]
        close = float(last["close"])

        feats[f"tf_{tf}_rsi"]      = float(last.get("rsi_14", 50) or 50)
        ema21 = float(last.get("ema_21", close) or close)
        feats[f"tf_{tf}_trend"]    = float(np.sign(close - ema21))
        feats[f"tf_{tf}_macd_pos"] = float((last.get("macd_hist", 0) or 0) > 0)
        feats[f"tf_{tf}_adx"]      = float(last.get("adx", 0) or 0)
        feats[f"tf_{tf}_vol_ratio"] = float(last.get("rel_volume", 1) or 1)

    # MTF trend alignment: count timeframes agreeing on direction
    trends = [feats.get(f"tf_{tf}_trend", 0) for tf in tf_order if f"tf_{tf}_trend" in feats]
    feats["mtf_bull_count"]    = float(sum(1 for t in trends if t > 0))
    feats["mtf_bear_count"]    = float(sum(1 for t in trends if t < 0))
    feats["mtf_alignment"]     = float(np.mean(trends)) if trends else 0.0
    feats["mtf_strong_bull"]   = float(feats["mtf_bull_count"] >= 4)
    feats["mtf_strong_bear"]   = float(feats["mtf_bear_count"] >= 4)

    return feats


def build_sequence(symbol: str, primary_df: pd.DataFrame, seq_len: int = 60,
                   mtf_data: Optional[Dict] = None,
                   extras: Optional[Dict] = None,
                   sentiment_score: float = 0.0) -> Optional[np.ndarray]:
    """
    Build a (seq_len, n_features) matrix for sequence models (LSTM, TFT, etc.).
    Each row = feature vector at that time step.
    """
    if len(primary_df) < seq_len + 10:
        return None

    rows = []
    df_enriched = compute_all(primary_df)
    df_enriched = enrich_dataframe(df_enriched)

    for i in range(seq_len, 0, -1):
        slice_df = primary_df.iloc[:-i] if i > 0 else primary_df
        if len(slice_df) < 10:
            rows.append(np.zeros(len(_feature_names) or 200))
            continue
        vec = build_feature_vector(symbol, slice_df, mtf_data=mtf_data,
                                    extras=extras, sentiment_score=sentiment_score)
        if vec is None:
            rows.append(np.zeros(len(_feature_names) or 200))
        else:
            rows.append(vec)

    seq = np.array(rows, dtype=np.float32)
    return seq


def get_feature_names() -> List[str]:
    return _feature_names.copy()


def get_feature_dim() -> int:
    return len(_feature_names)


# ── Scaler management ──────────────────────────────────────────────────────────

def fit_scaler(X: np.ndarray) -> RobustScaler:
    global _scaler
    _scaler = RobustScaler()
    _scaler.fit(X)
    _SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_scaler, _SCALER_PATH)
    log.info(f"Feature scaler fitted on {X.shape[0]} samples")
    return _scaler


def load_scaler() -> Optional[RobustScaler]:
    """Load saved scaler, but auto-discard if its feature dim doesn't
    match the current build_feature_vector dim. Saves us from the
    "saved=229, expected=258" silent-fail pattern that produces
    is_trained=False across the ML stack until a manual cleanup."""
    global _scaler
    if not _SCALER_PATH.exists():
        return None
    try:
        candidate = joblib.load(_SCALER_PATH)
    except Exception as e:
        log.warning(f"Feature scaler load failed: {e} — discarding stale file")
        try:
            _SCALER_PATH.unlink()
        except Exception:
            pass
        return None
    n_saved = getattr(candidate, "n_features_in_", None)
    n_now   = len(_feature_names) if _feature_names else None
    if n_saved is not None and n_now is not None and n_saved != n_now:
        log.warning(
            f"Feature scaler dim mismatch (saved={n_saved}, current={n_now}) "
            f"— discarding so next training run refits at {n_now} dim"
        )
        try:
            _SCALER_PATH.unlink()
        except Exception:
            pass
        return None
    _scaler = candidate
    log.info(f"Feature scaler loaded ({n_saved} features)")
    return _scaler


def scale_features(X: np.ndarray) -> np.ndarray:
    """Apply the saved feature scaler.

    Auto-recovers from a feature-dimension mismatch: if new features have
    been added since the scaler was last fit (e.g. on-chain / options /
    cascade enrichments), the saved scaler's n_features_in_ won't match
    the live X. Rather than raising and breaking the entire predict
    pipeline, fall through and return X unscaled — the next incremental
    training run will re-fit the scaler with the correct dimension.
    Without this guard the dry-run test reproduces the failure as
    "X has 258 features, but RobustScaler is expecting 229 features".
    """
    global _scaler
    if _scaler is None:
        load_scaler()
    if _scaler is None:
        return X
    n_in = getattr(_scaler, "n_features_in_", None)
    n_x  = X.shape[-1] if hasattr(X, "shape") else None
    if n_in is not None and n_x is not None and n_in != n_x:
        log.warning(
            f"scale_features: dim mismatch (saved={n_in}, live={n_x}) — "
            f"returning unscaled vector; refit on next incremental training."
        )
        return X
    if X.ndim == 1:
        return _scaler.transform(X.reshape(1, -1))[0]
    return _scaler.transform(X)


def select_top_features(X: np.ndarray, y: np.ndarray,
                         top_k: int = 100) -> Tuple[np.ndarray, List[int]]:
    """Use mutual information to select top_k most informative features."""
    mi = mutual_info_classif(X, y, random_state=42)
    top_idx = np.argsort(mi)[::-1][:top_k]
    return X[:, top_idx], top_idx.tolist()
