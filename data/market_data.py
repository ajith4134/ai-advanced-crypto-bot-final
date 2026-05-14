"""
Market data engine: fetches, caches, and normalizes OHLCV data across
all timeframes. Single source of truth for all analysis modules.
"""
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from data.binance_client import get_klines, get_ticker_24h, get_order_book
from data.binance_client import get_funding_rate, get_open_interest, get_long_short_ratio
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("market_data")

# Cache: {(symbol, interval): (dataframe, timestamp)}
_ohlcv_cache: Dict[Tuple[str, str], Tuple[pd.DataFrame, float]] = {}
_cache_ttl: Dict[str, int] = {
    "1m": 30, "5m": 60, "15m": 120, "1h": 300, "4h": 900, "1d": 3600
}
_lock = threading.Lock()

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base",
    "taker_buy_quote", "ignore"
]


def get_ohlcv(symbol: str, interval: str = "15m", limit: int = 500,
              futures: bool = True, force_refresh: bool = False) -> pd.DataFrame:
    key = (symbol, interval)
    ttl = _cache_ttl.get(interval, 60)

    with _lock:
        cached = _ohlcv_cache.get(key)
        if cached and not force_refresh:
            df, ts = cached
            if time.time() - ts < ttl:
                return df.copy()

    raw = get_klines(symbol, interval, limit, futures=futures)
    df = _parse_klines(raw)

    with _lock:
        _ohlcv_cache[key] = (df, time.time())

    return df.copy()


def get_multi_timeframe(symbol: str, futures: bool = True) -> Dict[str, pd.DataFrame]:
    timeframes = cfg.get("timeframes.all_timeframes", ["1m","5m","15m","1h","4h","1d"])
    result = {}
    for tf in timeframes:
        try:
            result[tf] = get_ohlcv(symbol, tf, futures=futures)
        except Exception as e:
            log.warning(f"Failed to fetch {symbol} {tf}: {e}")
    return result


# Rolling OI cache for velocity computation: symbol → deque of (timestamp, oi) tuples
import time as _time
from collections import deque as _deque
_oi_cache: Dict[str, _deque] = {}
_OI_CACHE_SIZE = 4   # keep last 4 readings to compute dOI/dt over 3 periods


def get_futures_extras(symbol: str) -> Dict:
    """Fetch funding rate, open interest, long/short ratio."""
    result = {}
    try:
        fr = get_funding_rate(symbol, limit=5)
        if fr:
            result["funding_rate"] = float(fr[-1].get("fundingRate", 0))
            result["next_funding_time"] = fr[-1].get("fundingTime", 0)
            # Funding rate acceleration: dFunding/dt over last 3 periods
            # Positive acceleration = crowded longs building; negative = crowded shorts
            if len(fr) >= 3:
                rates = [float(r.get("fundingRate", 0)) for r in fr[-3:]]
                result["funding_accel"] = (rates[-1] - rates[0]) / 3.0
            else:
                result["funding_accel"] = 0.0
        else:
            result["funding_accel"] = 0.0
    except Exception:
        result["funding_rate"] = 0.0
        result["funding_accel"] = 0.0

    try:
        oi = get_open_interest(symbol)
        current_oi = float(oi.get("openInterest", 0))
        result["open_interest"] = current_oi

        # OI velocity: dOI/dt over last 3 cached readings
        # Positive = OI growing (new positions opening), negative = closing
        if symbol not in _oi_cache:
            _oi_cache[symbol] = _deque(maxlen=_OI_CACHE_SIZE)
        _oi_cache[symbol].append((_time.time(), current_oi))

        cache = _oi_cache[symbol]
        if len(cache) >= 3:
            oi_vals = [v for _, v in cache]
            result["oi_velocity"] = (oi_vals[-1] - oi_vals[0]) / (len(oi_vals) - 1)
        else:
            result["oi_velocity"] = 0.0
    except Exception:
        result["open_interest"] = 0.0
        result["oi_velocity"]   = 0.0

    try:
        ls = get_long_short_ratio(symbol, limit=3)
        if ls:
            result["long_short_ratio"] = float(ls[-1].get("longShortRatio", 1.0))
            result["long_account"] = float(ls[-1].get("longAccount", 0.5))
            result["short_account"] = float(ls[-1].get("shortAccount", 0.5))
    except Exception:
        result["long_short_ratio"] = 1.0

    return result


def get_orderbook_features(symbol: str, futures: bool = True) -> Dict:
    """Extract order book imbalance and depth features."""
    try:
        book = get_order_book(symbol, limit=20, futures=futures)
        bids = [[float(p), float(q)] for p, q in book.get("bids", [])]
        asks = [[float(p), float(q)] for p, q in book.get("asks", [])]

        bid_vol = sum(q for _, q in bids[:10])
        ask_vol = sum(q for _, q in asks[:10])
        total_vol = bid_vol + ask_vol

        imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0

        # Detect large walls (potential spoofing filter: > 3x average)
        avg_bid = np.mean([q for _, q in bids]) if bids else 0
        avg_ask = np.mean([q for _, q in asks]) if asks else 0
        bid_wall = max((q for _, q in bids), default=0) > avg_bid * 3
        ask_wall = max((q for _, q in asks), default=0) > avg_ask * 3

        spread = (asks[0][0] - bids[0][0]) / bids[0][0] if bids and asks else 0

        return {
            "bid_volume":   bid_vol,
            "ask_volume":   ask_vol,
            "ob_imbalance": imbalance,   # positive = buy pressure
            "spread_pct":   spread,
            "bid_wall":     bid_wall,
            "ask_wall":     ask_wall,
            "best_bid":     bids[0][0] if bids else 0,
            "best_ask":     asks[0][0] if asks else 0,
        }
    except Exception as e:
        log.warning(f"Order book fetch failed for {symbol}: {e}")
        return {"ob_imbalance": 0.0, "spread_pct": 0.0, "bid_wall": False, "ask_wall": False}


def get_ticker_stats(symbol: str, futures: bool = True) -> Dict:
    try:
        t = get_ticker_24h(symbol, futures=futures)
        if isinstance(t, list):
            t = t[0]
        return {
            "price_change_pct": float(t.get("priceChangePercent", 0)),
            "volume_24h":        float(t.get("volume", 0)),
            "quote_volume_24h":  float(t.get("quoteVolume", 0)),
            "high_24h":          float(t.get("highPrice", 0)),
            "low_24h":           float(t.get("lowPrice", 0)),
            "last_price":        float(t.get("lastPrice", 0)),
            "trades_24h":        int(t.get("count", 0)),
        }
    except Exception as e:
        log.warning(f"Ticker fetch failed for {symbol}: {e}")
        return {}


def _parse_klines(raw: List[List]) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for col in ["open", "high", "low", "close", "volume",
                "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df = df.drop(columns=["ignore"])
    df = df.set_index("open_time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def calculate_relative_volume(df: pd.DataFrame, period: int = 20) -> pd.Series:
    avg_vol = df["volume"].rolling(period).mean()
    return df["volume"] / avg_vol.replace(0, np.nan)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# Disk cache for historical OHLCV data — avoids re-fetching on every sweep run
_HIST_CACHE_DIR = None
_hist_mem_cache: Dict[str, Tuple[pd.DataFrame, float]] = {}
_HIST_MEM_TTL   = 86_400   # 24h — historical data doesn't change


def get_historical_ohlcv(symbol: str,
                          interval: str = "15m",
                          days: int = 60,
                          futures: bool = True) -> Optional[pd.DataFrame]:
    """
    Fetch up to `days` days of OHLCV history by chaining multiple API calls.

    Binance limits each klines call to 1500 bars. This function pages
    backwards using endTime until enough bars are collected, then
    concatenates and deduplicates the result.

    Results are cached in memory for 24h so repeated sweep runs don't
    re-hit the API.

    Args:
        symbol:   trading pair
        interval: kline interval (default "15m")
        days:     number of calendar days of history to fetch
        futures:  True for USDT-M perpetual futures

    Returns:
        DataFrame with full history, or None on failure.
    """
    cache_key = f"{symbol}_{interval}_{days}"
    cached = _hist_mem_cache.get(cache_key)
    if cached:
        df, ts = cached
        if time.time() - ts < _HIST_MEM_TTL:
            log.debug(f"[historical] {cache_key} served from memory cache")
            return df.copy()

    # Interval → milliseconds per bar
    _INTERVAL_MS = {
        "1m":  60_000,   "3m":  180_000,  "5m":  300_000,
        "15m": 900_000,  "30m": 1_800_000,"1h":  3_600_000,
        "4h":  14_400_000,"1d": 86_400_000,
    }
    ms_per_bar  = _INTERVAL_MS.get(interval, 900_000)
    bars_needed = int(days * 86_400_000 / ms_per_bar)
    max_per_call = 1500

    log.info(f"[historical] {symbol} {interval} {days}d = "
             f"{bars_needed} bars ({bars_needed // max_per_call + 1} API calls)")

    try:
        from data.binance_client import get_client
        all_frames: List[pd.DataFrame] = []
        end_ts = int(time.time() * 1000)   # start from now, page backwards

        collected = 0
        while collected < bars_needed:
            fetch_n  = min(max_per_call, bars_needed - collected)
            start_ts = end_ts - fetch_n * ms_per_bar

            if futures:
                raw = get_client().futures_klines(
                    symbol   = symbol,
                    interval = interval,
                    limit    = fetch_n,
                    startTime = start_ts,
                    endTime   = end_ts - 1,
                )
            else:
                raw = get_client().get_klines(
                    symbol   = symbol,
                    interval = interval,
                    limit    = fetch_n,
                    startTime = start_ts,
                    endTime   = end_ts - 1,
                )

            if not raw:
                break

            frame = _parse_klines(raw)
            all_frames.append(frame)
            collected += len(raw)
            end_ts = start_ts   # next chunk ends where this one started
            time.sleep(0.12)    # ~8 calls/sec — stay within Binance weight limit

        if not all_frames:
            log.warning(f"[historical] {symbol}: no data returned")
            return None

        df = pd.concat(all_frames).sort_index()
        df = df[~df.index.duplicated(keep="last")]

        _hist_mem_cache[cache_key] = (df, time.time())
        log.info(f"[historical] {symbol}: {len(df)} bars fetched and cached")
        return df.copy()

    except Exception as e:
        log.warning(f"[historical] {symbol} fetch failed: {e}")
        return None
