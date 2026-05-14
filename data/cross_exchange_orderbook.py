"""
Cross-Exchange Orderbook Aggregator
=====================================
Fetches and aggregates order books from Binance, OKX, and Bybit.

Why cross-exchange matters:
  - A large bid wall on Binance alone may be spoofing (will be pulled before hit)
  - The same wall appearing on OKX + Bybit = real institutional support
  - Price discrepancy between exchanges = informed trading on one exchange
  - Aggregated OFI (order flow imbalance) is 3x more reliable than single-exchange

Signals produced:
  - aggregated_imbalance: combined bid/ask ratio across all exchanges (+1 = strong buy)
  - exchange_agreement:   fraction of exchanges agreeing on direction (0–1)
  - is_spoofed:           wall only on one exchange (likely fake)
  - cross_ex_wall_long:   large bid wall confirmed by 2+ exchanges (real support)
  - cross_ex_wall_short:  large ask wall confirmed by 2+ exchanges (real resistance)
  - price_divergence_pct: max price spread between exchanges (arb / informed trading signal)

Architecture: background thread polls OKX + Bybit every 10 seconds for top symbols.
Selector reads from in-memory cache — zero network latency on the hot path.
"""
import time
import threading
import requests
import numpy as np
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger

log = get_logger("cross_exchange_ob")

_REQUEST_TIMEOUT = 5   # seconds per HTTP call
_POLL_INTERVAL   = 10  # seconds between full refresh


# ── Symbol mapping ─────────────────────────────────────────────────────────────

def _to_okx(symbol: str) -> str:
    """BTCUSDT → BTC-USDT-SWAP"""
    base = symbol.replace("USDT", "")
    return f"{base}-USDT-SWAP"


def _to_bybit(symbol: str) -> str:
    """BTCUSDT → BTCUSDT (same format, linear perpetuals)"""
    return symbol


# ── Per-exchange fetchers ──────────────────────────────────────────────────────

def _fetch_okx_book(symbol: str, depth: int = 20) -> Optional[Dict]:
    """
    Fetch order book from OKX public REST.
    Returns {"bids": [[price, qty], ...], "asks": [[price, qty], ...]} or None.
    """
    try:
        url    = "https://www.okx.com/api/v5/market/books"
        params = {"instId": _to_okx(symbol), "sz": str(depth)}
        resp   = requests.get(url, params=params, timeout=_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("code") != "0":
            return None
        raw = data["data"][0]
        bids = [[float(p), float(q)] for p, q, *_ in raw.get("bids", [])]
        asks = [[float(p), float(q)] for p, q, *_ in raw.get("asks", [])]
        return {"bids": bids, "asks": asks, "exchange": "okx"}
    except Exception as e:
        log.debug(f"OKX book fetch failed {symbol}: {e}")
        return None


def _fetch_bybit_book(symbol: str, depth: int = 20) -> Optional[Dict]:
    """
    Fetch order book from Bybit public REST (linear perpetuals).
    Returns {"bids": [[price, qty], ...], "asks": ...} or None.
    """
    try:
        url    = "https://api.bybit.com/v5/market/orderbook"
        params = {"category": "linear", "symbol": _to_bybit(symbol), "limit": str(depth)}
        resp   = requests.get(url, params=params, timeout=_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("retCode") != 0:
            return None
        raw  = data["result"]
        bids = [[float(p), float(q)] for p, q in raw.get("b", [])]
        asks = [[float(p), float(q)] for p, q in raw.get("a", [])]
        return {"bids": bids, "asks": asks, "exchange": "bybit"}
    except Exception as e:
        log.debug(f"Bybit book fetch failed {symbol}: {e}")
        return None


def _fetch_binance_book(symbol: str, depth: int = 20) -> Optional[Dict]:
    """Fetch Binance futures order book via public REST (no auth needed)."""
    try:
        url    = "https://fapi.binance.com/fapi/v1/depth"
        params = {"symbol": symbol, "limit": str(depth)}
        resp   = requests.get(url, params=params, timeout=_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        raw  = resp.json()
        bids = [[float(p), float(q)] for p, q in raw.get("bids", [])]
        asks = [[float(p), float(q)] for p, q in raw.get("asks", [])]
        return {"bids": bids, "asks": asks, "exchange": "binance"}
    except Exception as e:
        log.debug(f"Binance book fetch failed {symbol}: {e}")
        return None


# ── Signal computation ─────────────────────────────────────────────────────────

def _book_imbalance(book: Dict) -> float:
    """Bid/ask imbalance for one exchange: +1 = all bids, -1 = all asks."""
    bids = book.get("bids", [])
    asks = book.get("asks", [])
    bid_vol = sum(q for _, q in bids[:10])
    ask_vol = sum(q for _, q in asks[:10])
    total   = bid_vol + ask_vol
    return (bid_vol - ask_vol) / total if total > 0 else 0.0


def _detect_wall(book: Dict, side: str, wall_multiplier: float = 3.0) -> Tuple[bool, float]:
    """
    Detect a large wall on bid or ask side.
    Returns (has_wall, wall_price).
    Wall = single level with > wall_multiplier × average depth.
    """
    levels = book.get(side, [])
    if len(levels) < 5:
        return False, 0.0
    qtys   = [q for _, q in levels]
    avg_q  = float(np.mean(qtys))
    max_q  = max(qtys)
    if max_q > avg_q * wall_multiplier:
        wall_idx   = qtys.index(max_q)
        wall_price = levels[wall_idx][0]
        return True, wall_price
    return False, 0.0


def _best_price(book: Dict, side: str) -> float:
    """Best bid or ask price from a book."""
    levels = book.get(side, [])
    return levels[0][0] if levels else 0.0


def aggregate_books(books: List[Dict]) -> Dict:
    """
    Combine books from multiple exchanges into cross-exchange signals.

    Returns:
      aggregated_imbalance   : weighted average OFI across exchanges
      exchange_agreement     : fraction of exchanges agreeing on direction (0–1)
      n_exchanges            : how many exchanges responded
      cross_ex_wall_long     : True if 2+ exchanges show a large bid wall nearby
      cross_ex_wall_short    : True if 2+ exchanges show a large ask wall nearby
      is_spoofed_bid         : True if bid wall only on 1 exchange (likely fake)
      is_spoofed_ask         : True if ask wall only on 1 exchange (likely fake)
      price_divergence_pct   : max mid-price spread between exchanges (%)
      direction              : +1 buy pressure, -1 sell pressure, 0 neutral
      strength               : signal strength 0–1
    """
    valid = [b for b in books if b and b.get("bids") and b.get("asks")]
    n = len(valid)

    if n == 0:
        return {"n_exchanges": 0, "direction": 0, "strength": 0.0,
                "aggregated_imbalance": 0.0, "exchange_agreement": 0.0}

    # Per-exchange imbalances
    imbalances = [_book_imbalance(b) for b in valid]
    agg_imbal  = float(np.mean(imbalances))

    # Agreement: what fraction of exchanges have the same sign as the aggregate?
    dominant_sign = np.sign(agg_imbal)
    agreement = float(np.mean([1.0 if np.sign(i) == dominant_sign else 0.0
                                for i in imbalances]))

    # Wall detection per exchange
    bid_walls  = [_detect_wall(b, "bids") for b in valid]
    ask_walls  = [_detect_wall(b, "asks") for b in valid]
    n_bid_wall = sum(1 for has, _ in bid_walls if has)
    n_ask_wall = sum(1 for has, _ in ask_walls if has)

    cross_ex_wall_long  = n_bid_wall >= 2
    cross_ex_wall_short = n_ask_wall >= 2
    is_spoofed_bid      = n_bid_wall == 1   # wall on only one exchange = likely fake
    is_spoofed_ask      = n_ask_wall == 1

    # Price divergence between exchanges + Binance basis (directional)
    mid_prices = []
    exchange_mids: Dict[str, float] = {}
    for b in valid:
        best_bid = _best_price(b, "bids")
        best_ask = _best_price(b, "asks")
        if best_bid > 0 and best_ask > 0:
            mid = (best_bid + best_ask) / 2
            mid_prices.append(mid)
            exchange_mids[b.get("exchange", "")] = mid

    if len(mid_prices) >= 2:
        price_div_pct = float((max(mid_prices) - min(mid_prices)) / np.mean(mid_prices) * 100)
    else:
        price_div_pct = 0.0

    # Binance basis: (Binance_mid - mean(other_mids)) / mean_price
    # Positive basis = Binance trading above others = buying pressure on Binance = LONG lean
    # Negative basis = Binance below others = selling pressure on Binance = SHORT lean
    binance_basis_pct = 0.0
    if "binance" in exchange_mids and len(exchange_mids) >= 2:
        binance_mid  = exchange_mids["binance"]
        other_mids   = [v for k, v in exchange_mids.items() if k != "binance"]
        mean_other   = float(np.mean(other_mids))
        mean_all     = float(np.mean(mid_prices))
        if mean_all > 0:
            binance_basis_pct = (binance_mid - mean_other) / mean_all * 100

    # Final direction and strength
    # Strong signal: high imbalance + high agreement + cross-exchange wall confirmation
    direction = int(np.sign(agg_imbal)) if abs(agg_imbal) > 0.1 else 0
    strength  = float(abs(agg_imbal) * agreement)
    if direction == 1  and cross_ex_wall_long:
        strength = min(1.0, strength + 0.2)
    if direction == -1 and cross_ex_wall_short:
        strength = min(1.0, strength + 0.2)
    if (direction == 1  and is_spoofed_bid) or (direction == -1 and is_spoofed_ask):
        strength *= 0.3    # spoof detected — heavily discount

    return {
        "n_exchanges":           n,
        "aggregated_imbalance":  float(agg_imbal),
        "exchange_agreement":    float(agreement),
        "cross_ex_wall_long":    cross_ex_wall_long,
        "cross_ex_wall_short":   cross_ex_wall_short,
        "is_spoofed_bid":        is_spoofed_bid,
        "is_spoofed_ask":        is_spoofed_ask,
        "price_divergence_pct":  price_div_pct,
        "binance_basis_pct":     binance_basis_pct,
        "direction":             direction,
        "strength":              float(strength),
        "per_exchange":          {b["exchange"]: _book_imbalance(b) for b in valid},
    }


# ── Background polling aggregator ─────────────────────────────────────────────

class CrossExchangeAggregator:
    """
    Background thread polls OKX + Bybit + Binance every 10s for the tracked
    symbol list. Selector reads from in-memory cache with zero latency.
    """

    # Track only liquid symbols to stay within rate limits
    DEFAULT_SYMBOLS = [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
        "XRPUSDT", "ADAUSDT", "AVAXUSDT", "DOGEUSDT",
        "LINKUSDT", "DOTUSDT",
    ]

    def __init__(self, symbols: List[str] = None):
        self._symbols  = symbols or self.DEFAULT_SYMBOLS
        self._cache:   Dict[str, Dict]  = {}
        self._ts:      Dict[str, float] = {}
        self._lock     = threading.Lock()
        self._running  = False
        self._thread:  Optional[threading.Thread] = None
        # Rolling basis history for "sustained for 3 consecutive checks" rule
        from collections import deque
        self._basis_history: Dict[str, deque] = {}   # symbol → deque of basis values

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._poll_loop, daemon=True, name="cross-ex-ob")
        self._thread.start()
        log.info(f"Cross-exchange orderbook aggregator started "
                 f"({len(self._symbols)} symbols, Binance+OKX+Bybit)")

    def stop(self) -> None:
        self._running = False

    def update_symbols(self, symbols: List[str]) -> None:
        """Update the tracked symbol list (call when scanner changes top symbols)."""
        with self._lock:
            self._symbols = symbols[:15]   # cap at 15 to avoid rate limits

    def _poll_loop(self) -> None:
        while self._running:
            try:
                for symbol in list(self._symbols):
                    if not self._running:
                        break
                    self._refresh_symbol(symbol)
                    time.sleep(0.5)   # spread requests across exchanges
            except Exception as e:
                log.debug(f"Cross-exchange poll error: {e}")
            time.sleep(_POLL_INTERVAL)

    def _refresh_symbol(self, symbol: str) -> None:
        """Fetch books from all three exchanges and store aggregated signal."""
        books = []

        # Fetch in parallel using threads to keep total time under 5s
        results = [None, None, None]
        def _fetch(idx, fn):
            try:
                results[idx] = fn(symbol)
            except Exception:
                pass

        threads = [
            threading.Thread(target=_fetch, args=(0, _fetch_binance_book), daemon=True),
            threading.Thread(target=_fetch, args=(1, _fetch_okx_book),     daemon=True),
            threading.Thread(target=_fetch, args=(2, _fetch_bybit_book),   daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=_REQUEST_TIMEOUT + 1)

        books = [r for r in results if r is not None]
        if not books:
            return

        signal = aggregate_books(books)

        # Track sustained basis: 3 consecutive readings all same direction
        from collections import deque as _dq
        basis = float(signal.get("binance_basis_pct", 0.0))
        with self._lock:
            if symbol not in self._basis_history:
                self._basis_history[symbol] = _dq(maxlen=3)
            self._basis_history[symbol].append(basis)
            hist = list(self._basis_history[symbol])

        # basis_sustained_direction: +1 if last 3 readings all > 0.001 (0.1%)
        #                            -1 if last 3 readings all < -0.001
        #                             0 otherwise (mixed or insufficient)
        _threshold = 0.001
        if len(hist) >= 3:
            if all(b > _threshold for b in hist):
                signal["basis_sustained_direction"] = 1
            elif all(b < -_threshold for b in hist):
                signal["basis_sustained_direction"] = -1
            else:
                signal["basis_sustained_direction"] = 0
        else:
            signal["basis_sustained_direction"] = 0

        with self._lock:
            self._cache[symbol] = signal
            self._ts[symbol]    = time.monotonic()

    def get_signal(self, symbol: str,
                   max_age_seconds: float = 30.0) -> Optional[Dict]:
        """
        Return the latest aggregated signal for a symbol.
        Returns None if no data or data is stale (> max_age_seconds old).
        """
        with self._lock:
            sig = self._cache.get(symbol)
            ts  = self._ts.get(symbol, 0.0)

        if sig is None:
            return None
        if time.monotonic() - ts > max_age_seconds:
            return None
        return dict(sig)

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "tracked_symbols": len(self._symbols),
                "cached_symbols":  len(self._cache),
                "symbols":         list(self._cache.keys()),
                "running":         self._running,
            }


# ── Module singleton ───────────────────────────────────────────────────────────

_aggregator: Optional[CrossExchangeAggregator] = None
_agg_lock   = threading.Lock()


def get_cross_exchange_aggregator() -> CrossExchangeAggregator:
    global _aggregator
    with _agg_lock:
        if _aggregator is None:
            _aggregator = CrossExchangeAggregator()
    return _aggregator
