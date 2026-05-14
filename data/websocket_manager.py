"""
WebSocket manager — real-time price feeds using Binance !miniTicker@arr.

Architecture (single stream, all 550+ futures symbols, no subscription limit):
  wss://fstream.binance.com/ws/!miniTicker@arr
  → price_cache updated every ~1 second for ALL symbols
  → zero REST price calls, zero subscription limits
  → per-trade @aggTrade streams for tick-level exit checking

Uses websocket-client (threading, not asyncio) for Windows compatibility.
"""
import threading
import time
import json
from typing import Callable, Dict, List, Optional

from core.logger import get_logger
from core.event_bus import publish, Events

log = get_logger("websocket")

_price_cache:     Dict[str, float] = {}
_ws_last_update:  Dict[str, float] = {}   # symbol → epoch of last WebSocket update
_callbacks:       List[Callable]   = []
_lock             = threading.Lock()
_running          = False
_ticker_thread:   Optional[threading.Thread] = None
_trade_threads:   Dict[str, threading.Thread] = {}

# ── Order book depth cache (populated by @depth5 streams) ─────────────────────
_depth_cache:   Dict[str, Dict] = {}   # symbol → {"bids":[[p,q]…], "asks":[[p,q]…], "ts":float}
_depth_threads: Dict[str, threading.Thread] = {}

# ── Public API ─────────────────────────────────────────────────────────────────

def start(symbols: list = None, market: str = "futures") -> None:
    """Start !miniTicker@arr stream. symbols/market params accepted for API compatibility."""
    global _running, _ticker_thread
    if _running:
        return
    _running = True
    _ticker_thread = threading.Thread(
        target=_run_mini_ticker, daemon=True, name="ws-mini-ticker")
    _ticker_thread.start()
    log.info("WebSocket started — !miniTicker@arr (all futures, no subscription limit)")


def stop() -> None:
    global _running
    _running = False
    log.info("WebSocket stopped")


def subscribe_symbols(symbols: list, full: bool = False) -> None:
    """For open trades: optionally add per-symbol aggTrade stream for tick precision."""
    if full:
        for sym in symbols:
            _start_trade_stream(sym)


def get_price(symbol: str) -> Optional[float]:
    return _price_cache.get(symbol)


def get_ws_age(symbol: str) -> float:
    """Seconds since this symbol last received a WebSocket price update.
    Returns a large number if never received via WebSocket."""
    ts = _ws_last_update.get(symbol)
    return (time.time() - ts) if ts else 9999.0


def get_all_prices() -> Dict[str, float]:
    return dict(_price_cache)


def get_order_book(symbol: str) -> Optional[dict]:
    """Return latest depth snapshot for symbol, or None if not subscribed yet."""
    return _depth_cache.get(symbol)


def start_depth_stream(symbol: str) -> None:
    """Subscribe to Binance futures @depth5 stream for real-time order book."""
    with _lock:
        existing = _depth_threads.get(symbol)
        if existing and existing.is_alive():
            return
    t = threading.Thread(
        target=_run_depth_stream, args=(symbol,),
        daemon=True, name=f"ws-depth-{symbol}")
    with _lock:
        _depth_threads[symbol] = t
    t.start()


def stop_depth_stream(symbol: str) -> None:
    _depth_cache.pop(symbol, None)


def add_price_callback(fn: Callable) -> None:
    if fn not in _callbacks:
        _callbacks.append(fn)


# ── !miniTicker@arr stream (websocket-client, threading) ──────────────────────

def _run_mini_ticker() -> None:
    """
    Connects to Binance futures !miniTicker@arr using websocket-client library.
    Runs in a daemon thread. Auto-reconnects on disconnect.
    """
    import websocket

    def on_message(ws, raw):
        try:
            tickers = json.loads(raw)
            if not isinstance(tickers, list):
                return
            updated = {}
            for t in tickers:
                sym   = t.get("s", "")
                price = t.get("c", "0")
                if sym and price:
                    try:
                        p = float(price)
                        if p > 0:
                            updated[sym] = p
                    except (ValueError, TypeError):
                        pass
            if not updated:
                return
            now = time.time()
            _price_cache.update(updated)
            _ws_last_update.update({s: now for s in updated})
            # Fire callbacks only for symbols that have registered callbacks
            if _callbacks:
                for sym, p in updated.items():
                    for cb in _callbacks:
                        try:
                            cb(sym, p)
                        except Exception:
                            pass
        except Exception as e:
            log.debug(f"miniTicker message error: {e}")

    def on_error(ws, error):
        log.debug(f"miniTicker error: {error}")

    def on_close(ws, code, msg):
        log.debug(f"miniTicker closed (code={code})")

    def on_open(ws):
        log.info("miniTicker stream connected — receiving all futures prices")

    uri = "wss://fstream.binance.com/ws/!miniTicker@arr"

    while _running:
        try:
            ws = websocket.WebSocketApp(
                uri,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
                on_open=on_open,
            )
            ws.run_forever(
                ping_interval=20,
                ping_timeout=10,
                reconnect=5,
            )
        except Exception as e:
            log.debug(f"miniTicker connection error: {e}")
        if _running:
            log.debug("miniTicker reconnecting in 3s...")
            time.sleep(3)


# ── Per-symbol @aggTrade for open trades (tick-level precision) ────────────────

def _start_trade_stream(symbol: str) -> None:
    with _lock:
        if symbol in _trade_threads and _trade_threads[symbol].is_alive():
            return
    t = threading.Thread(
        target=_run_trade_stream, args=(symbol,),
        daemon=True, name=f"ws-{symbol}")
    with _lock:
        _trade_threads[symbol] = t
    t.start()


def _run_trade_stream(symbol: str) -> None:
    import websocket

    def on_message(ws, raw):
        try:
            msg   = json.loads(raw)
            price = float(msg.get("p", 0))
            if price > 0:
                _price_cache[symbol] = price
                _ws_last_update[symbol] = time.time()
                for cb in _callbacks:
                    try:
                        cb(symbol, price)
                    except Exception:
                        pass
        except Exception:
            pass

    uri = f"wss://fstream.binance.com/ws/{symbol.lower()}@aggTrade"
    while _running:
        try:
            ws = websocket.WebSocketApp(uri, on_message=on_message)
            ws.run_forever(ping_interval=20, reconnect=3)
        except Exception:
            pass
        if _running:
            time.sleep(2)


def _run_depth_stream(symbol: str) -> None:
    """
    Subscribe to @depth5@100ms stream for a symbol.
    Updates _depth_cache[symbol] with {"bids":[[price,qty]…], "asks":…, "ts":float}.
    Top-5 levels, updated every 100ms — gives real-time order book pressure.
    """
    import websocket

    def on_message(ws, raw):
        try:
            msg = json.loads(raw)
            bids = msg.get("b", [])   # [[price_str, qty_str], …]
            asks = msg.get("a", [])
            _depth_cache[symbol] = {
                "bids": [[float(p), float(q)] for p, q in bids if float(q) > 0],
                "asks": [[float(p), float(q)] for p, q in asks if float(q) > 0],
                "ts":   time.time(),
            }
        except Exception:
            pass

    def on_error(ws, err):
        log.debug(f"depth stream {symbol} error: {err}")

    sym_lower = symbol.lower()
    uri = f"wss://fstream.binance.com/ws/{sym_lower}@depth5@100ms"
    while _running:
        try:
            ws = websocket.WebSocketApp(uri, on_message=on_message, on_error=on_error)
            ws.run_forever(ping_interval=20, reconnect=3)
        except Exception:
            pass
        if _running:
            time.sleep(3)
