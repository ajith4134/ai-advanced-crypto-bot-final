"""
Binance REST API client wrapper.
Handles futures, spot, account info, order placement, and market data fetching.
All calls are retry-safe with exponential backoff.
"""
import time
import functools
from typing import Optional, List, Dict, Any

from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceRequestException

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("binance_client")

_client: Optional[Client] = None


def get_client() -> Client:
    global _client
    if _client is None:
        api_key    = cfg.cred("binance.api_key", "")
        api_secret = cfg.cred("binance.api_secret", "")
        testnet    = cfg.cred("binance.testnet", False)
        _client = Client(api_key, api_secret, testnet=testnet, requests_params={"timeout": 10})
        log.info(f"Binance client initialized (testnet={testnet})")
    return _client


def _retry(max_attempts: int = 3, delay: float = 1.0):
    # Error codes that are permanent — retrying is pointless and noisy.
    _NO_RETRY_CODES = {
        -1121,  # Invalid symbol (symbol delisted or misspelled)
        -1100,  # Illegal characters in parameter
        -1130,  # Invalid value for parameter (e.g. bad 'limit')
    }

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except BinanceAPIException as e:
                    if getattr(e, "code", None) in _NO_RETRY_CODES:
                        # Permanent error — fail silently at debug level, no retry
                        log.debug(f"{fn.__name__} skipped (permanent error {e.code}): {e.message}")
                        raise
                    if attempt == max_attempts:
                        raise
                    log.warning(f"{fn.__name__} attempt {attempt} failed: {e}. Retrying...")
                    time.sleep(delay * attempt)
                except BinanceRequestException as e:
                    if attempt == max_attempts:
                        raise
                    log.warning(f"{fn.__name__} attempt {attempt} failed: {e}. Retrying...")
                    time.sleep(delay * attempt)
        return wrapper
    return decorator


# ── Market Data ────────────────────────────────────────────────────────────────

@_retry()
def get_futures_symbols() -> List[str]:
    info = get_client().futures_exchange_info()
    return [s["symbol"] for s in info["symbols"]
            if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"]


@_retry()
def get_spot_symbols() -> List[str]:
    info = get_client().get_exchange_info()
    return [s["symbol"] for s in info["symbols"]
            if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"]


@_retry()
def get_klines(symbol: str, interval: str, limit: int = 500,
               futures: bool = True) -> List[List]:
    if futures:
        return get_client().futures_klines(symbol=symbol, interval=interval, limit=limit)
    return get_client().get_klines(symbol=symbol, interval=interval, limit=limit)


@_retry()
def get_ticker_24h(symbol: str = None, futures: bool = True) -> Any:
    c = get_client()
    if futures:
        return c.futures_ticker(symbol=symbol) if symbol else c.futures_ticker()
    return c.get_ticker(symbol=symbol) if symbol else c.get_ticker()


@_retry()
def get_order_book(symbol: str, limit: int = 20, futures: bool = True) -> Dict:
    c = get_client()
    if futures:
        return c.futures_order_book(symbol=symbol, limit=limit)
    return c.get_order_book(symbol=symbol, limit=limit)


@_retry()
def get_mark_price(symbol: str) -> Dict:
    return get_client().futures_mark_price(symbol=symbol)


@_retry()
def get_funding_rate(symbol: str, limit: int = 10) -> List[Dict]:
    return get_client().futures_funding_rate(symbol=symbol, limit=limit)


@_retry()
def get_open_interest(symbol: str) -> Dict:
    return get_client().futures_open_interest(symbol=symbol)


@_retry()
def get_long_short_ratio(symbol: str, period: str = "1h", limit: int = 10) -> List[Dict]:
    return get_client().futures_top_longshort_position_ratio(
        symbol=symbol, period=period, limit=limit
    )


@_retry()
def get_liquidation_orders(symbol: str = None) -> List[Dict]:
    if symbol:
        return get_client().futures_liquidation_orders(symbol=symbol)
    return get_client().futures_liquidation_orders()


# ── Account & Orders ───────────────────────────────────────────────────────────

@_retry()
def get_futures_account() -> Dict:
    return get_client().futures_account()


@_retry()
def get_spot_account() -> Dict:
    return get_client().get_account()


@_retry()
def get_futures_position(symbol: str = None) -> List[Dict]:
    positions = get_client().futures_position_information(symbol=symbol)
    return [p for p in positions if float(p["positionAmt"]) != 0]


@_retry()
def set_leverage(symbol: str, leverage: int) -> Dict:
    return get_client().futures_change_leverage(symbol=symbol, leverage=leverage)


@_retry()
def set_margin_type(symbol: str, margin_type: str = "ISOLATED") -> Dict:
    try:
        return get_client().futures_change_margin_type(
            symbol=symbol, marginType=margin_type
        )
    except BinanceAPIException as e:
        if "No need to change margin type" in str(e):
            return {}
        raise


@_retry()
def place_futures_market_order(symbol: str, side: str, quantity: float) -> Dict:
    return get_client().futures_create_order(
        symbol=symbol, side=side, type="MARKET", quantity=quantity
    )


@_retry()
def place_futures_limit_order(symbol: str, side: str, quantity: float,
                               price: float) -> Dict:
    return get_client().futures_create_order(
        symbol=symbol, side=side, type="LIMIT",
        quantity=quantity, price=price,
        timeInForce="GTC"
    )


@_retry()
def place_futures_stop_market(symbol: str, side: str, quantity: float,
                               stop_price: float) -> Dict:
    return get_client().futures_create_order(
        symbol=symbol, side=side, type="STOP_MARKET",
        quantity=quantity, stopPrice=stop_price,
        closePosition=True
    )


@_retry()
def place_futures_take_profit_market(symbol: str, side: str, quantity: float,
                                      stop_price: float) -> Dict:
    return get_client().futures_create_order(
        symbol=symbol, side=side, type="TAKE_PROFIT_MARKET",
        quantity=quantity, stopPrice=stop_price,
        closePosition=True
    )


@_retry()
def cancel_order(symbol: str, order_id: int, futures: bool = True) -> Dict:
    c = get_client()
    if futures:
        return c.futures_cancel_order(symbol=symbol, orderId=order_id)
    return c.cancel_order(symbol=symbol, orderId=order_id)


@_retry()
def cancel_all_orders(symbol: str) -> Dict:
    return get_client().futures_cancel_all_open_orders(symbol=symbol)


@_retry()
def close_all_positions() -> List[Dict]:
    results = []
    positions = get_futures_position()
    for pos in positions:
        sym = pos["symbol"]
        amt = float(pos["positionAmt"])
        side = "SELL" if amt > 0 else "BUY"
        try:
            result = place_futures_market_order(sym, side, abs(amt))
            results.append(result)
            log.info(f"Closed position: {sym} qty={abs(amt)}")
        except Exception as e:
            log.error(f"Failed to close {sym}: {e}")
    return results


@_retry()
def get_symbol_info(symbol: str, futures: bool = True) -> Optional[Dict]:
    if futures:
        info = get_client().futures_exchange_info()
        for s in info["symbols"]:
            if s["symbol"] == symbol:
                return s
    else:
        info = get_client().get_exchange_info()
        for s in info["symbols"]:
            if s["symbol"] == symbol:
                return s
    return None


def get_price_precision(symbol: str, futures: bool = True) -> int:
    info = get_symbol_info(symbol, futures)
    if not info:
        return 2
    for f in info.get("filters", []):
        if f["filterType"] == "PRICE_FILTER":
            tick = f["tickSize"].rstrip("0")
            if "." in tick:
                return len(tick.split(".")[1])
    return 2


def get_quantity_precision(symbol: str, futures: bool = True) -> int:
    info = get_symbol_info(symbol, futures)
    if not info:
        return 3
    return info.get("quantityPrecision", 3)


# ── Unified aliases used by live_trader ───────────────────────────────────────

def place_order(symbol: str, side: str, order_type: str, quantity: float,
                price: float = None, stop_price: float = None,
                reduce_only: bool = False) -> Dict:
    """Unified order placement — routes to the correct futures order function."""
    order_type = order_type.upper()
    if order_type == "MARKET":
        return place_futures_market_order(symbol, side, quantity,
                                          reduce_only=reduce_only)
    elif order_type == "LIMIT" and price:
        return place_futures_limit_order(symbol, side, quantity, price,
                                         reduce_only=reduce_only)
    elif order_type == "STOP_MARKET" and stop_price:
        return place_futures_stop_market(symbol, side, quantity, stop_price,
                                         reduce_only=reduce_only)
    elif order_type == "TAKE_PROFIT_MARKET" and stop_price:
        return place_futures_take_profit_market(symbol, side, quantity,
                                                stop_price, reduce_only=reduce_only)
    else:
        return place_futures_market_order(symbol, side, quantity,
                                          reduce_only=reduce_only)


@_retry()
def get_account_balance() -> Dict:
    """Returns dict of asset → {available, total} for futures account."""
    balances = get_client().futures_account_balance()
    result = {}
    for b in balances:
        result[b["asset"]] = {
            "available": float(b.get("availableBalance", 0)),
            "total":     float(b.get("balance", 0)),
        }
    return result


@_retry()
def get_position_info() -> List[Dict]:
    """Returns all futures positions (including zero-size ones)."""
    return get_client().futures_position_information()


@_retry()
def get_open_orders(symbol: str = None) -> List[Dict]:
    """Returns open orders for a symbol or all symbols."""
    if symbol:
        return get_client().futures_get_open_orders(symbol=symbol)
    return get_client().futures_get_open_orders()
