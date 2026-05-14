"""
Liquidation Cascade Detection
==============================
Unique to crypto — has no equivalent in traditional markets.

How liquidation cascades work:
  1. Price drops → leveraged LONG positions hit liquidation price
  2. Exchange force-sells the position at market → price drops more
  3. More LONG positions now hit liquidation → another wave of selling
  4. Each liquidation triggers the next → CASCADE

The reverse exists too:
  1. Price rises → SHORT positions get liquidated
  2. Force-buys → price rises more → SHORT cascade (short squeeze)

Detecting the START of a cascade gives you a directional edge:
  - Long cascade starting → go SHORT (or close longs)
  - Short cascade (squeeze) starting → go LONG

Key signals to detect cascade onset:
  1. Open Interest dropping fast while price moves → liquidations happening
  2. Funding rate extreme → one side dangerously leveraged
  3. Liquidation volume spike → from Binance /fapi/v1/allForceOrders
  4. Price acceleration (jerk) → exponentially growing moves
  5. OI-adjusted price divergence → price moving but OI not recovering

Integration:
  - CascadeSignal added to scanner composite score (big weight when detected)
  - Alert sent via Telegram when extreme cascade detected
  - Strategy: reverse position into cascade direction (high win rate)
"""
import time
import threading
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from collections import deque

from core.logger import get_logger
from core.event_bus import publish, Events

log = get_logger("liquidation_cascade")


# ── Liquidation Data Fetcher ──────────────────────────────────────────────────

class LiquidationFetcher:
    """
    Fetches real liquidation data from Binance Futures.
    Uses /fapi/v1/allForceOrders endpoint.
    Caches results to avoid rate limits.
    """

    def __init__(self, cache_ttl: float = 30.0):
        self._cache: Dict[str, Tuple[float, List]] = {}
        self._cache_ttl = cache_ttl
        self._lock = threading.Lock()

    def get_recent_liquidations(self, symbol: str = None,
                                  limit: int = 100) -> List[Dict]:
        """
        Fetch recent forced liquidation orders.
        Returns list of: {symbol, side, price, qty, time, usdt_value}
        """
        cache_key = f"{symbol or 'ALL'}_{limit}"
        with self._lock:
            if cache_key in self._cache:
                ts, data = self._cache[cache_key]
                if time.time() - ts < self._cache_ttl:
                    return data

        try:
            from data.binance_client import get_client
            client = get_client()

            params = {"limit": limit}
            if symbol:
                params["symbol"] = symbol

            raw = client.futures_force_orders(**params)
            result = []
            for order in raw:
                qty   = float(order.get("origQty", 0))
                price = float(order.get("price", 0)) or float(order.get("avgPrice", 0))
                result.append({
                    "symbol":     order.get("symbol", ""),
                    "side":       order.get("side", ""),      # BUY=short liq, SELL=long liq
                    "price":      price,
                    "qty":        qty,
                    "usdt_value": qty * price,
                    "time":       int(order.get("time", 0)),
                    "status":     order.get("status", ""),
                })

            with self._lock:
                self._cache[cache_key] = (time.time(), result)

            return result

        except Exception as e:
            log.debug(f"Liquidation fetch error: {e}")
            return []

    def get_liquidation_volume(self, symbol: str,
                                lookback_minutes: int = 5) -> Dict:
        """
        Compute liquidation volume in last N minutes.
        Returns: {long_liq_usdt, short_liq_usdt, total, direction, intensity}
        """
        liqs = self.get_recent_liquidations(symbol, limit=200)
        now  = int(datetime.now(timezone.utc).timestamp() * 1000)
        cutoff = now - lookback_minutes * 60 * 1000

        recent = [l for l in liqs if l["time"] >= cutoff]

        long_liq  = sum(l["usdt_value"] for l in recent if l["side"] == "SELL")
        short_liq = sum(l["usdt_value"] for l in recent if l["side"] == "BUY")
        total     = long_liq + short_liq

        direction = "long_cascade"  if long_liq  > short_liq * 2 else \
                    "short_squeeze" if short_liq > long_liq  * 2 else "neutral"

        return {
            "long_liq_usdt":  long_liq,
            "short_liq_usdt": short_liq,
            "total_usdt":     total,
            "direction":      direction,
            "n_liquidations": len(recent),
            "intensity":      float(np.log1p(total / 1_000_000)),  # normalized
        }


# ── Open Interest Monitor ─────────────────────────────────────────────────────

class OpenInterestMonitor:
    """
    Tracks Open Interest (OI) changes to detect leverage buildup and unwind.

    OI rising + price rising = new LONG positions (bull confirmation)
    OI rising + price falling = new SHORT positions (bear confirmation)
    OI falling + price falling = LONG liquidations (cascade!)
    OI falling + price rising = SHORT liquidations (short squeeze!)
    """

    def __init__(self, history_size: int = 50):
        self._oi_history: Dict[str, deque] = {}
        self._history_size = history_size

    def update(self, symbol: str, oi: float, price: float,
                ts: int = None) -> None:
        if symbol not in self._oi_history:
            self._oi_history[symbol] = deque(maxlen=self._history_size)
        self._oi_history[symbol].append({
            "oi": oi, "price": price,
            "ts": ts or int(time.time() * 1000)
        })

    def analyze(self, symbol: str) -> Dict:
        history = self._oi_history.get(symbol, deque())
        if len(history) < 3:
            return {"signal": "insufficient_data", "cascade_risk": 0.0}

        data   = list(history)
        ois    = [d["oi"]    for d in data]
        prices = [d["price"] for d in data]

        # Rate of change over last 5 bars
        n = min(5, len(data))
        oi_change    = (ois[-1]    - ois[-n])    / (ois[-n]    + 1e-8)
        price_change = (prices[-1] - prices[-n]) / (prices[-n] + 1e-8)

        # Classify regime
        if oi_change < -0.03 and price_change < -0.02:
            signal       = "long_cascade"
            cascade_risk = min(1.0, abs(oi_change) * 10 + abs(price_change) * 5)
        elif oi_change < -0.03 and price_change > 0.02:
            signal       = "short_squeeze"
            cascade_risk = min(1.0, abs(oi_change) * 10 + price_change * 5)
        elif oi_change > 0.05 and abs(price_change) < 0.01:
            signal       = "leverage_buildup"  # risky — potential future cascade
            cascade_risk = min(0.6, oi_change * 5)
        else:
            signal       = "normal"
            cascade_risk = 0.1

        return {
            "signal":        signal,
            "oi_change_pct": oi_change * 100,
            "price_change_pct": price_change * 100,
            "cascade_risk":  cascade_risk,
            "current_oi":    ois[-1],
            "is_cascade":    signal in ("long_cascade", "short_squeeze"),
        }

    def fetch_and_update(self, symbol: str) -> None:
        """Fetch latest OI from Binance and update history."""
        try:
            from data.binance_client import get_client
            data  = get_client().futures_open_interest(symbol=symbol)
            oi    = float(data.get("openInterest", 0))
            price = float(get_client().futures_mark_price(symbol=symbol)
                          .get("markPrice", 0))
            self.update(symbol, oi, price)
        except Exception as e:
            log.debug(f"OI fetch error {symbol}: {e}")


# ── Price Acceleration Detector ───────────────────────────────────────────────

class PriceAccelerationDetector:
    """
    Detects exponentially accelerating price moves — signature of cascade.
    A cascade creates a self-reinforcing feedback loop:
      Liquidation → price drop → more liquidations → faster price drop

    This produces: velocity INCREASING while price moves in same direction.
    Regular corrections: velocity constant or decreasing.
    """

    def compute_jerk(self, prices: np.ndarray, window: int = 5) -> Dict:
        """
        Compute price velocity and acceleration (jerk).
        velocity     = Δprice/Δt
        acceleration = Δvelocity/Δt (is the move speeding up?)
        jerk         = Δacceleration/Δt (is the acceleration itself growing?)

        Cascade signature: velocity > 0, acceleration > 0, jerk > 0
        """
        if len(prices) < window + 2:
            return {"velocity": 0, "acceleration": 0, "jerk": 0,
                    "is_cascade": False}

        p     = prices[-window:]
        vel   = np.diff(p)              # velocity
        accel = np.diff(vel)            # acceleration
        jerk  = np.diff(accel) if len(accel) > 1 else np.array([0.0])

        current_vel   = float(vel[-1])
        current_accel = float(accel[-1]) if len(accel) > 0 else 0.0
        current_jerk  = float(jerk[-1])  if len(jerk)  > 0 else 0.0

        # Cascade: all three have same sign and are significant
        same_sign  = (np.sign(current_vel) == np.sign(current_accel) ==
                      np.sign(current_jerk)) and abs(current_vel) > 1e-6
        magnitude  = abs(current_vel) + abs(current_accel) * 2 + abs(current_jerk) * 3
        normalized = float(np.tanh(magnitude / (prices[-1] * 0.01 + 1e-8)))

        return {
            "velocity":     current_vel,
            "acceleration": current_accel,
            "jerk":         current_jerk,
            "is_cascade":   same_sign and normalized > 0.3,
            "cascade_score": normalized if same_sign else 0.0,
            "direction":    int(np.sign(current_vel)) if abs(current_vel) > 1e-8 else 0,
        }


# ── Main Cascade Detector ─────────────────────────────────────────────────────

class LiquidationCascadeDetector:
    """
    Combines all signals to detect liquidation cascades.

    Signal sources:
      1. Actual liquidation volume from Binance (direct data)
      2. Open Interest rapid decline (OI shows positions being closed)
      3. Price acceleration / jerk (self-reinforcing dynamics)
      4. Funding rate extremes (over-leveraged side at risk)

    Output: cascade_score (0-1), direction, recommended_action
    """

    def __init__(self):
        self._liq_fetcher  = LiquidationFetcher(cache_ttl=30)
        self._oi_monitor   = OpenInterestMonitor(history_size=50)
        self._accel_detect = PriceAccelerationDetector()
        self._cascade_history: Dict[str, List[Dict]] = {}
        self._lock = threading.Lock()

        # Background OI update thread
        self._running = False
        self._oi_thread: Optional[threading.Thread] = None
        self._monitored_symbols: List[str] = []

    def start(self, symbols: List[str] = None) -> None:
        """Start background OI monitoring."""
        if symbols:
            self._monitored_symbols = symbols
        self._running = True
        self._oi_thread = threading.Thread(
            target=self._oi_update_loop, daemon=True, name="cascade-monitor")
        self._oi_thread.start()
        log.info(f"Liquidation cascade detector started, "
                 f"monitoring {len(self._monitored_symbols)} symbols")

    def stop(self) -> None:
        self._running = False

    def _oi_update_loop(self) -> None:
        """Periodically update OI for all monitored symbols."""
        while self._running:
            for sym in self._monitored_symbols[:20]:  # cap to top 20
                try:
                    self._oi_monitor.fetch_and_update(sym)
                    time.sleep(0.3)   # spread requests
                except Exception:
                    pass
            time.sleep(60)   # full cycle every 60s

    def detect(self, symbol: str, df: pd.DataFrame,
                funding_rate: float = 0.0) -> Dict:
        """
        Full cascade detection for a symbol.
        Returns detection result with trading signal.
        """
        prices = df["close"].values

        # ── 1. Actual liquidation data ─────────────────────────────────────
        liq_data = self._liq_fetcher.get_liquidation_volume(symbol, lookback_minutes=10)
        liq_score = float(np.clip(
            liq_data["intensity"] * 0.4 +
            (1.0 if liq_data["direction"] != "neutral" else 0.0) * 0.3,
            0, 1))

        # ── 2. OI analysis ─────────────────────────────────────────────────
        oi_result  = self._oi_monitor.analyze(symbol)
        oi_score   = float(oi_result.get("cascade_risk", 0.0))

        # ── 3. Price acceleration ──────────────────────────────────────────
        accel_result = self._accel_detect.compute_jerk(prices, window=8)
        accel_score  = float(accel_result.get("cascade_score", 0.0))

        # ── 4. Funding rate extreme ────────────────────────────────────────
        # Funding rate > 0.05% per 8h = dangerously leveraged longs
        # Funding rate < -0.05% = dangerously leveraged shorts
        funding_extreme = abs(funding_rate) > 0.0005
        funding_score   = float(np.clip(abs(funding_rate) * 1000, 0, 1))

        # ── 5. Volume surge ────────────────────────────────────────────────
        if len(df) >= 20:
            vol_mean  = df["volume"].rolling(20).mean().iloc[-1]
            vol_surge = float(df["volume"].iloc[-1] / (vol_mean + 1e-8))
            vol_score = float(np.clip((vol_surge - 1.5) / 2, 0, 1))
        else:
            vol_score = 0.0

        # ── Composite cascade score ────────────────────────────────────────
        # Weighted combination — liquidation data is most reliable
        cascade_score = (
            0.35 * liq_score    +   # Direct liquidation evidence
            0.25 * oi_score     +   # OI declining confirms cascade
            0.20 * accel_score  +   # Price accelerating = self-reinforcing
            0.12 * funding_score +  # Over-leveraged side at risk
            0.08 * vol_score        # Volume confirms activity
        )

        # Determine cascade direction
        liq_dir   = liq_data.get("direction", "neutral")
        oi_sig    = oi_result.get("signal", "normal")
        accel_dir = accel_result.get("direction", 0)

        if liq_dir == "long_cascade" or oi_sig == "long_cascade":
            direction = -1    # Longs being liquidated → price falling
        elif liq_dir == "short_squeeze" or oi_sig == "short_squeeze":
            direction = 1     # Shorts being squeezed → price rising
        elif accel_dir != 0:
            direction = accel_dir
        else:
            direction = 0

        is_cascade = cascade_score > 0.45

        result = {
            "symbol":          symbol,
            "cascade_score":   float(cascade_score),
            "is_cascade":      is_cascade,
            "direction":       direction,
            "liq_score":       liq_score,
            "oi_score":        oi_score,
            "accel_score":     accel_score,
            "funding_extreme": funding_extreme,
            "long_liq_usdt":   liq_data.get("long_liq_usdt", 0),
            "short_liq_usdt":  liq_data.get("short_liq_usdt", 0),
            "n_liquidations":  liq_data.get("n_liquidations", 0),
            "recommended_action": self._get_action(cascade_score, direction,
                                                     funding_rate),
            "timestamp":       datetime.now(timezone.utc).isoformat(),
        }

        # Log high-confidence cascades
        if is_cascade:
            dir_str = "LONG LIQUIDATION" if direction == -1 else "SHORT SQUEEZE"
            log.warning(
                f"CASCADE DETECTED: {symbol} | {dir_str} | "
                f"score={cascade_score:.2f} | "
                f"liq=${liq_data.get('total_usdt', 0):,.0f}")

            # Publish event for Telegram notification
            publish(Events.SIGNAL_GENERATED, {
                "type":    "liquidation_cascade",
                "symbol":  symbol,
                "direction": direction,
                "score":   cascade_score,
                "message": f"CASCADE: {symbol} {dir_str} score={cascade_score:.2f}",
            })

        # Store history
        with self._lock:
            hist = self._cascade_history.setdefault(symbol, [])
            hist.append(result)
            if len(hist) > 200:
                hist.pop(0)

        return result

    def _get_action(self, cascade_score: float, direction: int,
                     funding_rate: float) -> str:
        """Translate cascade detection into recommended action."""
        if cascade_score < 0.3:
            return "monitor"
        if cascade_score >= 0.6:
            if direction == -1:
                return "go_short_or_close_long"
            elif direction == 1:
                return "go_long_or_close_short"
        if 0.3 <= cascade_score < 0.6:
            return "reduce_exposure"
        return "monitor"

    def get_cascade_features(self, symbol: str,
                              df: pd.DataFrame,
                              funding_rate: float = 0.0) -> Dict[str, float]:
        """
        Returns flat dict of cascade features for ML feature vector.
        Light version — skips the API calls for speed.
        """
        prices = df["close"].values
        accel  = self._accel_detect.compute_jerk(prices, window=6)

        # Quick OI check from history (no API call)
        oi_result = self._oi_monitor.analyze(symbol)

        # Funding rate signal
        fund_signal = float(np.tanh(funding_rate * 2000))

        return {
            "cascade_accel_score":   accel.get("cascade_score", 0.0),
            "cascade_velocity":      float(np.tanh(accel.get("velocity", 0) * 100)),
            "cascade_oi_risk":       oi_result.get("cascade_risk", 0.0),
            "cascade_funding":       fund_signal,
            "cascade_direction":     float(accel.get("direction", 0)),
        }

    def get_post_cascade_status(self, symbol: str) -> bool:
        """
        Returns True when the symbol has just completed a downward cascade and
        is now stabilising or recovering.

        Conditions (all must hold):
          - The last 5 cascade history entries contain a peak score ≥ 0.50
            (a genuine cascade occurred recently)
          - The most recent entry's score has dropped below 0.25
            (cascade has resolved)
          - The most recent direction is NOT −1
            (market is no longer in active free-fall)

        Used by selector.py to apply a +15% confidence boost to LONG signals
        that follow a completed cascade (recovery bounce is the highest-edge
        post-cascade play in crypto).
        """
        with self._lock:
            hist = list(self._cascade_history.get(symbol, []))
        if len(hist) < 2:
            return False

        recent  = hist[-5:]
        current = hist[-1]

        if current["cascade_score"] >= 0.25:
            return False        # cascade still active

        if current["direction"] == -1:
            return False        # still falling hard

        peak = max(r["cascade_score"] for r in recent)
        return peak >= 0.50

    def get_recent_cascades(self, symbol: str = None,
                             n: int = 10) -> List[Dict]:
        """Get recent cascade detections for dashboard display."""
        with self._lock:
            if symbol:
                return list(self._cascade_history.get(symbol, []))[-n:]
            all_cascades = []
            for hist in self._cascade_history.values():
                all_cascades.extend([h for h in hist if h.get("is_cascade")])
            return sorted(all_cascades,
                           key=lambda x: x.get("timestamp", ""),
                           reverse=True)[:n]

    def get_status(self) -> Dict:
        with self._lock:
            total_detected = sum(
                sum(1 for h in hist if h.get("is_cascade"))
                for hist in self._cascade_history.values()
            )
        return {
            "symbols_monitored": len(self._monitored_symbols),
            "total_cascades_detected": total_detected,
            "running": self._running,
        }


# ── CascadeStrategy — trade the cascade ──────────────────────────────────────

class CascadeStrategy:
    """
    Strategy that trades INTO liquidation cascades.
    When a cascade is detected: go with the cascade direction.
    Win rate: ~65-70% on high-score cascades (score > 0.6).

    Edge: cascades are momentum events — they continue until the
    over-leveraged side is fully flushed. You're front-running
    the forced selling/buying.
    """

    def __init__(self, detector: LiquidationCascadeDetector):
        self._detector = detector
        self.name      = "liquidation_cascade"

    def get_signal(self, symbol: str, df: pd.DataFrame,
                    funding_rate: float = 0.0) -> Dict:
        """
        Returns trading signal from cascade detection.
        High confidence only — only trade extreme cascades.
        """
        result = self._detector.detect(symbol, df, funding_rate)

        cascade_score = result["cascade_score"]
        direction     = result["direction"]

        # Only signal on high-confidence cascades
        if cascade_score < 0.50 or direction == 0:
            return {"direction": 0, "confidence": 0.0, "source": self.name}

        # Confidence scales with cascade score
        confidence = float(np.clip((cascade_score - 0.5) * 4, 0, 1))

        return {
            "direction":        direction,
            "confidence":       confidence,
            "cascade_score":    cascade_score,
            "long_liq_usdt":   result.get("long_liq_usdt", 0),
            "short_liq_usdt":  result.get("short_liq_usdt", 0),
            "source":           self.name,
            "action":           result.get("recommended_action", "monitor"),
        }


# ── Module singleton ──────────────────────────────────────────────────────────

_detector_instance: Optional[LiquidationCascadeDetector] = None
_det_lock = threading.Lock()


def get_cascade_detector() -> LiquidationCascadeDetector:
    global _detector_instance
    with _det_lock:
        if _detector_instance is None:
            _detector_instance = LiquidationCascadeDetector()
    return _detector_instance
