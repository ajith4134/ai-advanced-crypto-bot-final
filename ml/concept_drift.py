"""
Concept Drift Detection — detects when market statistical properties shift
so the bot knows to retrain models urgently rather than waiting for a schedule.

Three detectors implemented:
  1. ADWIN (ADaptive WINdowing) — most robust, variable window size
  2. DDM  (Drift Detection Method) — fast, error-rate based
  3. KSWIN (Kolmogorov-Smirnov Windowed) — distribution-based, catches subtle shifts

Monitored signals:
  - Model prediction error rate (did the model stop being right?)
  - Price return distribution (did the market change character?)
  - Volatility regime shift (did vol structure change?)
  - Feature distribution drift (are indicators behaving differently?)

When drift is detected:
  - Publishes Events.CONCEPT_DRIFT event
  - Logs WARNING with drift details
  - Triggers incremental model retraining via MasterTrainer
  - Resets HMM regime model
"""
import threading
import time
import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone

from core.logger import get_logger
from core.event_bus import publish, Events

log = get_logger("concept_drift")


# ── ADWIN Detector ─────────────────────────────────────────────────────────────

class ADWIN:
    """
    ADaptive WINdowing algorithm (Bifet & Gavalda, 2007).
    Maintains a variable-size window of recent values.
    Detects drift when the mean of two sub-windows differs significantly.

    Gold standard for concept drift detection — used in production ML systems.
    """

    def __init__(self, delta: float = 0.002):
        self.delta       = delta   # confidence parameter (lower = more sensitive)
        self.window:     List[float] = []
        self.total       = 0.0
        self.variance    = 0.0
        self.width       = 0
        self.n_detections = 0
        self._lock       = threading.Lock()

    def add_element(self, value: float) -> bool:
        """Add a new observation. Returns True if drift detected."""
        with self._lock:
            self.window.append(value)
            self.width += 1
            self.total += value
            # Incremental variance update (Welford)
            if self.width > 1:
                old_mean = (self.total - value) / (self.width - 1)
                self.variance += (value - old_mean) * (value - self.total / self.width)

            # Check for drift by scanning all split points
            if self._detect_change():
                self.n_detections += 1
                return True
        return False

    def _detect_change(self) -> bool:
        n    = self.width
        if n < 30:
            return False

        mean = self.total / n
        # Test each possible split point
        n0   = 0
        sum0 = 0.0
        for i in range(n - 1):
            n0   += 1
            sum0 += self.window[i]
            n1    = n - n0
            sum1  = self.total - sum0
            m0    = sum0 / n0
            m1    = sum1 / n1

            # Hoeffding bound
            epsilon = np.sqrt((1 / (2 * n0) + 1 / (2 * n1)) *
                              np.log(4 * n / self.delta))

            if abs(m0 - m1) >= epsilon:
                # Drift detected — shrink window to recent half
                keep = max(1, n // 2)
                kept  = self.window[-keep:]
                self.window  = kept
                self.width   = len(kept)
                self.total   = sum(kept)
                self.variance = float(np.var(kept)) * len(kept)
                return True
        return False

    def get_mean(self) -> float:
        with self._lock:
            return self.total / self.width if self.width > 0 else 0.0

    def reset(self) -> None:
        with self._lock:
            self.window.clear()
            self.total = self.variance = 0.0
            self.width = 0


# ── DDM Detector ───────────────────────────────────────────────────────────────

class DDM:
    """
    Drift Detection Method (Gama et al., 2004).
    Tracks error rate — warns when error exceeds μ + 2σ, drifts at μ + 3σ.
    Fast and lightweight. Best for monitoring model prediction accuracy.
    """

    def __init__(self, warning_level: float = 2.0, drift_level: float = 3.0,
                 min_instances: int = 30):
        self.warning_level  = warning_level
        self.drift_level    = drift_level
        self.min_instances  = min_instances
        self._n    = 0
        self._p    = 1.0    # error rate
        self._s    = 0.0    # std dev
        self._p_min = float('inf')
        self._s_min = float('inf')
        self.in_warning = False
        self.n_warnings = 0
        self.n_drifts   = 0

    def add_element(self, error: float) -> str:
        """
        Add prediction error (1=wrong, 0=correct).
        Returns: 'drift', 'warning', or 'normal'
        """
        self._n += 1
        self._p += (error - self._p) / self._n
        self._s  = np.sqrt(self._p * (1 - self._p) / self._n)

        if self._n < self.min_instances:
            return "normal"

        if self._p + self._s <= self._p_min + self._s_min:
            self._p_min = self._p
            self._s_min = self._s

        bound_warn  = self._p_min + self.warning_level * self._s_min
        bound_drift = self._p_min + self.drift_level   * self._s_min

        if self._p + self._s >= bound_drift:
            self._reset()
            self.n_drifts += 1
            return "drift"
        elif self._p + self._s >= bound_warn:
            self.in_warning = True
            self.n_warnings += 1
            return "warning"
        else:
            self.in_warning = False
            return "normal"

    def _reset(self) -> None:
        self._n = 0
        self._p = 1.0
        self._s = 0.0
        self._p_min = float('inf')
        self._s_min = float('inf')
        self.in_warning = False


# ── KSWIN Detector ─────────────────────────────────────────────────────────────

class KSWIN:
    """
    Kolmogorov-Smirnov Windowed test (Raab et al., 2020).
    Detects drift in the full distribution (not just mean/variance).
    Best for catching subtle distributional changes like fat tail emergence.
    """

    def __init__(self, alpha: float = 0.005, window_size: int = 100,
                 stat_size: int = 30):
        self.alpha       = alpha
        self.window_size = window_size
        self.stat_size   = stat_size
        self.window: deque = deque(maxlen=window_size)
        self.n_drifts    = 0

    def add_element(self, value: float) -> bool:
        """Returns True if KS test detects distributional drift."""
        self.window.append(value)
        if len(self.window) < self.window_size:
            return False

        from scipy.stats import ks_2samp
        recent  = list(self.window)[-self.stat_size:]
        older   = list(self.window)[:-self.stat_size]

        if len(older) < self.stat_size:
            return False

        stat, p_value = ks_2samp(older, recent)
        if p_value < self.alpha:
            self.n_drifts += 1
            return True
        return False


# ── ConceptDriftMonitor ────────────────────────────────────────────────────────

class ConceptDriftMonitor:
    """
    Orchestrates all drift detectors across multiple monitored signals.
    Runs as a background thread, publishes Events.CONCEPT_DRIFT when drift found.
    Triggers urgent model retraining via MasterTrainer.
    """

    def __init__(self, trainer=None, check_interval: float = 30.0):
        self._trainer         = trainer   # MasterTrainer ref (injected)
        self._check_interval  = check_interval
        self._running         = False
        self._thread: Optional[threading.Thread] = None
        self._lock            = threading.Lock()

        # Per-symbol, per-signal detectors
        self._adwin: Dict[str, ADWIN] = {}      # return distribution drift
        self._ddm:   Dict[str, DDM]   = {}      # model error drift
        self._kswin: Dict[str, KSWIN] = {}      # full distribution drift

        # Global market detectors
        self._vol_adwin   = ADWIN(delta=0.01)   # volatility drift
        self._spread_adwin = ADWIN(delta=0.01)  # bid-ask spread drift

        # Drift history
        self._drift_log: List[Dict] = []
        self._last_retrain: Optional[datetime] = None
        self._min_retrain_interval_minutes = 30  # don't retrain more than once per 30min

        # Model accuracy tracking per symbol
        self._predictions: Dict[str, deque] = {}  # symbol → deque of (predicted, actual)

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._monitor_loop, daemon=True, name="drift-monitor")
        self._thread.start()
        log.info("Concept drift monitor started")

    def stop(self) -> None:
        self._running = False

    # ── Data ingestion ─────────────────────────────────────────────────────────

    def record_price_return(self, symbol: str, ret: float) -> None:
        """Call after each bar close with the price return."""
        if symbol not in self._adwin:
            self._adwin[symbol]  = ADWIN(delta=0.002)
            self._kswin[symbol]  = KSWIN(alpha=0.005, window_size=100)

        adwin_drift = self._adwin[symbol].add_element(ret)
        kswin_drift = self._kswin[symbol].add_element(ret)

        if adwin_drift:
            self._on_drift_detected(symbol, "price_return_adwin",
                                    f"ADWIN: Return distribution shifted for {symbol}")
        if kswin_drift:
            self._on_drift_detected(symbol, "price_return_kswin",
                                    f"KSWIN: Full distribution change for {symbol}")

    def record_prediction_outcome(self, symbol: str,
                                   predicted_direction: int,
                                   actual_direction: int) -> None:
        """Record whether the model's direction prediction was correct."""
        if symbol not in self._ddm:
            self._ddm[symbol] = DDM(warning_level=2.0, drift_level=3.0)
        if symbol not in self._predictions:
            self._predictions[symbol] = deque(maxlen=200)

        error = 0 if predicted_direction == actual_direction else 1
        self._predictions[symbol].append(error)
        status = self._ddm[symbol].add_element(float(error))

        if status == "drift":
            recent_errors = list(self._predictions[symbol])[-30:]
            error_rate = np.mean(recent_errors)
            self._on_drift_detected(symbol, "model_accuracy_ddm",
                f"DDM: Model accuracy drifted for {symbol} "
                f"(recent error rate: {error_rate:.1%})")
        elif status == "warning":
            log.debug(f"DDM warning: model accuracy declining for {symbol}")

    def record_volatility(self, vol: float) -> None:
        """Record market-wide volatility (ATR%)."""
        if self._vol_adwin.add_element(vol):
            self._on_drift_detected("MARKET", "volatility_regime",
                                    f"ADWIN: Volatility regime changed "
                                    f"(current mean={self._vol_adwin.get_mean():.4f})")

    def record_feature_value(self, symbol: str, feature_name: str,
                              value: float) -> None:
        """Monitor drift in individual feature distributions."""
        key = f"{symbol}_{feature_name}"
        if key not in self._adwin:
            self._adwin[key] = ADWIN(delta=0.01)
        if self._adwin[key].add_element(value):
            self._on_drift_detected(symbol, f"feature_{feature_name}",
                f"Feature drift: {feature_name} distribution shifted for {symbol}")

    def record_feature_drift(self, drift_report: dict) -> None:
        """
        Receive a feature importance drift signal from FeatureDriftDetector.
        Logs it as a drift event so the dashboard and retrain pipeline see it.
        """
        dropped = drift_report.get("dropped", [])
        msg = (f"Feature importance drift: {[n for n, _ in dropped]} "
               f"dropped from top-5 ranking")
        self._on_drift_detected("portfolio", "feature_importance_drift", msg)

    # ── Drift handling ─────────────────────────────────────────────────────────

    def _on_drift_detected(self, symbol: str, drift_type: str, message: str) -> None:
        now = datetime.now(timezone.utc)

        entry = {
            "timestamp":  now.isoformat(),
            "symbol":     symbol,
            "drift_type": drift_type,
            "message":    message,
        }
        with self._lock:
            self._drift_log.append(entry)
            if len(self._drift_log) > 500:
                self._drift_log.pop(0)

        log.warning(f"CONCEPT DRIFT DETECTED | {message}")

        # Publish event for dashboard and notifications
        publish(Events.CONCEPT_DRIFT if hasattr(Events, 'CONCEPT_DRIFT')
                else "concept.drift", entry)

        # Trigger urgent retraining if not retrained recently
        self._maybe_trigger_retrain(symbol, drift_type)

    def _maybe_trigger_retrain(self, symbol: str, drift_type: str) -> None:
        now = datetime.now(timezone.utc)

        # Throttle: don't retrain more often than every 30 minutes
        if self._last_retrain:
            minutes_since = (now - self._last_retrain).total_seconds() / 60
            if minutes_since < self._min_retrain_interval_minutes:
                log.debug(f"Drift detected but retrain throttled "
                          f"({minutes_since:.0f}min since last retrain)")
                return

        if self._trainer is None:
            return

        self._last_retrain = now
        log.info(f"Triggering urgent model retraining due to {drift_type} drift")

        import threading
        def _retrain():
            try:
                # Get current top symbols from scanner
                symbols = [symbol] if symbol != "MARKET" else []
                try:
                    import sys
                    if "trading.scanner" in sys.modules:
                        from trading.scanner import SymbolScanner
                        # Try to get scanner instance
                        for obj in gc_objects():
                            if isinstance(obj, SymbolScanner):
                                top = obj.get_top_symbols(10)
                                symbols = [s.symbol for s in top]
                                break
                except Exception:
                    pass

                if not symbols:
                    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT",
                               "SOLUSDT", "XRPUSDT"]

                self._trainer.incremental_update()
                log.info(f"Urgent retraining complete after drift detection")
            except Exception as e:
                log.error(f"Urgent retrain failed: {e}")

        t = threading.Thread(target=_retrain, daemon=True, name="urgent-retrain")
        t.start()

    # ── Monitor loop ───────────────────────────────────────────────────────────

    def _monitor_loop(self) -> None:
        """Periodic check of drift statistics."""
        while self._running:
            try:
                self._check_feature_drift()
            except Exception as e:
                log.debug(f"Drift monitor loop error: {e}")
            time.sleep(self._check_interval)

    def _check_feature_drift(self) -> None:
        """Pull recent price data and feed into detectors."""
        try:
            from data.market_data import get_ohlcv
            from analysis.indicators import compute_all

            # Check a few key symbols
            for sym in ["BTCUSDT", "ETHUSDT"]:
                try:
                    df = get_ohlcv(sym, "15m", limit=50, futures=True)
                    if df is None or len(df) < 20:
                        continue
                    df = compute_all(df)

                    # Feed returns
                    returns = df["close"].pct_change().dropna().values
                    for r in returns[-10:]:
                        self.record_price_return(sym, float(r))

                    # Feed volatility
                    if "atr_14" in df.columns:
                        last = df.iloc[-1]
                        atr_pct = float(last.get("atr_14", 0) or 0) / float(last.get("close", 1) or 1)
                        self.record_volatility(atr_pct)

                    # Feed key features
                    if "rsi_14" in df.columns:
                        self.record_feature_value(sym, "rsi_14",
                            float(df.iloc[-1].get("rsi_14", 50) or 50))
                    if "adx" in df.columns:
                        self.record_feature_value(sym, "adx",
                            float(df.iloc[-1].get("adx", 25) or 25))
                except Exception:
                    pass
        except Exception as e:
            log.debug(f"Feature drift check error: {e}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        with self._lock:
            recent_drifts = self._drift_log[-10:]
        return {
            "total_drifts_detected": len(self._drift_log),
            "last_retrain":          self._last_retrain.isoformat() if self._last_retrain else None,
            "recent_drifts":         recent_drifts,
            "symbols_monitored":     list(self._adwin.keys()),
            "ddm_symbols":           list(self._ddm.keys()),
        }

    def get_drift_summary(self) -> str:
        """Human-readable drift summary for dashboard."""
        total = len(self._drift_log)
        if total == 0:
            return "No drift detected — models are current"
        last  = self._drift_log[-1]
        return (f"{total} drift events detected. "
                f"Last: {last['drift_type']} on {last['symbol']} "
                f"at {last['timestamp'][:16]}")

    def set_trainer(self, trainer) -> None:
        """Inject MasterTrainer after initialization."""
        self._trainer = trainer


def gc_objects():
    """Helper to find live objects of a type."""
    import gc
    return gc.get_objects()


# ── Module-level singleton ─────────────────────────────────────────────────────

_monitor_instance: Optional[ConceptDriftMonitor] = None
_monitor_lock = threading.Lock()


def get_drift_monitor(trainer=None) -> ConceptDriftMonitor:
    global _monitor_instance
    with _monitor_lock:
        if _monitor_instance is None:
            _monitor_instance = ConceptDriftMonitor(trainer=trainer)
    if trainer and _monitor_instance._trainer is None:
        _monitor_instance.set_trainer(trainer)
    return _monitor_instance
