"""
AI Strategy Selector — the brain that decides which strategies to run per symbol.

Responsibilities:
  1. Instantiate all 60+ strategy objects once at startup
  2. For each symbol scan cycle, run applicable strategies based on:
       - Current market regime (bull/bear/ranging/volatile)
       - Recent strategy performance (from DB)
       - Symbol characteristics (volatility, volume)
       - Timeframe alignment
  3. Aggregate all TradeSignals into one unified signal using weighted scoring
  4. Apply ML ensemble confidence to final signal
  5. Produce a final AggregatedSignal with all metadata for the trade engine
  6. Track per-strategy performance and update weights dynamically
  7. Save winning strategy combos as patterns for future use
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
import threading

from strategies.base_strategy import BaseStrategy, TradeSignal
from strategies.trend.trend_strategies import (
    EMACrossStrategy, TripleEMAStrategy, MACDTrendStrategy,
    IchimokuStrategy, SuperTrendStrategy, ADXTrendStrategy,
    ParabolicSARStrategy, DonchianBreakoutStrategy,
    VWAPTrendStrategy, LinearRegressionTrendStrategy,
)
from strategies.mean_reversion.mean_reversion_strategies import (
    RSIReversionStrategy, BollingerBandReversionStrategy,
    ZScoreReversionStrategy, VWAPReversionStrategy,
    KeltnerReversionStrategy, StochasticReversionStrategy,
    CCIReversionStrategy, WilliamsRReversionStrategy,
)
from strategies.momentum.momentum_strategies import (
    ROCMomentumStrategy, DualMomentumStrategy, MFIDivergenceStrategy,
    OBVDivergenceStrategy, CVDMomentumStrategy, VolumeSurgeStrategy,
)
from strategies.breakout.breakout_strategies import (
    ATRVolatilityBreakout, RangeBreakoutStrategy,
    BollingerSqueezeBreakout, SupportResistanceBreakout,
    VolumeBreakoutStrategy, OpeningRangeBreakout,
)
from strategies.orderflow.orderflow_strategies import (
    OrderBookImbalanceStrategy, FundingRateStrategy,
    LongShortRatioStrategy, OpenInterestDivergence,
)
from strategies.pattern.pattern_strategies import (
    CandlestickPatternStrategy, ChartPatternStrategy,
    HarmonicPatternStrategy, ElliottWaveStrategy, WyckoffPhaseStrategy,
)
from strategies.statistical_arb.stat_arb_strategies import (
    KalmanTrendStrategy, WaveletTrendStrategy,
    FourierCycleStrategy, HurstExponentStrategy,
)
from strategies.sentiment_based.sentiment_strategies import (
    FearGreedStrategy, SentimentMomentumStrategy, OnChainSignalStrategy,
)
from strategies.ict_smart_money import ICTSmartMoneyStrategy
from strategies.volatility_surface import VolatilitySurfaceStrategy

from database.db_manager import get_strategy_performance as get_all_strategy_performance, update_strategy_performance
from analysis.signal_processor import get_hmm
from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("strategy_selector")


@dataclass
class AggregatedSignal:
    """Final aggregated signal produced for one symbol at one moment."""
    symbol:           str
    direction:        int            # 1=long, -1=short, 0=no trade
    confidence:       float          # 0-100 (weighted strategy agreement)
    entry_price:      float
    stop_loss:        float
    take_profit:      float
    regime:           str
    strategies_fired: List[str] = field(default_factory=list)
    strategies_long:  int = 0
    strategies_short: int = 0
    strategies_total: int = 0
    pattern_names:    List[str] = field(default_factory=list)
    signal_scores:    Dict[str, float] = field(default_factory=dict)
    weighted_sl_mult: float = 1.5
    weighted_tp_mult: float = 3.0
    atr:              float = 0.0
    metadata:         Dict = field(default_factory=dict)
    timestamp:        str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def is_valid(self) -> bool:
        return (self.direction != 0
                and self.confidence >= cfg.get("trading.min_confidence_to_trade", 60.0)
                and self.entry_price > 0)

    @property
    def risk_reward(self) -> float:
        if not self.entry_price or not self.stop_loss or not self.take_profit:
            return 0.0
        risk   = abs(self.entry_price - self.stop_loss)
        reward = abs(self.take_profit - self.entry_price)
        return reward / risk if risk > 0 else 0.0


class StrategySelector:
    """
    Manages all strategy instances and produces aggregated signals.
    Thread-safe for concurrent symbol scanning.
    """

    # Base weights by strategy category (tuned from 2025 research)
    CATEGORY_WEIGHTS = {
        "trend":         1.2,
        "mean_reversion": 1.0,
        "momentum":      1.1,
        "breakout":      1.3,
        "orderflow":     1.4,
        "pattern":       0.9,
        "statistical":   1.0,
        "sentiment":     0.8,
        "ict":           1.5,   # ICT SMC — highest weight, institutional-grade signals
        "vol_surface":   1.3,   # IV/RV divergence — institutional vol signal
    }

    # Strategies best suited for each regime
    REGIME_STRATEGY_MAP = {
        "bull":           ["trend", "momentum", "breakout", "orderflow", "pattern", "vol_surface"],
        "bear":           ["trend", "momentum", "breakout", "orderflow", "pattern", "vol_surface"],
        "ranging":        ["mean_reversion", "pattern", "statistical", "sentiment", "orderflow"],
        "high_volatility":["breakout", "momentum", "orderflow", "trend", "vol_surface"],
        "unknown":        ["trend", "momentum", "breakout", "mean_reversion", "orderflow",
                           "pattern", "statistical", "sentiment", "vol_surface"],
    }

    def __init__(self):
        self._lock = threading.Lock()
        self._strategy_weights: Dict[str, float] = {}
        self._strategies: Dict[str, Tuple[BaseStrategy, str]] = {}  # name → (obj, category)
        self._performance_cache: Dict[str, Dict] = {}
        self._last_perf_refresh = 0
        self._build_all_strategies()
        self._refresh_performance_weights()
        self.inject_civilization_genomes()
        log.info(f"StrategySelector initialized with {len(self._strategies)} strategies")

    # ── Strategy registration ──────────────────────────────────────────────────

    def _build_all_strategies(self) -> None:
        """Instantiate all 60+ strategy objects."""
        strategies_by_cat = {
            "trend": [
                EMACrossStrategy(fast=9,  slow=21, adx_min=20),
                EMACrossStrategy(fast=21, slow=50, adx_min=25),
                EMACrossStrategy(fast=50, slow=200, adx_min=20),
                TripleEMAStrategy(),
                MACDTrendStrategy(),
                IchimokuStrategy(),
                SuperTrendStrategy(),
                ADXTrendStrategy(),
                ParabolicSARStrategy(),
                DonchianBreakoutStrategy(),
                VWAPTrendStrategy(),
                LinearRegressionTrendStrategy(),
            ],
            "mean_reversion": [
                RSIReversionStrategy(oversold=28, overbought=72),
                RSIReversionStrategy(oversold=25, overbought=75),
                BollingerBandReversionStrategy(),
                ZScoreReversionStrategy(entry_z=2.0),
                ZScoreReversionStrategy(entry_z=2.5),
                VWAPReversionStrategy(dev_threshold=2.0),
                KeltnerReversionStrategy(),
                StochasticReversionStrategy(),
                CCIReversionStrategy(),
                WilliamsRReversionStrategy(),
            ],
            "momentum": [
                ROCMomentumStrategy(roc_threshold=2.0),
                ROCMomentumStrategy(roc_threshold=4.0),
                DualMomentumStrategy(),
                MFIDivergenceStrategy(),
                OBVDivergenceStrategy(),
                CVDMomentumStrategy(),
                VolumeSurgeStrategy(surge_multiplier=2.5),
                VolumeSurgeStrategy(surge_multiplier=4.0),
            ],
            "breakout": [
                ATRVolatilityBreakout(atr_mult=2.0),
                ATRVolatilityBreakout(atr_mult=3.0),
                RangeBreakoutStrategy(lookback=20),
                RangeBreakoutStrategy(lookback=10),
                BollingerSqueezeBreakout(),
                SupportResistanceBreakout(),
                VolumeBreakoutStrategy(lookback=15),
                VolumeBreakoutStrategy(lookback=30),
                OpeningRangeBreakout(),
            ],
            "orderflow": [
                OrderBookImbalanceStrategy(imbalance_threshold=0.2),
                OrderBookImbalanceStrategy(imbalance_threshold=0.35),
                FundingRateStrategy(),
                LongShortRatioStrategy(),
                OpenInterestDivergence(),
            ],
            "pattern": [
                CandlestickPatternStrategy(),
                ChartPatternStrategy(),
                HarmonicPatternStrategy(),
                ElliottWaveStrategy(),
                WyckoffPhaseStrategy(),
            ],
            "statistical": [
                KalmanTrendStrategy(),
                WaveletTrendStrategy(),
                FourierCycleStrategy(),
                HurstExponentStrategy(),
            ],
            "sentiment": [
                FearGreedStrategy(),
                SentimentMomentumStrategy(),
                OnChainSignalStrategy(),
            ],
            "ict": [
                ICTSmartMoneyStrategy(),
            ],
            "vol_surface": [
                VolatilitySurfaceStrategy(rv_window=20,
                                          iv_rv_bull_ratio=1.5,
                                          iv_rv_bear_ratio=0.7),
            ],
        }

        for cat, strat_list in strategies_by_cat.items():
            for s in strat_list:
                key = f"{s.name}_{id(s)}"  # unique key per instance
                self._strategies[key] = (s, cat)
                self._strategy_weights[key] = self.CATEGORY_WEIGHTS.get(cat, 1.0)

    # ── Civilization genome injection ─────────────────────────────────────────

    def inject_civilization_genomes(self, top_n: int = 10) -> int:
        """
        Inject top-ranked active civilization genomes as additional strategy
        voters alongside the 60+ built-in strategies.

        Each genome wraps the existing base strategy it was seeded from and
        applies its genome-learned regime gates + strength modifiers on top.
        Returns number of genomes successfully injected.
        """
        try:
            from ai_civilization.evolution.registry import get_genome_registry
            from ai_civilization.evolution.genome   import STATUS_ACTIVE
            from ai_civilization.evolution.strategy_adapter import CivilizationGenomeAdapter
        except Exception as e:
            log.debug(f"inject_civilization_genomes: import failed: {e}")
            return 0

        try:
            reg     = get_genome_registry()
            actives = reg.all_active()
        except Exception as e:
            log.debug(f"inject_civilization_genomes: registry error: {e}")
            return 0

        if not actives:
            return 0

        # Sort by trust_score descending; take top_n
        ranked = sorted(actives, key=lambda g: g.trust_score, reverse=True)[:top_n]

        # Build a lookup: base strategy name → (strategy_obj, category)
        with self._lock:
            base_lookup: dict = {}
            for key, (strat, cat) in self._strategies.items():
                if not key.startswith("civ_"):
                    base_lookup[strat.name] = (strat, cat)

        # Remove stale civ entries, then inject fresh ones
        injected = 0
        with self._lock:
            stale = [k for k in list(self._strategies) if k.startswith("civ_")]
            for k in stale:
                self._strategies.pop(k, None)
                self._strategy_weights.pop(k, None)

            for genome in ranked:
                base_name = genome.strategy_name
                if base_name not in base_lookup:
                    continue
                base_strat, cat = base_lookup[base_name]
                adapter = CivilizationGenomeAdapter(base_strat, genome)
                civ_key = f"civ_{genome.genome_id}"
                self._strategies[civ_key]       = (adapter, cat)
                self._strategy_weights[civ_key] = adapter.selector_weight()
                injected += 1

        if injected:
            log.info(
                f"[CivGenomes] Injected {injected}/{len(ranked)} active genomes "
                f"into strategy selector (top_n={top_n})"
            )
        return injected

    # ── Performance-based weight updates ──────────────────────────────────────

    def _refresh_performance_weights(self) -> None:
        """Adjust strategy weights based on DB win rates (called periodically)."""
        try:
            perf_rows = get_all_strategy_performance()
            for row in perf_rows:
                # get_strategy_performance returns List[Dict]
                if isinstance(row, dict):
                    name = row.get("strategy_name", "")
                    self._performance_cache[name] = {
                        "win_rate": row.get("win_rate", 0.5),
                        "avg_pnl":  row.get("avg_pnl", 0.0),
                        "trades":   row.get("total_trades", 0),
                    }
                else:
                    self._performance_cache[getattr(row, "strategy_name", "")] = {
                        "win_rate": getattr(row, "win_rate", 0.5),
                        "avg_pnl":  getattr(row, "avg_pnl", 0.0),
                        "trades":   getattr(row, "total_trades", 0),
                    }
        except Exception as e:
            log.debug(f"Performance refresh error: {e}")

    def _get_strategy_weight(self, strategy_key: str, strategy: BaseStrategy,
                              category: str) -> float:
        """Dynamic weight = base category weight × performance multiplier × causal validity."""
        base = self.CATEGORY_WEIGHTS.get(category, 1.0)
        perf = self._performance_cache.get(strategy.name)
        if perf and perf["trades"] >= 10:
            wr = perf["win_rate"]
            perf_mult = 0.5 + (wr - 0.3) / 0.4
            perf_mult = max(0.2, min(2.0, perf_mult))
            weight = base * perf_mult
        else:
            weight = base

        # Causal validity multiplier: strategies with Granger-causal signals get
        # boosted (up to 1.5×), spurious strategies are down-weighted (down to 0.2×).
        try:
            from ml.causal_inference import get_signal_validator
            causal_mult = get_signal_validator().get_strategy_weight_adjustment(strategy.name)
            weight *= causal_mult
        except Exception:
            pass

        return weight

    # ── Main signal generation ─────────────────────────────────────────────────

    def get_signal(self, symbol: str, df: pd.DataFrame,
                    mtf_data: Optional[Dict[str, pd.DataFrame]] = None,
                    sentiment_score: float = 0.0,
                    fg_score: Optional[int] = None,
                    onchain: Optional[Dict] = None,
                    ml_signal: Optional[Dict] = None) -> AggregatedSignal:
        """
        Run all applicable strategies and return aggregated signal.

        Args:
            symbol:          Trading pair (e.g. "BTCUSDT")
            df:              Enriched primary timeframe DataFrame
            mtf_data:        Multi-timeframe DataFrames
            sentiment_score: Composite sentiment -1 to 1
            fg_score:        Fear & Greed Index 0-100
            onchain:         On-chain data dict
            ml_signal:       Output from MasterEnsemble.predict()

        Returns:
            AggregatedSignal with final direction and all metadata
        """
        with self._lock:
            import time
            now = time.time()
            if now - self._last_perf_refresh > 300:  # refresh every 5 min
                self._refresh_performance_weights()
                self._last_perf_refresh = now
        # Refresh civ genomes on same cadence (outside lock to avoid deadlock)
        if now - self._last_perf_refresh < 1.0:  # just refreshed above
            self.inject_civilization_genomes()

        if df is None or len(df) < 20:
            return self._no_signal(symbol)

        close = float(df["close"].iloc[-1])
        if close <= 0:
            return self._no_signal(symbol)

        atr = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns else close * 0.01

        # Detect current regime
        regime = "unknown"
        regime_conf = 0.0
        hmm = get_hmm()
        if hmm.is_trained:
            regime, regime_conf = hmm.predict(df)

        # Fallback regime inference when HMM hasn't classified yet.
        # Trades on "unknown" regime are essentially direction-blind (65% of all trades).
        # Use ATR and recent trend as a fast local estimate instead.
        if regime == "unknown" and len(df) >= 20:
            try:
                _atr_pct   = atr / close if close > 0 else 0.0
                _ret20     = (df["close"].iloc[-1] - df["close"].iloc[-20]) / df["close"].iloc[-20]
                _ret5      = (df["close"].iloc[-1] - df["close"].iloc[-5]) / df["close"].iloc[-5]
                if _atr_pct > 0.035:                        # extreme intraday range
                    regime = "high_volatility"
                    regime_conf = 0.5
                elif _ret20 > 0.04 and _ret5 > 0.005:      # sustained uptrend
                    regime = "bull"
                    regime_conf = 0.4
                elif _ret20 < -0.04 and _ret5 < -0.005:    # sustained downtrend
                    regime = "bear"
                    regime_conf = 0.4
                else:
                    regime = "ranging"
                    regime_conf = 0.3
            except Exception:
                pass   # stay "unknown" if computation fails

        # ── F4: Regime Quality Score ──────────────────────────────────────────
        # Measures: how confident is the regime + how stable (not flipping).
        # Recent regime flips = unstable = reduce confidence on all signals.
        _regime_quality = 1.0
        if regime_conf > 0:
            _regime_quality = min(1.0, max(0.70, float(regime_conf)))
        # Penalise if fallback regime was used (lower inherent reliability)
        if regime_conf > 0 and regime_conf < 0.45:
            _regime_quality *= 0.90
        # Store for use in confidence adjustment later
        self._last_regime_quality = _regime_quality

        # Applicable strategy categories for this regime
        applicable_cats = set(self.REGIME_STRATEGY_MAP.get(regime, ["trend", "momentum"]))

        long_votes:  Dict[str, float] = {}  # strategy_key → weighted strength
        short_votes: Dict[str, float] = {}
        fired: List[str] = []
        pattern_names: List[str] = []
        signal_scores: Dict[str, float] = {}

        # Run all applicable strategies
        for key, (strategy, cat) in self._strategies.items():
            if cat not in applicable_cats and regime != "unknown":
                continue

            try:
                sig = strategy(df, symbol, regime)

                # Inject sentiment/onchain for special strategies
                if sig is None:
                    sig = self._run_special_strategy(
                        strategy, df, symbol, regime,
                        sentiment_score, fg_score, onchain
                    )

                if sig is None or not sig.is_valid:
                    continue

                weight = self._get_strategy_weight(key, strategy, cat)
                weighted_str = sig.strength * weight
                signal_scores[strategy.name] = float(weighted_str)
                fired.append(strategy.name)

                if sig.direction == 1:
                    long_votes[key] = weighted_str
                    if "pattern" in sig.metadata or "wave" in sig.metadata:
                        pattern_names.append(sig.metadata.get("pattern", sig.metadata.get("wave", "")))
                elif sig.direction == -1:
                    short_votes[key] = weighted_str
                    if "pattern" in sig.metadata:
                        pattern_names.append(sig.metadata.get("pattern", ""))

            except Exception as e:
                log.debug(f"Strategy {strategy.name} error on {symbol}: {e}")

        # Include ML ensemble signal
        ml_direction = 0
        ml_confidence = 0.0
        if ml_signal:
            ml_direction  = ml_signal.get("signal", 0)
            ml_confidence = ml_signal.get("confidence", 0.0)
            ml_weight     = cfg.get("ml.ensemble_weights.cnn_bilstm", 1.3) * 1.5
            if ml_direction == 1:
                long_votes["ml_ensemble"] = (ml_confidence / 100) * ml_weight
            elif ml_direction == -1:
                short_votes["ml_ensemble"] = (ml_confidence / 100) * ml_weight
            signal_scores["ml_ensemble"] = ml_confidence / 100 * ml_weight

        # Advanced On-Chain Signal (MVRV, NVT, Exchange Flow)
        try:
            from analysis.onchain_advanced import get_advanced_onchain
            oc    = get_advanced_onchain()
            oc_s  = oc.get_signals()
            if oc_s:
                oc_bias = float(oc_s.get("composite_score", 0.0))
                if abs(oc_bias) > 0.15:
                    oc_weight = abs(oc_bias) * 0.8
                    if oc_bias > 0:
                        long_votes["onchain_adv"]  = oc_weight
                    else:
                        short_votes["onchain_adv"] = oc_weight
                    signal_scores["onchain_adv"] = abs(oc_bias)
        except Exception:
            pass

        # Options Market Signal (Deribit — GEX, PCR, IV skew)
        try:
            from analysis.options_signals import get_options_monitor
            om  = get_options_monitor()
            obs = om.get_combined_bias()
            bias = obs.get("combined_bias", 0.0)
            if abs(bias) > 0.2:
                # Options bias: weight scaled by signal strength
                opt_weight = min(1.0, abs(bias) * 1.5)
                opt_dir    = 1 if bias > 0 else -1
                if opt_dir == 1:
                    long_votes["options_bias"]  = opt_weight
                else:
                    short_votes["options_bias"] = opt_weight
                signal_scores["options_bias"] = abs(bias)
                # GEX negative = dangerous → reduce ALL signal weights slightly
                if obs.get("btc_gex_sign") == "negative":
                    for k in long_votes:
                        long_votes[k] *= 0.85
        except Exception:
            pass

        # Cross-Exchange Orderbook Signal (Binance + OKX + Bybit)
        try:
            from data.cross_exchange_orderbook import get_cross_exchange_aggregator
            cx_sig = get_cross_exchange_aggregator().get_signal(symbol)
            if cx_sig and cx_sig.get("n_exchanges", 0) >= 2:
                cx_dir      = cx_sig.get("direction", 0)
                cx_strength = cx_sig.get("strength", 0.0)
                cx_agree    = cx_sig.get("exchange_agreement", 0.0)
                # Only vote when exchanges agree (reduces noise)
                if cx_dir != 0 and cx_strength > 0.15 and cx_agree >= 0.67:
                    # Weight scales with strength × agreement — max 1.2 (high-quality signal)
                    cx_weight = min(1.2, cx_strength * cx_agree * 1.5)
                    if cx_dir == 1:
                        long_votes["cross_ex_ob"]  = cx_weight
                    else:
                        short_votes["cross_ex_ob"] = cx_weight
                    signal_scores["cross_ex_ob"] = cx_strength
                    fired.append("cross_exchange_ob")
            # ── Cross-Exchange Price Basis Signal ──────────────────────────────
            # When Binance price is consistently above/below OKX+Bybit for 3
            # consecutive checks (~30s), it signals directional pressure.
            # Weight: up to 0.5 (smaller than strategy votes, as per spec).
            if cx_sig:
                _basis_dir = cx_sig.get("basis_sustained_direction", 0)
                _basis_mag = abs(float(cx_sig.get("binance_basis_pct", 0.0)))
                if _basis_dir != 0 and _basis_mag > 0.001:
                    _basis_weight = min(0.5, _basis_mag / 0.001 * 0.1)
                    if _basis_dir == 1:
                        long_votes["cx_basis"]  = _basis_weight
                    else:
                        short_votes["cx_basis"] = _basis_weight
                    signal_scores["cx_basis"] = _basis_mag
                    fired.append("cx_price_basis")
        except Exception:
            pass

        # Tick-level microstructure signal (CVD + trade imbalance from aggTrades)
        try:
            from data.tick_database import get_tick_query
            tq       = get_tick_query()
            imbal_1m = tq.get_trade_imbalance(symbol, window_ms=60_000)
            imbal_5m = tq.get_trade_imbalance(symbol, window_ms=300_000)
            cvd_1m   = tq.get_cvd(symbol, window_ms=60_000)

            # Only vote when both timeframes agree and signal is strong enough
            if abs(imbal_1m) > 0.20 and abs(imbal_5m) > 0.10:
                tick_dir = 1 if imbal_1m > 0 else -1
                # Weight: agreement between 1m and 5m imbalance
                tf_agree = 1.0 if (imbal_1m * imbal_5m > 0) else 0.3
                tick_wt  = min(1.0, abs(imbal_1m) * tf_agree * 1.2)
                if tick_dir == 1:
                    long_votes["tick_cvd"]  = tick_wt
                else:
                    short_votes["tick_cvd"] = tick_wt
                signal_scores["tick_cvd"] = abs(imbal_1m)
                fired.append("tick_microstructure")
        except Exception:
            pass

        # Statistical Pairs Trading signal
        try:
            from strategies.pairs_trading import get_pairs_monitor
            pm      = get_pairs_monitor()
            pair_r  = pm.get_signal_for_symbol(symbol)
            if pair_r and pair_r.get("signal", 0) != 0:
                # For pairs: signal tells us to go with the pair direction
                sym_y = pair_r.get("sym_y", "")
                trade_direction = pair_r["signal"] if symbol == sym_y else -pair_r["signal"]
                z_score  = abs(pair_r.get("z_score", 0))
                p_weight = min(1.2, z_score / 3.0)   # weight by z-score strength
                if trade_direction == 1:
                    long_votes["pairs_trade"]  = p_weight
                else:
                    short_votes["pairs_trade"] = p_weight
                signal_scores["pairs_trade"] = p_weight
                fired.append("statistical_pairs")
        except Exception:
            pass

        # Funding Rate Arbitrage signal
        try:
            from strategies.funding_arbitrage import get_funding_monitor
            fm      = get_funding_monitor()
            fr_sig  = fm.get_signal(symbol, df, onchain)
            if fr_sig.get("direction", 0) != 0 and fr_sig.get("confidence", 0) > 0.4:
                fr_weight = fr_sig["confidence"] * 1.2   # arb is high-quality signal
                if fr_sig["direction"] == 1:
                    long_votes["funding_arb"]  = fr_weight
                else:
                    short_votes["funding_arb"] = fr_weight
                signal_scores["funding_arb"] = fr_sig["confidence"]
                fired.append("funding_rate_arb")
        except Exception:
            pass

        # Symbolic regression formula signal
        try:
            from ml.symbolic_regression import get_symbolic_adapter
            adapter  = get_symbolic_adapter()
            last_row = df.iloc[-1].to_dict() if df is not None and len(df) > 0 else {}
            sr_sig   = adapter.get_entry_signal(last_row)
            if sr_sig["direction"] != 0 and sr_sig["strength"] > 0.3:
                sr_weight = sr_sig["strength"] * 0.8   # moderate weight
                if sr_sig["direction"] == 1:
                    long_votes["symbolic_formula"]  = sr_weight
                else:
                    short_votes["symbolic_formula"] = sr_weight
                signal_scores["symbolic_formula"] = sr_sig["strength"]
                fired.append("symbolic_regression")
        except Exception:
            pass

        # ── Real-Time Order Book Depth Signal (1-second microstructure) ─────────
        # Bid/ask imbalance across top-5 price levels + sweep detection + walls.
        # Starts the @depth5 WebSocket on first call for this symbol.
        try:
            from analysis.orderbook_depth_signal import get_signal as _ob_sig
            _ob = _ob_sig(symbol)
            if _ob["direction"] != 0 and _ob["strength"] > 0.20 and _ob["staleness"] < 5.0:
                _ob_weight = min(1.3, _ob["strength"] * 1.4)
                if _ob["direction"] == 1:
                    long_votes["ob_depth"]  = _ob_weight
                else:
                    short_votes["ob_depth"] = _ob_weight
                signal_scores["ob_depth"] = _ob["strength"]
                fired.append("orderbook_depth")
        except Exception:
            pass

        # ── Exchange Inflow / Outflow (On-Chain Flow Tracker) ─────────────────
        # reserve_change > 0 = inflow (coins moving to sell) → SHORT bias
        # reserve_change < 0 = outflow (coins accumulating)  → LONG bias
        # Source: AdvancedOnChainAnalyzer._exchange_flow via CoinGlass / CoinGecko proxy
        try:
            from analysis.onchain_advanced import get_advanced_onchain
            _oa_sigs    = get_advanced_onchain().get_signals()
            _ex_flow    = (_oa_sigs.get("btc", {}) or {}).get("exchange_flow", {}) or {}
            _reserve_chg = float(_ex_flow.get("change_24h", 0.0))
            if abs(_reserve_chg) > 0.001:          # meaningful change (normalised)
                # Invert: positive change = inflow = bearish
                _flow_score = float(-_reserve_chg * 50)   # scale to approx ±1
                _flow_score = float(max(-1.0, min(1.0, _flow_score)))
                if abs(_flow_score) > 0.15:
                    _flow_wt = min(0.80, abs(_flow_score))
                    if _flow_score > 0:
                        long_votes["exchange_flow"]  = _flow_wt
                    else:
                        short_votes["exchange_flow"] = _flow_wt
                    signal_scores["exchange_flow"] = abs(_flow_score)
                    fired.append("onchain_exchange_flow")
        except Exception:
            pass

        # ── Options Gamma Exposure Direction ──────────────────────────────────
        # Negative dealer gamma  → dealers amplify moves → trend-following works
        # Positive dealer gamma  → dealers dampen moves  → mean-reversion works
        # GEX direction: when negative + price rising → dealers must sell (SHORT)
        #                when negative + price falling → dealers must buy  (LONG)
        try:
            from analysis.options_signals import get_options_monitor
            _gex_data = get_options_monitor().get_combined_bias() if onchain else {}
            _gex_sign = str((_gex_data or {}).get("btc_gex_sign", "unknown"))
            _gex_iv   = float((_gex_data or {}).get("btc_iv", 0.0))
            _gex_bias = float((_gex_data or {}).get("combined_bias", 0.0))
            if _gex_sign == "negative" and abs(_gex_bias) > 0.15:
                # Negative gamma amplifies current trend direction — boost existing winner
                _cur_long  = sum(long_votes.values())
                _cur_short = sum(short_votes.values())
                if _cur_long > _cur_short:
                    long_votes["gamma_amplify"]  = min(0.60, abs(_gex_bias) * 0.8)
                elif _cur_short > _cur_long:
                    short_votes["gamma_amplify"] = min(0.60, abs(_gex_bias) * 0.8)
                signal_scores["gamma_exposure"] = abs(_gex_bias)
                fired.append("gamma_exposure")
        except Exception:
            pass

        # ── Kyle's Lambda / Lee-Ready OFI (Market Microstructure) ────────────
        # High Kyle's Lambda + positive OFI = informed buyers present → LONG
        # High Kyle's Lambda + negative OFI = informed sellers present → SHORT
        # Uses inferred tick data from OHLCV bars (no tick DB required)
        try:
            from analysis.market_microstructure import get_microstructure_features
            if df is not None and len(df) >= 20:
                _ms = get_microstructure_features(symbol, df)
                _ofi    = float(_ms.get("lee_ready_ofi", 0.0))
                _lambda = float(_ms.get("kyle_lambda", 0.0))
                _ms_strength = min(1.0, abs(_ofi) * abs(_lambda) * 2.0)
                if _ms_strength > 0.10 and abs(_ofi) > 0.05:
                    _ms_weight = min(1.0, _ms_strength * 1.2)
                    if _ofi > 0:
                        long_votes["microstructure_ofi"]  = _ms_weight
                    else:
                        short_votes["microstructure_ofi"] = _ms_weight
                    signal_scores["microstructure_ofi"] = _ms_strength
                    fired.append("market_microstructure")
        except Exception:
            pass

        # ── Order Flow Override (Level 2 Direction) ───────────────────────────
        # When tick-level CVD AND order book imbalance BOTH agree on the same
        # direction with strength > 0.6, institutional order flow is dominant.
        # Override: zero all opposing votes, lock direction, confidence floor 75%.
        _of_override_direction = 0
        try:
            from data.tick_database import get_tick_query as _get_tq_of
            from data.cross_exchange_orderbook import get_cross_exchange_aggregator as _get_cx
            _tq_of   = _get_tq_of()
            _imbal   = float(_tq_of.get_trade_imbalance(symbol, window_ms=60_000) or 0.0)
            _cvd     = float(_tq_of.get_cvd(symbol, window_ms=300_000) or 0.0)
            _cx_of   = _get_cx().get_signal(symbol)
            _ob_imb  = float((_cx_of or {}).get("aggregated_imbalance", 0.0))
            _ob_str  = float((_cx_of or {}).get("strength", 0.0))

            # Both signals must agree on direction AND both must be strong (>0.6)
            _cvd_strong  = abs(_imbal) > 0.6
            _ob_strong   = abs(_ob_imb) > 0.6 and _ob_str > 0.6
            _cvd_dir     = 1 if _imbal > 0 else -1
            _ob_dir      = 1 if _ob_imb > 0 else -1

            if _cvd_strong and _ob_strong and _cvd_dir == _ob_dir:
                _of_override_direction = _cvd_dir
                # Zero out all votes opposing the agreed direction
                if _of_override_direction == 1:
                    short_votes.clear()    # remove all SHORT votes
                else:
                    long_votes.clear()     # remove all LONG votes
                log.info(
                    f"[OrderFlowOverride] {symbol} "
                    f"{'LONG' if _of_override_direction==1 else 'SHORT'} locked — "
                    f"CVD={_imbal:.2f} OB={_ob_imb:.2f} both strong>0.6"
                )
        except Exception:
            pass

        # Compute totals
        total_long_weight  = sum(long_votes.values())
        total_short_weight = sum(short_votes.values())
        total_votes        = len(long_votes) + len(short_votes)

        if total_votes == 0:
            return self._no_signal(symbol, regime=regime)

        # ── Online Direction Learner — blends with vote for direction ──────────
        _odl_direction = 0
        _odl_weight    = 0.0
        _odl_prob      = 0.5
        try:
            from ml.online_direction_learner import get_direction_learner
            _last_row = df.iloc[-1].to_dict() if df is not None and len(df) > 0 else {}
            _market_ctx = {
                "rsi":         float(_last_row.get("rsi_14", 50) or 50),
                "entropy":     float(_last_row.get("entropy", 0.5) or 0.5),
                "funding_rate": float((onchain or {}).get("funding_rate", 0.0) or 0.0),
                "atr_pct":     float(_last_row.get("atr_pct", 0.01) or 0.01),
                "oi_velocity": float((onchain or {}).get("oi_vel_norm", 0.0) or 0.0),
                "confidence":  float((ml_signal or {}).get("confidence", 60.0) or 60.0),
            }
            _odl_direction, _odl_prob, _odl_weight = get_direction_learner().predict(
                long_votes    = long_votes,
                short_votes   = short_votes,
                signal_scores = signal_scores,
                regime        = regime,
                market        = _market_ctx,
            )
            # Inject learner vote proportionally to its earned weight
            if _odl_weight > 0.0 and _odl_direction != 0:
                _odl_vote = _odl_prob * _odl_weight * 2.0   # scale to comparable vote units
                if _odl_direction == 1:
                    long_votes["odl"]  = _odl_vote
                else:
                    short_votes["odl"] = _odl_vote
                signal_scores["odl"] = abs(_odl_prob - 0.5) * 2.0
                total_long_weight  = sum(long_votes.values())
                total_short_weight = sum(short_votes.values())
        except Exception as _odl_e:
            log.debug(f"[ODL] predict failed [{symbol}]: {_odl_e}")

        # Determine direction
        if total_long_weight > total_short_weight:
            direction     = 1
            raw_strength  = total_long_weight
            opp_strength  = total_short_weight
        else:
            direction     = -1
            raw_strength  = total_short_weight
            opp_strength  = total_long_weight

        # Confidence calculation
        agreement_ratio = (len(long_votes) / total_votes if direction == 1
                           else len(short_votes) / total_votes)
        strength_ratio  = raw_strength / (raw_strength + opp_strength + 1e-10)
        # ML bonus: scales 0→20 pts when ML agrees (was 0→5 pts — barely mattered).
        # A 70% confident ML signal now adds +14 pts, giving it real influence.
        # Disagreement penalty: ML in opposite direction subtracts up to 5 pts.
        if ml_direction == direction and ml_direction != 0:
            ml_bonus = (ml_confidence / 100) * 20.0   # 0→+20
        elif ml_direction != 0 and ml_direction != direction:
            ml_bonus = -(ml_confidence / 100) * 5.0   # 0→-5 (penalise disagreement)
        else:
            ml_bonus = 0.0

        confidence = float(
            strength_ratio * 40 +
            agreement_ratio * 35 +
            ml_bonus +
            min(regime_conf * 5, 5)
        )
        confidence = float(max(0.0, min(100.0, confidence)))

        # Apply Order Flow Override confidence floor: max(current, 75.0)
        if _of_override_direction != 0:
            confidence = max(confidence, 75.0)

        # ── F4: Apply regime quality multiplier to final confidence ───────────
        _rq = getattr(self, "_last_regime_quality", 1.0)
        if _rq < 1.0:
            confidence *= _rq

        # ── Time-of-day confidence multiplier ────────────────────────────────
        # Boosts remain (13h UTC +40%, 5-8h UTC +15-20%) — best-hour signal quality.
        # Penalties FLOORED at 0.88 (was 0.70) — the 0.70 penalty was killing all
        # signals at London lunch (a liquid, active session) based on stale data
        # from 451 bug-era trades.  Max penalty is now -12% not -30%.
        try:
            from datetime import datetime, timezone as _tz
            _utc_hour = datetime.now(_tz.utc).hour
            _tod_mult = {
                5: 1.20, 6: 1.20, 7: 1.20, 8: 1.15,   # London open — good
                13: 1.35,                                # US open — best hour
                11: 0.88, 12: 0.90,                     # lunch lull — mild caution
                14: 0.93, 15: 0.93, 16: 0.90, 17: 0.90, # US midday — mild caution
            }.get(_utc_hour, 1.0)
            confidence = min(100.0, confidence * _tod_mult)
        except Exception:
            pass

        # ── Market breadth filter ─────────────────────────────────────────────
        # Check BTC 4h trend. Crypto is correlated — trading against BTC trend loses.
        try:
            from data.market_data import get_ohlcv as _gohlcv
            _btc = _gohlcv("BTCUSDT", "4h", limit=20)
            if _btc is not None and len(_btc) >= 10:
                _btc_close = _btc["close"].values
                _btc_ema9  = float(pd.Series(_btc_close).ewm(span=9).mean().iloc[-1])
                _btc_ema21 = float(pd.Series(_btc_close).ewm(span=21).mean().iloc[-1])
                _btc_trend = 1 if _btc_ema9 > _btc_ema21 else -1

                # If trading against BTC 4h trend → reduce confidence by 20%
                if direction != _btc_trend:
                    confidence *= 0.80
                else:
                    # Trading with BTC trend → mild boost
                    confidence = min(100.0, confidence * 1.05)
        except Exception:
            pass

        # ── C7: Liquidation Cascade Signal ────────────────────────────────────
        # Now uses the full composite score (liq volume + OI + jerk + funding +
        # volume) instead of price-jerk alone. Composite separates genuine
        # cascades (0.55–0.80) from normal bearish moves (0.10–0.30) reliably.
        #
        # Three behaviours:
        #   1. Post-cascade recovery  → LONG gets +15% boost
        #   2. Pre-cascade building   → existing SHORT gets +12% boost
        #   3. Active downward cascade → LONG blocked, CASCADE_RIDE_SHORT opened
        try:
            from analysis.liquidation_cascade import get_cascade_detector
            _cd  = get_cascade_detector()
            _det = _cd.detect(symbol, df)          # full composite — API cached 30s
            _cascade_score = float(_det.get("cascade_score", 0.0))
            _cascade_dir   = int(_det.get("direction", 0))

            # ── 1. Post-cascade recovery: boost LONG ─────────────────────────
            # Cascade just resolved → price snaps back fast. +15% to confidence.
            # Applies to both standard and exploration (decision is downstream).
            if _cd.get_post_cascade_status(symbol) and direction == 1:
                _pre = confidence
                confidence = min(88.0, confidence * 1.15)
                pattern_names.append("post_cascade_recovery")
                log.info(f"[CascadeRecovery] {symbol} LONG boosted "
                         f"{_pre:.1f}%→{confidence:.1f}% (cascade resolved)")

            # ── 2. Pre-cascade building: boost existing SHORT ─────────────────
            elif _cascade_score > 0.40 and _cascade_dir == -1 and direction == -1:
                confidence = min(100.0, confidence * 1.12)
                log.debug(f"[CascadeBoost] {symbol} SHORT boosted: "
                          f"composite={_cascade_score:.2f}")

            # ── 3. Post-cascade snap-back: boost existing LONG ────────────────
            elif _cascade_score > 0.40 and _cascade_dir == 1 and direction == 1:
                confidence = min(100.0, confidence * 1.08)
                log.debug(f"[CascadeBoost] {symbol} LONG snap-back boosted: "
                          f"composite={_cascade_score:.2f}")

            # ── 4. Active downward cascade: block LONG, ride SHORT ────────────
            # Composite > 0.50 with real liquidation evidence = genuine cascade.
            # Instead of wasting the slot with _no_signal, return a SHORT that
            # rides the cascade. Capped at 8 bars in paper_trader (cascades
            # exhaust in 2–6 bars). Flows through all normal gates (ATC,
            # CircuitBreaker, risk manager). 40%/60% exploration split applies.
            elif _cascade_score > 0.50 and _cascade_dir == -1 and direction == 1:
                _crs_sl = close + atr * 1.2    # stop 1.2 ATR above entry
                _crs_tp = close - atr * 3.0    # target 3 ATR below entry
                log.info(f"[CascadeGate] {symbol} LONG BLOCKED → CASCADE_RIDE_SHORT "
                         f"(composite={_cascade_score:.2f} liq_score="
                         f"{_det.get('liq_score', 0):.2f})")
                return AggregatedSignal(
                    symbol           = symbol,
                    direction        = -1,
                    confidence       = 72.0,
                    entry_price      = close,
                    stop_loss        = _crs_sl,
                    take_profit      = _crs_tp,
                    regime           = regime,
                    strategies_fired = ["CASCADE_RIDE_SHORT"],
                    pattern_names    = ["liquidation_cascade"],
                    atr              = atr,
                    metadata         = {"cascade_score":  _cascade_score,
                                        "liq_score":      _det.get("liq_score", 0),
                                        "cascade_short":  True},
                )
        except Exception:
            pass

        # ── C5: Funding Rate Meta-Signal ──────────────────────────────────────
        # Extreme positive funding = crowded longs = reversal risk for LONGs.
        # Extreme negative funding = crowded shorts = squeeze risk for SHORTs.
        # Applied cross-strategy: funding is a market-wide liquidity signal.
        try:
            from data.market_data import get_funding_rate as _get_fr
            _fr = _get_fr(symbol)
            if _fr is not None:
                _fr_val = float(_fr)
                if direction == 1 and _fr_val > 0.0005:
                    # Crowded long territory — counter-trend penalty
                    confidence *= 0.88
                    log.debug(f"[FundingGate] {symbol} LONG penalized: funding={_fr_val:.5f}")
                elif direction == -1 and _fr_val < -0.0002:
                    # Crowded short territory — counter-trend penalty
                    confidence *= 0.88
                    log.debug(f"[FundingGate] {symbol} SHORT penalized: funding={_fr_val:.5f}")
                elif direction == -1 and _fr_val > 0.0008:
                    # Extreme positive funding → SHORT is contrarian, small bonus
                    confidence = min(100.0, confidence * 1.05)
        except Exception:
            pass

        # ── C5b: Funding Rate Acceleration Signal ─────────────────────────────
        # dFunding/dt = (current_funding - funding_3_periods_ago) / 3
        # Accelerating positive funding → crowded longs building → SHORT bonus
        # Accelerating negative funding → crowded shorts building → LONG bonus
        # Boost is up to 10% confidence, scaled by acceleration magnitude.
        try:
            from data.market_data import get_futures_extras as _get_fe
            _fe = _get_fe(symbol)
            _accel = float(_fe.get("funding_accel", 0.0))
            if abs(_accel) > 0.00005:   # threshold: only act on meaningful acceleration
                _accel_boost = min(0.10, abs(_accel) / 0.001)  # 0-10% boost
                if _accel > 0 and direction == -1:
                    # Funding accelerating positive → shorts become more attractive
                    confidence = min(100.0, confidence * (1.0 + _accel_boost))
                    log.debug(f"[FundingAccel] {symbol} +{_accel:.6f}/period → "
                              f"SHORT boost +{_accel_boost:.1%}")
                elif _accel < 0 and direction == 1:
                    # Funding accelerating negative → longs become more attractive
                    confidence = min(100.0, confidence * (1.0 + _accel_boost))
                    log.debug(f"[FundingAccel] {symbol} {_accel:.6f}/period → "
                              f"LONG boost +{_accel_boost:.1%}")
        except Exception:
            pass

        # ── C5c: Open Interest Velocity Signal ────────────────────────────────
        # Rising OI in same direction as trade = more participants joining = boost
        # Falling OI = participants exiting the trade side = penalty
        try:
            from data.market_data import get_futures_extras as _get_fe_oi
            _fe_oi = _get_fe_oi(symbol)
            _oi_vel = float(_fe_oi.get("oi_velocity", 0.0))
            _oi_base = float(_fe_oi.get("open_interest", 1.0)) or 1.0
            _oi_vel_norm = _oi_vel / _oi_base   # normalise by OI level
            if abs(_oi_vel_norm) > 0.001:       # threshold: only act on meaningful change
                _oi_boost = min(0.05, abs(_oi_vel_norm) * 5.0)   # up to +5%
                if _oi_vel_norm > 0:
                    # OI growing — more participants entering; boost whichever side is winning
                    confidence = min(100.0, confidence * (1.0 + _oi_boost))
                    log.debug(f"[OIVelocity] {symbol} rising OI → conf +{_oi_boost:.1%}")
                else:
                    # OI shrinking — participants exiting; slight caution
                    confidence = min(100.0, confidence * (1.0 - _oi_boost))
                    log.debug(f"[OIVelocity] {symbol} falling OI → conf -{_oi_boost:.1%}")
        except Exception:
            pass

        # ── Regime Transition Uncertainty Penalty ────────────────────────────
        # When the HMM changed regime in the last 10 bars, the new regime may
        # not be stable — apply -15% confidence. Transition moments have the
        # highest uncertainty and fewest comparable training examples.
        try:
            if hmm.is_trained and len(df) >= 12:
                _prev_regime, _ = hmm.predict(df.iloc[:-10])
                if _prev_regime != regime and regime != "unknown":
                    confidence *= 0.85
                    log.debug(f"[RegimeTransition] {symbol} {_prev_regime}→{regime} "
                              f"within 10 bars — conf ×0.85")
        except Exception:
            pass

        # ── Hawkes Endogeneity Direction Boost ───────────────────────────────
        # When market is self-exciting (crowded longs building), SHORT has edge.
        # When intensity is resolving (cascade unwinding), LONG snap-back has edge.
        # Existing gate (block when branching > 0.85) is UNCHANGED — this only
        # modifies confidence, does not block.
        try:
            from analysis.hawkes_order_flow import get_hawkes_features
            from data.market_data import get_ohlcv as _get_ohlcv_hk
            _hk_df = _get_ohlcv_hk(symbol, "5m", limit=60)
            if _hk_df is not None and len(_hk_df) >= 20:
                _hk = get_hawkes_features(symbol, _hk_df)
                _branching = float(_hk.get("hawkes_branching",  0.0))
                _endogen   = bool (_hk.get("hawkes_endogenous", False))
                _momentum  = float(_hk.get("hawkes_momentum",   0.0))
                if _endogen and _momentum > 0 and direction == -1:
                    # Rising self-exciting market → crowded longs → SHORT has edge
                    confidence = min(100.0, confidence * 1.15)
                    log.debug(f"[Hawkes] {symbol} endogenous+rising → "
                              f"SHORT boost ×1.15 (branching={_branching:.2f})")
                elif _branching > 0.5 and _momentum < 0 and direction == 1:
                    # Cascade resolving → snap-back → LONG has edge
                    confidence = min(100.0, confidence * 1.10)
                    log.debug(f"[Hawkes] {symbol} cascade resolving → "
                              f"LONG boost ×1.10 (branching={_branching:.2f})")
        except Exception:
            pass

        # ── Short direction penalty — regime-aware ────────────────────────────
        # Data (1007 trades): LONG=49.2% WR, SHORT=39.1% WR overall.
        # In confirmed bull regime: SHORT has structural headwind — penalise.
        # "ranging" removed: it is the HMM default/fallback when data is sparse.
        # Blanket 25% penalty on all shorts in "ranging" was blocking most shorts
        # since HMM defaults to ranging with insufficient training data (55 trades).
        if direction == -1 and regime == "bull":
            confidence *= 0.82   # mild caution for shorts in confirmed bull only

        # ── Entropy gate ──────────────────────────────────────────────────────
        # random regime → 0.1× (blocks trades), highly_ordered → 1.5× (boosts).
        try:
            from analysis.entropy_features import get_entropy_signal_gen
            entropy_mult = get_entropy_signal_gen().get_signal_multiplier(df)
            confidence   = min(100.0, confidence * entropy_mult)
            log.debug(f"[entropy] {symbol} mult={entropy_mult:.2f} → conf={confidence:.1f}%")
        except Exception:
            pass

        # ── World Model Route ─────────────────────────────────────────────────
        # The WorldModel maintains a richer view than HMM alone: includes
        # liquidity, fear/greed, and self-awareness of bot's own performance drift.
        # Modifiers exactly as specified:
        #   liquidity_score < 0.3 (illiquid) → −10% confidence
        #   fear_greed > 0.8 (extreme greed) AND LONG → −8% confidence
        #   awareness.uncertainty_score > 0.7 (high drift) → −10% confidence
        try:
            from ai_civilization.world_model.world_model import get_world_model
            _wm_snap = get_world_model().snapshot(max_age_seconds=120)
            # Liquidity gate
            _liq = float(getattr(_wm_snap.liquidity, "health", 0.5))
            if _liq < 0.3:
                confidence = min(100.0, confidence * 0.90)
                log.debug(f"[WorldModel] {symbol} illiquid (health={_liq:.2f}) → conf ×0.90")
            # Fear/greed gate: extreme greed when going LONG is risky
            _fg = float(getattr(_wm_snap.fear_greed, "fear_greed", 0.0))
            if _fg > 0.8 and direction == 1:
                confidence = min(100.0, confidence * 0.92)
                log.debug(f"[WorldModel] {symbol} extreme greed + LONG → conf ×0.92")
            # Self-awareness: high uncertainty_score means bot knows it's drifting
            _unc = float(getattr(_wm_snap.awareness, "uncertainty_score", 0.0))
            if _unc > 0.7:
                confidence = min(100.0, confidence * 0.90)
                log.debug(f"[WorldModel] {symbol} high self-awareness drift "
                          f"(uncertainty={_unc:.2f}) → conf ×0.90")
        except Exception:
            pass

        # ── Compound penalty floor ────────────────────────────────────────────
        # Prevents stacked multipliers (entropy × world-model × regime × BTC-trend)
        # from compounding a valid signal into oblivion.
        # Floor = 75% of the voting-block score (before any multipliers were applied).
        # This means no matter how many penalty flags fire, a signal that earned
        # 50% from strategy votes can never fall below 37.5% from penalties alone.
        _voting_score = float(strength_ratio * 40 + agreement_ratio * 35
                              + min(regime_conf * 5, 5))
        _penalty_floor = _voting_score * 0.75
        confidence = max(confidence, _penalty_floor)

        # Selector floor 45% in paper mode — calibrated to what the formula
        # actually produces in ranging regime without ML (42-47% typical).
        # 50% was mathematically unreachable: the formula tops out at ~47% when
        # only 22/60 strategies run (ranging regime) and ML is untrained.
        # Result was 0 trades → no ML training → no trades → infinite deadlock.
        # 45% lets realistic signals through; the 17-gate pipeline still filters.
        mode = cfg.get("bot.mode", "paper")
        if mode == "paper":
            min_conf = 45.0
        else:
            min_conf = cfg.get("trading.min_confidence_to_trade", 60.0)

        if confidence < min_conf:
            return self._no_signal(symbol, regime=regime)

        # ── Conviction Trade Gate (Level 3 Direction) ─────────────────────────
        # When ALL THREE align: extreme funding + OI velocity > 0.5% + cascade > 0.7
        # → direction is locked, confidence floored at 85%.
        # Logged as [ConvictionTrade] with all three signal values.
        try:
            from data.market_data import get_futures_extras as _get_fe_ct
            _fe_ct      = _get_fe_ct(symbol)
            _ct_fr      = float(_fe_ct.get("funding_rate",  0.0))
            _ct_oi_vel  = float(_fe_ct.get("oi_velocity",   0.0))
            _ct_oi_base = float(_fe_ct.get("open_interest", 1.0)) or 1.0
            _ct_oi_norm = _ct_oi_vel / _ct_oi_base   # normalised OI velocity

            # Cascade risk from existing liquidation cascade detector
            _ct_cascade = 0.0
            try:
                from analysis.liquidation_cascade import get_cascade_detector as _get_cd
                _ct_casc_res = _get_cd().detect(symbol)
                _ct_cascade  = float((_ct_casc_res or {}).get("cascade_risk", 0.0))
            except Exception:
                pass

            # Condition 1: extreme funding (positive = crowded longs, negative = crowded shorts)
            _ct_fr_extreme = abs(_ct_fr) > 0.0008 if _ct_fr > 0 else _ct_fr < -0.0003
            # Condition 2: OI velocity > 0.5% of OI level per period
            _ct_oi_strong  = abs(_ct_oi_norm) > 0.005
            # Condition 3: cascade risk > 0.7
            _ct_casc_high  = _ct_cascade > 0.7

            if _ct_fr_extreme and _ct_oi_strong and _ct_casc_high:
                # Direction: positive funding + rising OI → SHORT (crowded longs about to unwind)
                #            negative funding → LONG (crowded shorts about to squeeze)
                _ct_dir = -1 if _ct_fr > 0 else 1
                direction  = _ct_dir
                confidence = max(85.0, confidence)
                log.info(
                    f"[ConvictionTrade] {symbol} "
                    f"{'SHORT' if _ct_dir == -1 else 'LONG'} — "
                    f"funding={_ct_fr:.5f} OI_vel={_ct_oi_norm:.4f} "
                    f"cascade_risk={_ct_cascade:.2f} → conf={confidence:.1f}%"
                )
        except Exception:
            pass

        # ── Adaptive TP/SL from historical MFE profiles ──────────────────────
        # Data (55 closed trades): avg MFE = 0.52%, only 2/55 trades hit TP.
        # Root cause: tp_mult=3.0 × ATR ≈ 3% target, but trades only move 0.52%.
        # Fix: target 0.8× avg MFE — sets TP within reach so take_profit fires
        # far more often.  take_profit exit = 100% WR in historical data.
        sl_mult = 1.5
        tp_mult = 1.5   # recalibrated fallback (was 3.0) — 0.8× avg MFE

        # ── TPOptimizer: ML-predicted optimal TP ─────────────────────────────
        # Trained on closed trades. Predicts MFE% for these exact conditions.
        # Falls back to MFE profile library if model not yet trained.
        primary_strat = fired[0] if fired else ""
        try:
            from ml.models.tp_optimizer import get_tp_optimizer
            from datetime import datetime, timezone as _tz
            _tpo = get_tp_optimizer()
            _atr_pct = (atr / close * 100) if close > 0 and atr > 0 else 0.5
            _hour    = datetime.now(_tz.utc).hour
            _pred_tp_pct = _tpo.predict_tp_pct(
                strategy   = primary_strat,
                symbol     = symbol,
                hour_utc   = _hour,
                regime     = regime,
                atr_pct    = _atr_pct,
                confidence = confidence,
                direction  = direction,
            )
            if _pred_tp_pct > 0 and atr > 0:
                mfe_as_atr = (_pred_tp_pct / 100.0 * close) / atr
                tp_mult    = max(0.5, min(3.0, mfe_as_atr * 0.8))  # 80% of pred MFE (was 130%)
                sl_mult    = max(0.5, tp_mult * 0.55)
        except Exception:
            pass

        # Fallback: MFE profile library (per-symbol history)
        if tp_mult == 1.5:   # unchanged = no optimizer result
            try:
                from trading.exit_engine import MFEProfileLibrary as _MFPL
                _lib  = _MFPL()
                hist_mfe = _lib.get_expected_mfe(symbol, primary_strat)
                if hist_mfe > 0 and atr > 0:
                    mfe_as_atr = (hist_mfe / 100.0 * close) / atr
                    tp_mult    = max(0.5, min(3.0, mfe_as_atr * 0.8))  # 80% of hist MFE (was 150%)
                    sl_mult    = max(0.5, tp_mult * 0.6)
            except Exception:
                pass

        if atr > 0:
            stop_loss   = close - direction * atr * sl_mult
            take_profit = close + direction * atr * tp_mult
        else:
            stop_loss   = close * (0.99  if direction == 1 else 1.01)
            take_profit = close * (1.015 if direction == 1 else 0.985)

        # Regime-adaptive SL/TP adjustments
        # high_volatility: ATR is already inflated — tighten SL to cut losses faster.
        #   Data: avg SL loss -$10.50 in high_vol vs -$4.50 in recovery/bull.
        # recovery: give wide SL room — recovery trades need space to breathe.
        # ranging: tighter SL for mean-reversion.
        # bull/bear: wider TP to let trend trades run.
        if regime == "high_volatility":
            stop_loss   = close - direction * atr * max(0.6, sl_mult * 0.65)
        elif regime == "recovery":
            stop_loss   = close - direction * atr * min(3.0, sl_mult * 1.25)
            take_profit = close + direction * atr * min(6.0, tp_mult * 1.20)
        elif regime == "ranging":
            stop_loss   = close - direction * atr * max(0.8, sl_mult * 0.7)
        elif regime in ("bull", "bear"):
            take_profit = close + direction * atr * min(5.0, tp_mult * 1.3)

        # ── Intraday Seasonality adjustment ───────────────────────────────────
        # If the Fourier model has learned that this hour/day is historically bad,
        # tighten SL by up to 20% to cut losses faster.
        # If historically good hour, loosen TP slightly to let trades run.
        try:
            from analysis.intraday_seasonality import get_current_season_features
            _s = get_current_season_features()
            _bias  = float(_s.get("seasonal_bias",       0.0))
            _sconf = float(_s.get("seasonal_confidence", 0.0))
            # Only apply if model has meaningful confidence (R² > 0.05)
            if _sconf > 0.05 and atr > 0:
                if _bias < -0.5:
                    # Bad hour: tighten SL (closer to entry = cut losses faster)
                    _sl_tighten = 1.0 - min(0.20, abs(_bias) * 0.05)
                    stop_loss = close - direction * atr * sl_mult * _sl_tighten
                elif _bias > 0.5:
                    # Good hour: loosen TP (let winners run longer)
                    _tp_expand = 1.0 + min(0.20, _bias * 0.05)
                    take_profit = close + direction * atr * tp_mult * _tp_expand
        except Exception:
            pass

        return AggregatedSignal(
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            entry_price=close,
            stop_loss=stop_loss,
            take_profit=take_profit,
            regime=regime,
            strategies_fired=fired,
            strategies_long=len(long_votes),
            strategies_short=len(short_votes),
            strategies_total=total_votes,
            pattern_names=[p for p in pattern_names if p],
            signal_scores=signal_scores,
            atr=atr,
            metadata={
                "agreement_ratio":  agreement_ratio,
                "ml_direction":     ml_direction,
                "ml_confidence":    ml_confidence,
                "regime_conf":      regime_conf,
                "total_long_wt":    total_long_weight,
                "total_short_wt":   total_short_weight,
            },
        )

    def _run_special_strategy(self, strategy: BaseStrategy,
                               df: pd.DataFrame, symbol: str, regime: str,
                               sentiment_score: float,
                               fg_score: Optional[int],
                               onchain: Optional[Dict]) -> Optional[TradeSignal]:
        """Handle strategies that require external data injection."""
        if isinstance(strategy, FearGreedStrategy) and fg_score is not None:
            return strategy.generate_signal_from_score(fg_score, df, symbol, regime)
        if isinstance(strategy, SentimentMomentumStrategy):
            return strategy.generate_signal_with_sentiment(df, sentiment_score, symbol, regime)
        if isinstance(strategy, OnChainSignalStrategy) and onchain:
            sv = float(onchain.get("stablecoin_velocity", 1.0))
            ei = float(onchain.get("exchange_inflow_change", 0.0))
            return strategy.generate_signal_with_onchain(df, sv, ei, symbol, regime)
        if isinstance(strategy, FundingRateStrategy) and onchain:
            # funding_rate lives in extras (onchain), not in df columns — inject it
            fr = float(onchain.get("funding_rate", 0) or 0)
            if fr != 0:
                df_inj = df.copy()
                df_inj["funding_rate"] = fr
                return strategy.generate_signal(df_inj, symbol, regime)
        return None

    def _no_signal(self, symbol: str, regime: str = "unknown") -> AggregatedSignal:
        return AggregatedSignal(
            symbol=symbol, direction=0, confidence=0.0,
            entry_price=0.0, stop_loss=0.0, take_profit=0.0,
            regime=regime,
        )

    def record_trade_outcome(self, strategy_names: List[str],
                              won: bool, pnl: float,
                              mfe: float = 0, mae: float = 0) -> None:
        """Update per-strategy performance database after trade close."""
        for name in strategy_names:
            try:
                update_strategy_performance(name, won, pnl, mfe, mae)
            except Exception as e:
                log.debug(f"Strategy performance update error [{name}]: {e}")

        # Every 50 closed trades, re-validate all strategies for causal signal quality
        try:
            perf = get_all_strategy_performance()
            total_trades = sum(p.get("total_trades", 0) if isinstance(p, dict) else getattr(p, "total_trades", 0) for p in perf)
            if total_trades > 0 and total_trades % 50 == 0:
                import threading
                threading.Thread(target=self._run_causal_validation,
                                 daemon=True, name="causal-validator").start()
        except Exception:
            pass

    def _run_causal_validation(self) -> None:
        """
        Validate each strategy's causal signal quality using trade history.
        Runs in a background thread every 50 trades.
        Builds signal/return series from DB and tests Granger causality.
        """
        try:
            import pandas as pd
            from ml.causal_inference import get_signal_validator
            from database.db_manager import get_closed_trades

            validator = get_signal_validator()
            trades_list = get_closed_trades(limit=500)
            if not trades_list or len(trades_list) < 30:
                return
            trades_df = pd.DataFrame(trades_list)

            # Group trades by strategy and build (signal, return) series
            strategy_col = "strategy" if "strategy" in trades_df.columns else None
            if strategy_col is None:
                return

            for strat_name in trades_df[strategy_col].dropna().unique():
                strat_trades = trades_df[trades_df[strategy_col] == strat_name]
                if len(strat_trades) < 20:
                    continue
                # Signal = trade direction (1=long, -1=short)
                # Return = actual pnl_pct — test if direction Granger-causes pnl
                signals = pd.Series(strat_trades["direction"].values.astype(float))
                returns = pd.Series(strat_trades["pnl_pct"].values.astype(float))
                validator.validate_strategy(strat_name, signals, returns)

            log.info(f"Causal validation complete for "
                     f"{len(validator.get_all_results())} strategies")
        except Exception as e:
            log.debug(f"Causal validation error: {e}")

    def get_strategy_summary(self) -> Dict:
        """Returns count and list of all registered strategies."""
        by_cat: Dict[str, List[str]] = {}
        for key, (strat, cat) in self._strategies.items():
            by_cat.setdefault(cat, [])
            if strat.name not in by_cat[cat]:
                by_cat[cat].append(strat.name)
        return {
            "total": len(self._strategies),
            "by_category": {cat: {"count": len(names), "names": names}
                             for cat, names in by_cat.items()},
        }

    def get_top_performing_strategies(self, top_k: int = 10) -> List[Dict]:
        """Return top strategies ranked by win rate × avg PnL."""
        results = []
        for name, perf in self._performance_cache.items():
            if perf["trades"] >= 5:
                score = perf["win_rate"] * max(0, perf["avg_pnl"])
                results.append({"name": name, "score": score, **perf})
        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]


# ── Module singleton (used by genetic_evolution.py) ───────────────────────────

_selector_instance = None
_selector_lock     = __import__("threading").Lock()

def get_selector_instance():
    """Return the running StrategySelector singleton, or None if not started."""
    return _selector_instance

def set_selector_instance(sel):
    global _selector_instance
    with _selector_lock:
        _selector_instance = sel
