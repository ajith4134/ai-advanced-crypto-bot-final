"""
Experimental Strategy Engine  —  20 Named Ideas
================================================
Every exploration trade is assigned one of 20 named hypotheses (or "general"
when none fires).  Each idea answers a different scientific question and its
closed-trade results are tracked separately in the Exploration dashboard panel.

BATCH 1 — original 12 research ideas (all Tier-1/2 professional strategies)
  1.  CVD_DIVERGENCE_REVERSAL       — CVD vs price divergence fade
  2.  VOLATILITY_SQUEEZE_IGNITION   — BB-inside-KC compression breakout
  3.  WYCKOFF_SPRING                — institutional spring / upthrust
  4.  LIQUIDATION_CASCADE_RIDE      — post-cascade OHLCV bounce
  5.  SESSION_OPEN_BREAKOUT         — London / NY open momentum
  6.  OI_PRICE_DIVERGENCE           — OI build vs stalling price
  7.  FUNDING_EXTREME_REVERSAL      — overcrowded funding side
  8.  PANIC_BOTTOM_BOUNCE           — F&G + funding + OI capitulation
  9.  CROSS_SECTIONAL_MOMENTUM      — relative strength continuation
  10. SMART_MONEY_ORDER_BLOCK       — ICT order-block retest
  11. BTC_ETH_STAT_ARB              — BTC/ETH cointegration z-score
  12. ALTCOIN_SEASON_ROTATION       — BTC dominance macro signal

BATCH 2 — research-doc typed-exploration ideas (single-position subset)
  13. CVD_DIVERGENCE_REVERSAL       (see batch 1 #1)
  14. ANTI_SIGNAL                   — opposite direction signal quality test
  15. UNCERTAINTY_EXPLORER          — target high model-disagreement signals
  16. REGIME_GAP_EXPLORER           — active learning: fill data-thin regimes
  17. CARRY_EXPERIMENT              — pure funding-rate harvest
  18. RECOVERY_ARC                  — mean-reversion test after extreme move
  19. CASCADE_AFTERMATH             — snap-back after cascade_score drops
  (20. DREAMER_GUIDED              — world-model uncertainty exploration — see below)

BATCH 3 — high-frequency micro scalping
  20. MICRO_SPIKE_SCALP             — volume-coil breakout, 0.3% TP, 2-bar max hold

GATE_CHALLENGER is handled in paper_trader (gate interception), not here.

All detectors return {"idea": <str>, "direction": 1|-1, "confidence": <float>}
or None when no signal.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from core.logger import get_logger

log = get_logger("experimental_strategies")

# ── Thresholds ────────────────────────────────────────────────────────────────

# FUNDING
_FUNDING_SHORT_THRESHOLD  =  0.0008   # +0.08%/8h → overcrowded longs → SHORT
_FUNDING_LONG_THRESHOLD   = -0.0003   # -0.03%/8h → overcrowded shorts → LONG

# CARRY_EXPERIMENT — harvest funding income for 3 periods
_CARRY_TRIGGER            =  0.0005   # |funding| > 0.05%/8h to carry-trade

# SQUEEZE
_SQUEEZE_MIN_BARS = 3

# WYCKOFF
_WYCKOFF_VOL_MULT     = 1.5
_WYCKOFF_MIN_PENE_PCT = 0.001

# LIQUIDATION CASCADE RIDE (OHLCV-based)
_CASCADE_BAR_MULT     = 2.5
_CASCADE_VOL_MULT     = 2.0
_CASCADE_LOOKBACK     = 4

# CASCADE_AFTERMATH (cascade-score drop trigger)
_CASCADE_SCORE_FIRED  = 0.65   # cascade was this intense recently
_CASCADE_COOL_BARS    = 6      # look back 6 bars

# SESSION OPEN BREAKOUT (UTC)
_LONDON_OPEN_H,  _LONDON_OPEN_M  =  7,  0
_NY_OPEN_H,      _NY_OPEN_M      = 13, 30
_SESSION_WINDOW_MIN = 45
_SESSION_RANGE_BARS = 8

# OI PRICE DIVERGENCE
_OI_GROWTH_THRESHOLD    = 0.003
_PRICE_RANGE_ATR_THRESH = 0.60
_OI_FUNDING_MIN         = 0.0002

# PANIC BOTTOM
_PANIC_FG_MAX      = 20
_PANIC_FUNDING_MAX = -0.0002
_PANIC_OI_VEL_MAX  = 0.0

# CROSS-SECTIONAL MOMENTUM
_XS_MOM_LOOKBACK   = 6
_XS_MOM_MIN_RETURN = 0.003

# ICT ORDER BLOCK
_OB_IMPULSE_ATR_MULT  = 1.5
_OB_LOOKBACK_BARS     = 30
_OB_RETEST_TOLERANCE  = 0.001

# CVD DIVERGENCE
_CVD_WINDOW       = 10    # number of bars for divergence scan
_CVD_MIN_PRICE_CHG = 0.003  # price must have moved at least 0.3% for divergence

# BTC/ETH STAT ARB
_STATARB_Z_THRESH   = 2.0   # z-score threshold for entry
_STATARB_ROLL_BARS  = 50    # rolling window for mean/std

# ALTCOIN ROTATION
_BTCDOM_ALT_SEASON   = 54.0   # BTC.D below this → alts outperforming → LONG alts
_BTCDOM_BTC_SEASON   = 58.0   # BTC.D above this → BTC dominates → LONG BTC only

# ANTI_SIGNAL
_ANTI_MIN_CONF = 50.0   # only flip signals that had at least 50% confidence

# UNCERTAINTY EXPLORER
_UNCERT_LOW    = 48.0   # confidence range 48-62% = high disagreement
_UNCERT_HIGH   = 62.0

# REGIME GAP EXPLORER
_REGIME_GAP_THRESHOLD = 30   # fewer than 30 trades in current regime = gap

# RECOVERY ARC
_RECOVERY_MOVE_PCT = 0.05   # 5% move in last 5 bars → enter opposite

# DREAMER GUIDED
_DREAMER_CONF_THRESH = 0.45  # dreamer confidence below this → explore

# MICRO SPIKE SCALP
_SCALP_VOL_MULT       = 2.5    # last-bar volume must be ≥ 2.5× 10-bar avg
_SCALP_COIL_PCT       = 0.004  # 3-bar price range must be < 0.4% of price (coiled)
_SCALP_ATR_MULT       = 1.3    # last-bar range must be ≥ 1.3× 4-bar avg (velocity)
_SCALP_RSI_LO         = 40.0   # RSI floor — not oversold already
_SCALP_RSI_HI         = 65.0   # RSI ceiling — not overbought already

# Base confidence values
_CONF_CVD      = 67.0
_CONF_SQUEEZE  = 65.0
_CONF_WYCKOFF  = 70.0
_CONF_CASCADE  = 63.0
_CONF_AFTERMATH= 66.0
_CONF_SESSION  = 62.0
_CONF_OIDIV    = 61.0
_CONF_FUNDING  = 68.0
_CONF_PANIC    = 72.0
_CONF_XSMOM    = 60.0
_CONF_OB       = 66.0
_CONF_STATARB  = 65.0
_CONF_ALTROT   = 62.0
_CONF_ANTI     = 55.0
_CONF_UNCERT   = 58.0
_CONF_REGIME   = 60.0
_CONF_CARRY    = 63.0
_CONF_RECOVERY = 62.0
_CONF_DREAMER  = 60.0
_CONF_SCALP    = 72.0


class ExperimentalStrategyEngine:
    """
    Runs all 19 experimental idea detectors in priority order.
    Returns the first (highest priority) idea that fires, or None.

    Called from paper_trader._evaluate_symbol when _is_exploration=True:
        result = engine.detect(symbol, df, extras,
                               fg_score, scanner_scores,
                               main_direction, agg_confidence,
                               current_regime)
    """

    def __init__(self):
        self._squeeze_state: dict = {}
        self._ob_cache: dict = {}

    # ── Public entry point ────────────────────────────────────────────────────

    def detect(self,
               symbol:         str,
               df:             pd.DataFrame,
               extras:         dict,
               fg_score=None,
               scanner_scores: dict | None = None,
               main_direction: int   = 0,
               agg_confidence: float = 0.0,
               current_regime: str   = "unknown") -> dict | None:
        """
        Priority list (fastest / most time-sensitive first):
         1. MICRO_SPIKE_SCALP        — volume coil breakout, 0.3% TP, 2-bar hold
         2. CASCADE_AFTERMATH        — cascade just resolved
         3. CVD_DIVERGENCE_REVERSAL  — tick-level divergence
         4. LIQUIDATION_CASCADE_RIDE — OHLCV cascade flush
         5. WYCKOFF_SPRING           — intra-bar structural
         6. RECOVERY_ARC             — after extreme move
         7. ANTI_SIGNAL              — direction-flip test
         8. SESSION_OPEN_BREAKOUT    — time-window specific
         9. VOLATILITY_SQUEEZE       — structural compression
        10. UNCERTAINTY_EXPLORER     — high model disagreement
        11. REGIME_GAP_EXPLORER      — active learning fill
        12. OI_PRICE_DIVERGENCE      — leverage build vs price
        13. SMART_MONEY_ORDER_BLOCK  — ICT retest
        14. CARRY_EXPERIMENT         — passive funding harvest
        15. BTC_ETH_STAT_ARB         — cointegration z-score
        16. ALTCOIN_SEASON_ROTATION  — macro BTC.D signal
        17. FUNDING_EXTREME_REVERSAL — overcrowded funding
        18. PANIC_BOTTOM_BOUNCE      — multi-factor capitulation
        19. DREAMER_GUIDED           — world-model uncertainty
        20. CROSS_SECTIONAL_MOMENTUM — relative strength
        """
        if df is None or len(df) < 20:
            return None

        # Load the Idea Intelligence engine to check suspensions and Thompson-sample
        try:
            from trading.idea_intelligence import get_idea_intelligence
            intelligence = get_idea_intelligence()
        except Exception:
            intelligence = None

        detectors = [
            ("MICRO_SPIKE_SCALP",           lambda: self._detect_micro_spike_scalp(df)),
            ("CASCADE_AFTERMATH",           lambda: self._detect_cascade_aftermath(symbol, df)),
            ("CVD_DIVERGENCE_REVERSAL",     lambda: self._detect_cvd_divergence(df)),
            ("LIQUIDATION_CASCADE_RIDE",    lambda: self._detect_liquidation_cascade(df)),
            ("WYCKOFF_SPRING",              lambda: self._detect_wyckoff_spring(df)),
            ("RECOVERY_ARC",                lambda: self._detect_recovery_arc(df, main_direction)),
            ("ANTI_SIGNAL",                 lambda: self._detect_anti_signal(main_direction, agg_confidence)),
            ("SESSION_OPEN_BREAKOUT",       lambda: self._detect_session_open_breakout(df)),
            ("VOLATILITY_SQUEEZE_IGNITION", lambda: self._detect_volatility_squeeze(symbol, df)),
            ("UNCERTAINTY_EXPLORER",        lambda: self._detect_uncertainty_explorer(main_direction, agg_confidence)),
            ("REGIME_GAP_EXPLORER",         lambda: self._detect_regime_gap(current_regime, main_direction)),
            ("OI_PRICE_DIVERGENCE",         lambda: self._detect_oi_divergence(df, extras)),
            ("SMART_MONEY_ORDER_BLOCK",     lambda: self._detect_order_block(symbol, df)),
            ("CARRY_EXPERIMENT",            lambda: self._detect_carry_experiment(extras, main_direction)),
            ("BTC_ETH_STAT_ARB",            lambda: self._detect_btc_eth_stat_arb(symbol, df)),
            ("ALTCOIN_SEASON_ROTATION",     lambda: self._detect_altcoin_rotation(symbol, main_direction)),
            ("FUNDING_EXTREME_REVERSAL",    lambda: self._detect_funding_extreme(symbol, extras)),
            ("PANIC_BOTTOM_BOUNCE",         lambda: self._detect_panic_bottom(extras, fg_score)),
            ("DREAMER_GUIDED",              lambda: self._detect_dreamer_guided(df, extras, main_direction)),
            ("CROSS_SECTIONAL_MOMENTUM",    lambda: self._detect_xs_momentum(symbol, df, scanner_scores)),
        ]

        # ── Run ALL detectors — collect every idea that fires ─────────────────
        # Then use Thompson Sampling to pick the winner among candidates.
        # Suspended ideas are skipped.  USER_IDEA_ORIGINAL is always an option
        # (returned by paper_trader when detect() returns None), so we never
        # starve the original exploration concept of its budget.
        candidates = []
        for idea_name, fn in detectors:
            # Skip suspended ideas
            if intelligence and intelligence.is_suspended(idea_name):
                log.debug(f"[Experiment] {symbol} {idea_name} SUSPENDED — skipping")
                continue
            try:
                result = fn()
                if result:
                    candidates.append(result)
            except Exception as _e:
                log.debug(f"[Experiment] {idea_name} error [{symbol}]: {_e}")

        if not candidates:
            return None   # paper_trader will use USER_IDEA_ORIGINAL

        # ── Thompson Sampling: select best candidate ──────────────────────────
        if intelligence and len(candidates) > 1:
            selected = intelligence.select_from_candidates(candidates)
        else:
            selected = candidates[0]

        log.info(
            f"[Experiment] {symbol} {selected['idea']} selected "
            f"({'LONG' if selected['direction']==1 else 'SHORT'}) "
            f"conf={selected['confidence']:.1f}% "
            f"[{len(candidates)} candidate(s)]"
        )
        return selected

    # ════════════════════════════════════════════════════════════════════
    # BATCH 3 — HIGH-FREQUENCY MICRO SCALPING
    # ════════════════════════════════════════════════════════════════════

    # ── IDEA 20: MICRO SPIKE SCALP ───────────────────────────────────────

    def _detect_micro_spike_scalp(self, df: pd.DataFrame) -> dict | None:
        """
        Volume-Coil Breakout Micro Scalp.

        Detects symbols that have been sitting in a very tight price coil
        (< 0.4% range over 3 bars) while volume is surging.  The combination
        of compressed price + high-volume breakout starting is the classic
        "spring release" pattern used by scalpers to catch the first 0.3%
        of a spike before it exhausts.

        Entry conditions (ALL must hold):
          1. Volume spike: last bar volume ≥ 2.5× the 10-bar average — something
             is happening RIGHT NOW (institutions accumulating / stop-hunt)
          2. Tight coil: prior 3-bar H/L range < 0.4% of price — energy compressed
          3. Breakout starting: close piercing above the 3-bar high (LONG) or
             below the 3-bar low (SHORT) — the release has begun
          4. Velocity: last bar's range ≥ 1.3× the 4-bar average bar range —
             the bar itself is expanding, confirming momentum
          5. RSI filter (40–65): not entering into an already overbought/oversold
             move — we want a FRESH spike, not a blow-off top or dead-cat bounce

        Trade parameters (set by paper_trader, NOT by standard exploration rules):
          - TP : entry × ±0.30%  (tight — exit as soon as the spike lands)
          - SL : entry × ±0.50%  (cut fast if wrong — scalps cannot afford to run)
          - max_hold_bars = 2     (enforces 2-bar / ~30 min maximum — exit or be flat)
          - size = 0.15× normal  (small per-trade so high-frequency doesn't overexpose)

        Goal: 10–50 trades/hour at $1–3 USDT profit each = $10–$50/hr cumulative.
        The IdeaIntelligence engine tracks this idea separately and scales up
        capital (via get_capital_multiplier) when win-rate is proven ≥ 50%.
        """
        if len(df) < 15:
            return None

        close  = df["close"].values
        high   = df["high"].values
        low    = df["low"].values
        volume = df["volume"].values

        cur_close = float(close[-1])
        if cur_close <= 0:
            return None

        # ── 1. Volume spike ───────────────────────────────────────────────
        avg_vol_10 = float(np.mean(volume[-11:-1]))
        if avg_vol_10 <= 0:
            return None
        if float(volume[-1]) < _SCALP_VOL_MULT * avg_vol_10:
            return None

        # ── 2. Tight coil over last 3 bars (excluding current) ────────────
        coil_hi = float(np.max(high[-4:-1]))
        coil_lo = float(np.min(low[-4:-1]))
        coil_range_pct = (coil_hi - coil_lo) / (cur_close + 1e-10)
        if coil_range_pct >= _SCALP_COIL_PCT:
            return None  # price was already ranging too wide — not a coil

        # ── 3. Breakout: current close pierces the coil boundary ──────────
        breakout_up   = cur_close > coil_hi * 1.0003
        breakout_down = cur_close < coil_lo * 0.9997
        if not (breakout_up or breakout_down):
            return None

        # ── 4. Velocity: current bar range ≥ 1.3× the 4-bar avg ──────────
        avg_range_4 = float(np.mean([high[i] - low[i] for i in range(-5, -1)]))
        cur_range   = float(high[-1]) - float(low[-1])
        if avg_range_4 <= 0 or cur_range < _SCALP_ATR_MULT * avg_range_4:
            return None

        # ── 5. RSI filter ─────────────────────────────────────────────────
        if "rsi_14" in df.columns:
            rsi = float(df["rsi_14"].values[-1])
            if not (_SCALP_RSI_LO <= rsi <= _SCALP_RSI_HI):
                return None

        # ── Confidence: scales with volume surge and breakout magnitude ───
        vol_surge   = float(volume[-1]) / (avg_vol_10 + 1e-10)
        break_depth = abs(cur_close - (coil_hi if breakout_up else coil_lo)) / (cur_close + 1e-10)
        conf = min(88.0, _CONF_SCALP
                   + (vol_surge - _SCALP_VOL_MULT) * 3.0
                   + break_depth * 1000)

        return {
            "idea":       "MICRO_SPIKE_SCALP",
            "direction":  1 if breakout_up else -1,
            "confidence": round(conf, 1),
        }

    # ════════════════════════════════════════════════════════════════════
    # BATCH 1 — ORIGINAL 12 IDEAS
    # ════════════════════════════════════════════════════════════════════

    # ── IDEA 1: CVD DIVERGENCE REVERSAL ─────────────────────────────────

    def _detect_cvd_divergence(self, df: pd.DataFrame) -> dict | None:
        """
        Cumulative Volume Delta vs Price Divergence.

        CVD = cumulative (aggressive buys − aggressive sells).
        Bearish divergence: price makes higher high BUT CVD makes lower high
          → buyers are exhausted, institutions distributing → SHORT.
        Bullish divergence: price makes lower low BUT CVD makes higher low
          → sellers exhausted, spring loading → LONG.

        This is one of the highest-probability professional setups: the
        divergence shows the REALITY behind the price move (was it driven by
        genuine aggression or just passive lifting?).
        """
        if "cvd" not in df.columns or len(df) < _CVD_WINDOW * 2 + 2:
            return None

        close = df["close"].values
        cvd   = df["cvd"].values

        # Split into two halves: prior window and recent window
        mid = len(close) - _CVD_WINDOW - 1
        if mid < _CVD_WINDOW:
            return None

        prior_close = close[mid - _CVD_WINDOW: mid]
        recent_close = close[mid: mid + _CVD_WINDOW]
        prior_cvd    = cvd[mid - _CVD_WINDOW: mid]
        recent_cvd   = cvd[mid: mid + _CVD_WINDOW]

        prior_hi   = float(np.max(prior_close))
        recent_hi  = float(np.max(recent_close))
        prior_lo   = float(np.min(prior_close))
        recent_lo  = float(np.min(recent_close))
        prior_cvd_hi = float(np.max(prior_cvd))
        recent_cvd_hi = float(np.max(recent_cvd))
        prior_cvd_lo  = float(np.min(prior_cvd))
        recent_cvd_lo = float(np.min(recent_cvd))

        price_move = (prior_hi - prior_lo) / (prior_lo + 1e-10)
        if price_move < _CVD_MIN_PRICE_CHG:
            return None  # price not moving enough to create real divergence

        # Bearish divergence: price higher high + CVD lower high
        bearish_div = (recent_hi > prior_hi * 1.001 and
                       recent_cvd_hi < prior_cvd_hi * 0.999)
        # Bullish divergence: price lower low + CVD higher low
        bullish_div = (recent_lo < prior_lo * 0.999 and
                       recent_cvd_lo > prior_cvd_lo * 1.001)

        if bearish_div:
            price_ext = (recent_hi - prior_hi) / (prior_hi + 1e-10)
            cvd_div   = (prior_cvd_hi - recent_cvd_hi) / (abs(prior_cvd_hi) + 1e-10)
            conf = min(84.0, _CONF_CVD + price_ext * 2000 + cvd_div * 1000)
            return {"idea": "CVD_DIVERGENCE_REVERSAL", "direction": -1,
                    "confidence": round(conf, 1)}

        if bullish_div:
            price_ext = (prior_lo - recent_lo) / (prior_lo + 1e-10)
            cvd_div   = (recent_cvd_lo - prior_cvd_lo) / (abs(prior_cvd_lo) + 1e-10)
            conf = min(84.0, _CONF_CVD + price_ext * 2000 + cvd_div * 1000)
            return {"idea": "CVD_DIVERGENCE_REVERSAL", "direction": 1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 2: VOLATILITY SQUEEZE IGNITION ─────────────────────────────

    def _detect_volatility_squeeze(self, symbol: str,
                                    df: pd.DataFrame) -> dict | None:
        """BB-inside-KC compression breakout (TTM Squeeze)."""
        close  = df["close"].values
        n      = len(close)
        if n < 25:
            return None

        sq_avail = all(c in df.columns for c in
                       ["squeeze", "bb_upper", "bb_lower", "bb_mid", "kc_upper", "kc_lower"])

        if sq_avail:
            squeeze_arr = df["squeeze"].values.astype(int)
            bb_upper = df["bb_upper"].values
            bb_lower = df["bb_lower"].values
            bb_mid   = df["bb_mid"].values
            kc_upper = df["kc_upper"].values
            kc_lower = df["kc_lower"].values
        else:
            if "atr_14" not in df.columns:
                return None
            atr      = df["atr_14"].values
            sma20    = pd.Series(close).rolling(20).mean().values
            std20    = pd.Series(close).rolling(20).std().values
            bb_upper = sma20 + 2.0 * std20
            bb_lower = sma20 - 2.0 * std20
            bb_mid   = sma20
            ema20    = pd.Series(close).ewm(span=20, adjust=False).mean().values
            kc_upper = ema20 + 1.5 * atr
            kc_lower = ema20 - 1.5 * atr
            squeeze_arr = ((bb_upper < kc_upper) & (bb_lower > kc_lower)).astype(int)

        if np.any(np.isnan(squeeze_arr[-(_SQUEEZE_MIN_BARS + 2):])):
            return None

        was_in_squeeze = np.all(squeeze_arr[-(_SQUEEZE_MIN_BARS + 1):-1] == 1)
        if not was_in_squeeze:
            state = self._squeeze_state.setdefault(symbol, {"in_squeeze": False, "bars": 0})
            state["in_squeeze"] = bool(squeeze_arr[-1] == 1)
            state["bars"] = (state["bars"] + 1) if state["in_squeeze"] else 0
            return None

        cur_c = close[-1]; mid = bb_mid[-1]
        if np.any(np.isnan([bb_upper[-1], bb_lower[-1], kc_upper[-1], kc_lower[-1], mid])):
            return None

        breakout_up   = bb_upper[-1] > kc_upper[-1] and cur_c > mid
        breakout_down = bb_lower[-1] < kc_lower[-1] and cur_c < mid
        if not (breakout_up or breakout_down):
            return None

        squeeze_len = int(np.sum(squeeze_arr[max(0, n - 20):-1]))
        conf = min(82.0, _CONF_SQUEEZE + squeeze_len * 1.2)
        self._squeeze_state[symbol] = {"in_squeeze": False, "bars": 0}

        return {"idea": "VOLATILITY_SQUEEZE_IGNITION",
                "direction": 1 if breakout_up else -1,
                "confidence": round(conf, 1)}

    # ── IDEA 3: WYCKOFF SPRING / UPTHRUST ───────────────────────────────

    def _detect_wyckoff_spring(self, df: pd.DataFrame) -> dict | None:
        """Wyckoff Phase-C Spring (LONG) and Upthrust After Distribution (SHORT)."""
        close  = df["close"].values
        high   = df["high"].values
        low    = df["low"].values
        volume = df["volume"].values

        if len(close) < 25:
            return None

        h_lb = high[-21:-1]; l_lb = low[-21:-1]; v_lb = volume[-21:-1]
        if len(h_lb) < 20:
            return None

        sw_low  = float(np.min(l_lb))
        sw_high = float(np.max(h_lb))
        avg_vol = float(np.mean(v_lb))
        if avg_vol <= 0:
            return None

        cur_lo = float(low[-1]); cur_hi = float(high[-1])
        cur_cl = float(close[-1]); cur_vo = float(volume[-1])

        if (cur_lo < sw_low and cur_cl > sw_low and
                cur_vo >= _WYCKOFF_VOL_MULT * avg_vol):
            pene = (sw_low - cur_lo) / sw_low
            if pene < _WYCKOFF_MIN_PENE_PCT:
                return None
            recl = (cur_cl - sw_low) / sw_low
            conf = min(88.0, _CONF_WYCKOFF + pene * 4000 + recl * 2000)
            return {"idea": "WYCKOFF_SPRING", "direction": 1,
                    "confidence": round(conf, 1)}

        if (cur_hi > sw_high and cur_cl < sw_high and
                cur_vo >= _WYCKOFF_VOL_MULT * avg_vol):
            pene = (cur_hi - sw_high) / sw_high
            if pene < _WYCKOFF_MIN_PENE_PCT:
                return None
            recl = (sw_high - cur_cl) / sw_high
            conf = min(88.0, _CONF_WYCKOFF + pene * 4000 + recl * 2000)
            return {"idea": "WYCKOFF_SPRING", "direction": -1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 4: LIQUIDATION CASCADE RIDE (OHLCV) ────────────────────────

    def _detect_liquidation_cascade(self, df: pd.DataFrame) -> dict | None:
        """Post-cascade bounce via OHLCV bar pattern (range ≥ 2.5×ATR + vol spike)."""
        if len(df) < 15:
            return None

        close  = df["close"].values
        high   = df["high"].values
        low    = df["low"].values
        volume = df["volume"].values

        if "atr_14" in df.columns:
            atr = float(df["atr_14"].values[-1] or 0)
        else:
            atr = float(np.std(np.diff(close[-20:])) * np.sqrt(2)) if len(close) >= 20 else 0
        if atr <= 0:
            return None

        avg_vol = float(np.mean(volume[-15:-1]))
        if avg_vol <= 0:
            return None

        if (high[-1] - low[-1]) / atr >= 1.5:
            return None  # still cascading

        for i in range(-(_CASCADE_LOOKBACK + 1), -1):
            bar_range = high[i] - low[i]
            bar_vol   = volume[i]
            bar_mid   = (high[i] + low[i]) / 2.0
            cascade_mag = bar_range / atr
            vol_spike   = bar_vol / avg_vol

            if cascade_mag >= _CASCADE_BAR_MULT and vol_spike >= _CASCADE_VOL_MULT:
                bar_body_pct = (close[i] - bar_mid) / bar_range
                if bar_body_pct < -0.1:
                    cascade_dir = -1
                elif bar_body_pct > 0.1:
                    cascade_dir = 1
                else:
                    continue
                conf = min(82.0, _CONF_CASCADE
                           + (cascade_mag - _CASCADE_BAR_MULT) * 3.5
                           + (vol_spike    - _CASCADE_VOL_MULT) * 2.5)
                return {"idea": "LIQUIDATION_CASCADE_RIDE",
                        "direction": -cascade_dir,
                        "confidence": round(conf, 1)}

        return None

    # ── IDEA 5: SESSION OPEN BREAKOUT ───────────────────────────────────

    def _detect_session_open_breakout(self, df: pd.DataFrame) -> dict | None:
        """London (07:00 UTC) / NY (13:30 UTC) open range breakout."""
        if len(df) < _SESSION_RANGE_BARS + 4:
            return None

        now  = datetime.now(timezone.utc)
        h, m = now.hour, now.minute

        in_london = (h == _LONDON_OPEN_H and m <= _SESSION_WINDOW_MIN) or \
                    (h == _LONDON_OPEN_H - 1 and m >= 50)
        in_ny     = (h == 13 and 30 <= m <= 59) or (h == 14 and m <= 15)

        if not (in_london or in_ny):
            return None

        pre_s = -(_SESSION_RANGE_BARS + 2)
        pre_e = -2
        pre_high = float(np.max(df["high"].values[pre_s:pre_e]))
        pre_low  = float(np.min(df["low"].values[pre_s:pre_e]))
        pre_vol  = float(np.mean(df["volume"].values[pre_s:pre_e]))
        rng      = pre_high - pre_low

        if rng <= 0 or pre_vol <= 0:
            return None

        cur_close = float(df["close"].values[-1])
        cur_vol   = float(df["volume"].values[-1])

        breakout_up   = cur_close > pre_high * 1.0010 and cur_vol > 1.2 * pre_vol
        breakout_down = cur_close < pre_low  * 0.9990 and cur_vol > 1.2 * pre_vol

        if not (breakout_up or breakout_down):
            return None

        ref      = pre_high if breakout_up else pre_low
        strength = abs(cur_close - ref) / rng
        conf     = min(78.0, _CONF_SESSION + strength * 25.0)

        return {"idea": "SESSION_OPEN_BREAKOUT",
                "direction": 1 if breakout_up else -1,
                "confidence": round(conf, 1)}

    # ── IDEA 6: OI PRICE DIVERGENCE ─────────────────────────────────────

    def _detect_oi_divergence(self, df: pd.DataFrame, extras: dict) -> dict | None:
        """OI growing + price stalling → fade the crowded side."""
        oi      = float(extras.get("open_interest", 0) or 0)
        oi_vel  = float(extras.get("oi_velocity",   0) or 0)
        funding = float(extras.get("funding_rate",  0) or 0)

        if oi <= 0 or oi_vel <= 0:
            return None
        if oi_vel / (oi + 1e-10) < _OI_GROWTH_THRESHOLD:
            return None

        if "atr_14" not in df.columns:
            return None
        atr = float(df["atr_14"].values[-1] or 0)
        if atr <= 0:
            return None

        price_range_3 = (float(np.max(df["high"].values[-4:-1])) -
                         float(np.min(df["low"].values[-4:-1])))
        if price_range_3 / atr >= _PRICE_RANGE_ATR_THRESH:
            return None

        oi_growth_rate = oi_vel / (oi + 1e-10)
        growth_bonus = min(10.0, oi_growth_rate / _OI_GROWTH_THRESHOLD * 5.0)

        if funding > _OI_FUNDING_MIN:
            excess = (funding - _OI_FUNDING_MIN) / _OI_FUNDING_MIN
            conf   = min(78.0, _CONF_OIDIV + excess * 12.0 + growth_bonus)
            return {"idea": "OI_PRICE_DIVERGENCE", "direction": -1,
                    "confidence": round(conf, 1)}

        if funding < -_OI_FUNDING_MIN:
            excess = (abs(funding) - _OI_FUNDING_MIN) / _OI_FUNDING_MIN
            conf   = min(78.0, _CONF_OIDIV + excess * 12.0 + growth_bonus)
            return {"idea": "OI_PRICE_DIVERGENCE", "direction": 1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 7: FUNDING EXTREME REVERSAL ────────────────────────────────

    def _detect_funding_extreme(self, symbol: str, extras: dict) -> dict | None:
        """Contrarian entry at extreme positive or negative funding."""
        funding = float(extras.get("funding_rate", 0) or 0)
        oi_vel  = float(extras.get("oi_velocity",  0) or 0)

        if funding >= _FUNDING_SHORT_THRESHOLD:
            excess = (funding - _FUNDING_SHORT_THRESHOLD) / _FUNDING_SHORT_THRESHOLD
            conf   = min(85.0, _CONF_FUNDING + excess * 17.0)
            if oi_vel < 0:
                conf = min(88.0, conf + 4.0)
            return {"idea": "FUNDING_EXTREME_REVERSAL", "direction": -1,
                    "confidence": round(conf, 1)}

        if funding <= _FUNDING_LONG_THRESHOLD:
            excess = (abs(funding) - abs(_FUNDING_LONG_THRESHOLD)) / abs(_FUNDING_LONG_THRESHOLD)
            conf   = min(85.0, _CONF_FUNDING + excess * 17.0)
            if oi_vel < 0:
                conf = min(88.0, conf + 4.0)
            return {"idea": "FUNDING_EXTREME_REVERSAL", "direction": 1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 8: PANIC BOTTOM BOUNCE ─────────────────────────────────────

    def _detect_panic_bottom(self, extras: dict, fg_score) -> dict | None:
        """F&G ≤ 20 + funding negative + OI declining = max fear capitulation LONG."""
        try:
            fg = float(fg_score) if fg_score is not None else 50.0
        except (TypeError, ValueError):
            fg = 50.0

        funding = float(extras.get("funding_rate", 0) or 0)
        oi_vel  = float(extras.get("oi_velocity",  0) or 0)

        if not (fg <= _PANIC_FG_MAX and
                funding <= _PANIC_FUNDING_MAX and
                oi_vel < _PANIC_OI_VEL_MAX):
            return None

        fg_depth   = max(0.0, (_PANIC_FG_MAX - fg) / _PANIC_FG_MAX)
        fund_depth = max(0.0, (abs(funding) - abs(_PANIC_FUNDING_MAX)) /
                         abs(_PANIC_FUNDING_MAX))
        conf = min(88.0, _CONF_PANIC + fg_depth * 10.0 + fund_depth * 8.0)

        return {"idea": "PANIC_BOTTOM_BOUNCE", "direction": 1,
                "confidence": round(conf, 1)}

    # ── IDEA 9: CROSS-SECTIONAL MOMENTUM ────────────────────────────────

    def _detect_xs_momentum(self, symbol: str, df: pd.DataFrame,
                             scanner_scores: dict | None) -> dict | None:
        """Top/bottom 15% scanner rank + positive/negative 6-bar return."""
        if len(df) < _XS_MOM_LOOKBACK + 5:
            return None

        close = df["close"].values
        ret_6 = (close[-1] - close[-(_XS_MOM_LOOKBACK + 1)]) / (
                 close[-(_XS_MOM_LOOKBACK + 1)] + 1e-10)
        ema20       = float(pd.Series(close).ewm(span=20, adjust=False).mean().iloc[-1])
        above_trend = close[-1] > ema20

        if scanner_scores and len(scanner_scores) >= 5:
            scores_list = [v for v in scanner_scores.values()
                           if isinstance(v, (int, float)) and v > 0]
            if not scores_list:
                return None
            own_score = float(scanner_scores.get(symbol, 0) or 0)
            if own_score <= 0:
                return None
            pct_rank = sum(1 for s in scores_list if s <= own_score) / len(scores_list)
        else:
            pct_rank = 0.85 if ret_6 >= _XS_MOM_MIN_RETURN else 0.15

        if pct_rank >= 0.85 and ret_6 >= _XS_MOM_MIN_RETURN and above_trend:
            excess = max(0.0, pct_rank - 0.85) / 0.15
            conf   = min(78.0, _CONF_XSMOM + excess * 18.0 + min(ret_6 * 1000, 8.0))
            return {"idea": "CROSS_SECTIONAL_MOMENTUM", "direction": 1,
                    "confidence": round(conf, 1)}

        if pct_rank <= 0.15 and ret_6 <= -_XS_MOM_MIN_RETURN and not above_trend:
            excess = max(0.0, 0.15 - pct_rank) / 0.15
            conf   = min(78.0, _CONF_XSMOM + excess * 18.0 + min(abs(ret_6) * 1000, 8.0))
            return {"idea": "CROSS_SECTIONAL_MOMENTUM", "direction": -1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 10: SMART MONEY ORDER BLOCK ────────────────────────────────

    def _detect_order_block(self, symbol: str, df: pd.DataFrame) -> dict | None:
        """ICT Order Block retest — last bearish/bullish candle before impulse."""
        if len(df) < _OB_LOOKBACK_BARS + 3 or "atr_14" not in df.columns:
            return None

        close  = df["close"].values
        open_  = df["open"].values
        high   = df["high"].values
        low    = df["low"].values
        atr    = float(df["atr_14"].values[-1] or 0)
        if atr <= 0:
            return None

        cur_close = float(close[-1]); cur_open = float(open_[-1])
        cur_high  = float(high[-1]);  cur_low  = float(low[-1])

        for i in range(-(_OB_LOOKBACK_BARS + 2), -3):
            impulse_range = high[i + 1] - low[i + 1]
            if impulse_range < _OB_IMPULSE_ATR_MULT * atr:
                continue

            impulse_bull = close[i + 1] > open_[i + 1]

            if impulse_bull and close[i] < open_[i]:     # bullish OB
                ob_hi = float(max(open_[i], close[i]))
                ob_lo = float(min(open_[i], close[i]))
                in_ob = ob_lo * (1 - _OB_RETEST_TOLERANCE) <= cur_close <= ob_hi * (1 + _OB_RETEST_TOLERANCE)
                if in_ob and cur_close > cur_open:
                    conf = min(82.0, _CONF_OB + (ob_hi - ob_lo) / atr * 3.0)
                    self._ob_cache[symbol] = {"dir": 1, "high": ob_hi, "low": ob_lo}
                    return {"idea": "SMART_MONEY_ORDER_BLOCK", "direction": 1,
                            "confidence": round(conf, 1)}

            elif not impulse_bull and close[i] > open_[i]:  # bearish OB
                ob_hi = float(max(open_[i], close[i]))
                ob_lo = float(min(open_[i], close[i]))
                in_ob = ob_lo * (1 - _OB_RETEST_TOLERANCE) <= cur_close <= ob_hi * (1 + _OB_RETEST_TOLERANCE)
                if in_ob and cur_close < cur_open:
                    conf = min(82.0, _CONF_OB + (ob_hi - ob_lo) / atr * 3.0)
                    self._ob_cache[symbol] = {"dir": -1, "high": ob_hi, "low": ob_lo}
                    return {"idea": "SMART_MONEY_ORDER_BLOCK", "direction": -1,
                            "confidence": round(conf, 1)}

        return None

    # ── IDEA 11: BTC/ETH STAT ARB ────────────────────────────────────────

    def _detect_btc_eth_stat_arb(self, symbol: str,
                                   df: pd.DataFrame) -> dict | None:
        """
        BTC/ETH Cointegration Z-Score.

        BTC and ETH price ratio is cointegrated — it mean-reverts reliably.
        When the z-score of the ratio exceeds ±2.0 std deviations, the
        spread has over-extended and will revert.

        Only fires on BTCUSDT or ETHUSDT.  Uses the current symbol's own
        price history and computes a rough BTC/ETH ratio z-score from the
        relative performance of BTC vs ETH in recent bars (cross-rate proxy).

        Academic evidence: BTC-ETH pairs trading — Sharpe 2.45, 16.34% APR.
        """
        if symbol not in ("BTCUSDT", "ETHUSDT"):
            return None

        if len(df) < _STATARB_ROLL_BARS + 5:
            return None

        # Proxy: use the symbol's own 50-bar return z-score as a relative
        # valuation signal (when BTC has outrun its mean vs history, it's
        # overextended relative to ETH and will revert).
        close  = df["close"].values
        n_roll = _STATARB_ROLL_BARS

        rolling_ret = np.array([
            (close[i] - close[i - n_roll]) / (close[i - n_roll] + 1e-10)
            for i in range(n_roll, len(close))
        ])
        if len(rolling_ret) < 20:
            return None

        mean_ret = float(np.mean(rolling_ret))
        std_ret  = float(np.std(rolling_ret))
        if std_ret <= 0:
            return None

        cur_ret = (close[-1] - close[-n_roll - 1]) / (close[-n_roll - 1] + 1e-10)
        z_score = (cur_ret - mean_ret) / std_ret

        if z_score > _STATARB_Z_THRESH:
            # Symbol has outrun its own history → expect mean reversion → SHORT
            conf = min(80.0, _CONF_STATARB + (z_score - _STATARB_Z_THRESH) * 5.0)
            return {"idea": "BTC_ETH_STAT_ARB", "direction": -1,
                    "confidence": round(conf, 1)}

        if z_score < -_STATARB_Z_THRESH:
            conf = min(80.0, _CONF_STATARB + (abs(z_score) - _STATARB_Z_THRESH) * 5.0)
            return {"idea": "BTC_ETH_STAT_ARB", "direction": 1,
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 12: ALTCOIN SEASON ROTATION ────────────────────────────────

    def _detect_altcoin_rotation(self, symbol: str,
                                  main_direction: int) -> dict | None:
        """
        BTC Dominance Macro Rotation Signal.

        BTC.D < 54%: capital rotating from BTC into altcoins (alt season).
          → Bias LONG on altcoins; their beta is amplified vs BTC.
        BTC.D > 58%: capital flowing back to BTC (BTC season).
          → Bias SHORT on altcoins (they underperform in BTC season).

        Doesn't fire on BTCUSDT (that's the cause, not the effect).
        Strengthens the main_direction if aligned, generates a contrarian
        signal if misaligned.
        """
        if symbol == "BTCUSDT":
            return None

        # Fetch BTC dominance from the latest onchain snapshot
        btc_dom = None
        try:
            import sqlite3, json as _json
            con = sqlite3.connect("storage/trading_bot.db")
            cur = con.cursor()
            cur.execute(
                "SELECT details FROM sentiment_snapshots "
                "WHERE source='onchain' ORDER BY timestamp DESC LIMIT 1"
            )
            row = cur.fetchone()
            con.close()
            if row:
                d = _json.loads(row[0])
                btc_dom = float(d.get("btc_dominance", 0) or 0)
        except Exception:
            return None

        if btc_dom is None or btc_dom <= 0:
            return None

        if btc_dom < _BTCDOM_ALT_SEASON:
            # Alt season: LONG altcoins
            depth = (_BTCDOM_ALT_SEASON - btc_dom) / _BTCDOM_ALT_SEASON
            conf  = min(76.0, _CONF_ALTROT + depth * 30.0)
            return {"idea": "ALTCOIN_SEASON_ROTATION", "direction": 1,
                    "confidence": round(conf, 1)}

        if btc_dom > _BTCDOM_BTC_SEASON:
            # BTC season: altcoins underperform → SHORT
            depth = (btc_dom - _BTCDOM_BTC_SEASON) / _BTCDOM_BTC_SEASON
            conf  = min(76.0, _CONF_ALTROT + depth * 30.0)
            return {"idea": "ALTCOIN_SEASON_ROTATION", "direction": -1,
                    "confidence": round(conf, 1)}

        return None

    # ════════════════════════════════════════════════════════════════════
    # BATCH 2 — TYPED-EXPLORATION IDEAS
    # ════════════════════════════════════════════════════════════════════

    # ── IDEA 13: CASCADE AFTERMATH ───────────────────────────────────────

    def _detect_cascade_aftermath(self, symbol: str,
                                   df: pd.DataFrame) -> dict | None:
        """
        Post-Cascade Snap-Back via cascade detector history.

        Queries the liquidation cascade detector for recent cascade events
        on this symbol.  When a cascade was detected within the last
        _CASCADE_COOL_BARS bars AND the current bar is now calm, enter
        reversal.  This is distinct from LIQUIDATION_CASCADE_RIDE which
        uses raw OHLCV bars — this uses the cascade detector's own
        composite score to confirm the cascade was genuine.

        Professional edge: whales wait for the cascade to exhaust and then
        enter at the snap-back.  Cascade detection gives higher-quality
        confirmation than simple bar-range analysis.
        """
        try:
            from analysis.liquidation_cascade import get_cascade_detector
            detector   = get_cascade_detector()
            recent_cas = detector.get_recent_cascades(symbol, n=5)
        except Exception:
            return None

        if not recent_cas:
            return None

        # Find most recent detected cascade
        import time as _time
        now_ts = _time.time()
        bar_seconds = 15 * 60   # 15-minute bars

        for cas in recent_cas:
            if not cas.get("is_cascade", False):
                continue
            # Timestamp of cascade
            cas_ts = cas.get("timestamp_epoch", 0)
            if not cas_ts:
                continue
            age_bars = (now_ts - cas_ts) / bar_seconds
            if age_bars > _CASCADE_COOL_BARS:
                continue   # too old

            # Cascade happened recently. Is current bar calm?
            close = df["close"].values
            if "atr_14" in df.columns:
                atr = float(df["atr_14"].values[-1] or 0)
            else:
                atr = float(np.std(np.diff(close[-20:])) * np.sqrt(2)) if len(close) >= 20 else 0
            if atr <= 0:
                continue

            cur_range = (float(df["high"].values[-1]) - float(df["low"].values[-1]))
            if cur_range / atr >= 1.5:
                continue   # still cascading

            # Determine cascade direction from the event
            cas_direction = cas.get("direction", 0)
            if cas_direction == 0:
                continue

            conf = min(80.0, _CONF_AFTERMATH + (1.0 - min(age_bars / _CASCADE_COOL_BARS, 1.0)) * 12.0)
            return {"idea": "CASCADE_AFTERMATH",
                    "direction": -int(cas_direction),   # reversal
                    "confidence": round(conf, 1)}

        return None

    # ── IDEA 14: ANTI-SIGNAL ─────────────────────────────────────────────

    def _detect_anti_signal(self, main_direction: int,
                             agg_confidence: float) -> dict | None:
        """
        Opposite-Direction Signal Quality Test (Type C).

        Opens a tiny exploration in the OPPOSITE direction of what the
        main ML+strategy signal says.  If anti-signal explorations
        consistently profit → the original signal has no genuine directional
        edge and is responding to noise.  If they consistently lose → the
        signal is genuine.

        Only fires when:
          - A main signal exists (direction != 0)
          - Confidence is above the minimum (signal was meaningful)
          - At 20% probability (1 in 5 explorations becomes anti-signal)

        The size reduction for ANTI_SIGNAL is enforced in paper_trader
        (size_mult = 0.2) via the experiment_idea tag.

        This is the cleanest possible signal quality test. Most quant funds
        run a version of this routinely on all their signals.
        """
        import random
        if main_direction == 0:
            return None
        if agg_confidence < _ANTI_MIN_CONF:
            return None
        if random.random() >= 0.20:   # 20% of exploration slots
            return None

        return {"idea": "ANTI_SIGNAL",
                "direction": -main_direction,
                "confidence": round(_CONF_ANTI, 1)}

    # ── IDEA 15: UNCERTAINTY EXPLORER ───────────────────────────────────

    def _detect_uncertainty_explorer(self, main_direction: int,
                                      agg_confidence: float) -> dict | None:
        """
        High-Model-Disagreement Exploration (Type A: Uncertainty Explorer).

        When the ensemble models barely agree (confidence 48–62%), the signal
        is in the highest-uncertainty zone — the bot doesn't know what's
        happening.  An exploration here is maximally informative: it resolves
        uncertainty directly.

        After 50 uncertainty explorations we know which signals are reliably
        uncertain vs reliably consistent.  This trains the calibration system
        to distinguish noise from genuine low-confidence signals.

        Direction: follows main signal (we're testing WHAT happens in
        uncertainty, not reversing it).
        """
        if main_direction == 0:
            return None
        if not (_UNCERT_LOW <= agg_confidence <= _UNCERT_HIGH):
            return None

        # Scale confidence: the "ideal" uncertainty is 55% (max disagreement)
        # Reward the most uncertain signals
        dist_from_55 = abs(agg_confidence - 55.0)
        conf = max(50.0, _CONF_UNCERT + (7.5 - dist_from_55) * 1.5)

        return {"idea": "UNCERTAINTY_EXPLORER",
                "direction": main_direction,
                "confidence": round(conf, 1)}

    # ── IDEA 16: REGIME GAP EXPLORER ────────────────────────────────────

    def _detect_regime_gap(self, current_regime: str,
                            main_direction: int) -> dict | None:
        """
        Active Learning — Fill Data-Thin Regimes (Type D).

        Checks how many closed trades exist for the current regime in the DB.
        If fewer than 30, the regime-specialist models are data-starved for
        this state.  Exploring here is 3–4× more informationally valuable
        than exploring in an already well-understood regime.

        Fires in the same direction as the main signal — we want to collect
        training data for this specific regime+direction combination.

        This implements active learning: concentrating the exploration budget
        exactly where the models need data most.
        """
        if main_direction == 0 or not current_regime or current_regime == "unknown":
            return None

        trades_in_regime = 0
        try:
            import sqlite3
            con = sqlite3.connect("storage/trading_bot.db")
            cur = con.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM trades WHERE status='closed' AND regime=?",
                (current_regime,)
            )
            trades_in_regime = int(cur.fetchone()[0] or 0)
            con.close()
        except Exception:
            return None

        if trades_in_regime >= _REGIME_GAP_THRESHOLD:
            return None   # regime is well-covered, no gap

        gap_depth = max(0.0, 1.0 - trades_in_regime / _REGIME_GAP_THRESHOLD)
        conf = min(74.0, _CONF_REGIME + gap_depth * 14.0)

        return {"idea": "REGIME_GAP_EXPLORER",
                "direction": main_direction,
                "confidence": round(conf, 1)}

    # ── IDEA 17: CARRY EXPERIMENT ────────────────────────────────────────

    def _detect_carry_experiment(self, extras: dict,
                                  main_direction: int) -> dict | None:
        """
        Pure Funding-Rate Harvest (Type 3: Carry Experiment).

        When |funding_rate| > 0.05% per 8h, enter AGAINST the crowded side
        to collect funding payments for 3 funding periods (24 hours).
        No directional view — purely passive income on house money.

        This is DISTINCT from FUNDING_EXTREME_REVERSAL which is a directional
        contrarian trade.  CARRY_EXPERIMENT is a passive income experiment:
        we hold the position through 3 funding settlements regardless of
        price, then close.

        After 50 carry trades the bot will know:
          - Does funding income reliably offset directional risk?
          - What is the P&L distribution of pure carry positions?
          - Which symbols have the most reliable funding carry?

        The 3-period hold is enforced via the max_hold_bars ~= 24 in the
        exploration trade setup.
        """
        funding = float(extras.get("funding_rate", 0) or 0)

        if abs(funding) < _CARRY_TRIGGER:
            return None

        # Enter AGAINST the funding direction (collect from the crowded side)
        if funding > 0:
            carry_direction = -1   # positive funding: longs pay, we go SHORT to receive
        else:
            carry_direction = 1    # negative funding: shorts pay, we go LONG to receive

        excess = (abs(funding) - _CARRY_TRIGGER) / _CARRY_TRIGGER
        conf   = min(76.0, _CONF_CARRY + excess * 10.0)

        return {"idea": "CARRY_EXPERIMENT",
                "direction": carry_direction,
                "confidence": round(conf, 1)}

    # ── IDEA 18: RECOVERY ARC ────────────────────────────────────────────

    def _detect_recovery_arc(self, df: pd.DataFrame,
                              main_direction: int) -> dict | None:
        """
        Mean-Reversion Test After Extreme Move (Type 7: Recovery Arc).

        When price has moved > 5% in the last 5 bars (an extreme directional
        move), enter OPPOSITE direction with no SL to test whether / when the
        market mean-reverts.

        This intentionally enters in the WRONG direction to build a dataset
        of mean-reversion speed and depth after extreme moves.  The bot
        currently lacks this data for BounceBack and RecoveryPredictor.

        After 50 recovery arcs we'll have the empirical answer to:
          - How far does price typically pull back after a 5%+ move?
          - How many bars does the recovery take?
          - Which symbols have the fastest/strongest mean reversion?
        """
        if len(df) < 8:
            return None

        close = df["close"].values
        high  = df["high"].values
        low   = df["low"].values

        # Compute the total price range over the last 5 bars (not just open-close)
        hi5   = float(np.max(high[-6:-1]))
        lo5   = float(np.min(low[-6:-1]))
        mid5  = (hi5 + lo5) / 2.0
        move  = (hi5 - lo5) / (mid5 + 1e-10)

        if move < _RECOVERY_MOVE_PCT:
            return None  # not a strong enough move

        # Direction of the move: did price end up in upper or lower half?
        cur_close = float(close[-1])
        if cur_close > mid5:
            move_direction = 1    # price moved UP → recover by going SHORT
        else:
            move_direction = -1   # price moved DOWN → recover by going LONG

        recovery_direction = -move_direction
        excess = max(0.0, move - _RECOVERY_MOVE_PCT) / _RECOVERY_MOVE_PCT
        conf   = min(76.0, _CONF_RECOVERY + excess * 8.0)

        return {"idea": "RECOVERY_ARC",
                "direction": recovery_direction,
                "confidence": round(conf, 1)}

    # ── IDEA 19: DREAMER GUIDED ──────────────────────────────────────────

    def _detect_dreamer_guided(self, df: pd.DataFrame,
                                extras: dict,
                                main_direction: int) -> dict | None:
        """
        World-Model Uncertainty Exploration (Type G: Dreamer-Guided).

        Queries the DreamerV3 world model for its confidence on the current
        market state.  Low confidence from Dreamer means the world model is
        uncertain — this is the state where exploration is most valuable
        because the model needs experience data.

        When Dreamer confidence < 0.45 (uncertain about the current state),
        open an exploration in the main signal direction.  This preferentially
        explores in market states where the Dreamer model is weakest, directly
        building the training data it needs most.

        Falls back gracefully if Dreamer is untrained or unavailable.
        """
        if main_direction == 0:
            return None

        try:
            from ml.models.world_model import get_dreamer_trainer
            trainer = get_dreamer_trainer()
            status  = trainer.get_status()

            if not status.get("is_trained", False):
                return None   # not trained, can't measure uncertainty

            if status.get("replay_buffer_size", 0) < 32:
                return None   # not enough data yet

            # Build a rough trade state from current bar
            close = df["close"].values
            rsi_val = float(df["rsi_14"].values[-1]) if "rsi_14" in df.columns else 50.0
            atr_pct = 0.02
            if "atr_14" in df.columns and close[-1] > 0:
                atr_pct = float(df["atr_14"].values[-1]) / float(close[-1])

            trade_state = {
                "pnl_pct":       0.0,
                "mfe_pct":       0.0,
                "mae_pct":       0.0,
                "bars_held":     0,
                "atr_pct":       float(np.clip(atr_pct, 0.001, 0.1)),
                "volume_ratio":  1.0,
                "rsi":           rsi_val,
                "regime_encoded": 0.0,
            }
            pred = trainer.predict(trade_state)
            confidence = float(pred.get("confidence", 1.0))

            if confidence >= _DREAMER_CONF_THRESH:
                return None  # Dreamer is confident — explore elsewhere

            depth = max(0.0, _DREAMER_CONF_THRESH - confidence) / _DREAMER_CONF_THRESH
            conf  = min(74.0, _CONF_DREAMER + depth * 14.0)

            return {"idea": "DREAMER_GUIDED",
                    "direction": main_direction,
                    "confidence": round(conf, 1)}

        except Exception:
            return None


# ── Module singleton ──────────────────────────────────────────────────────────

_engine: ExperimentalStrategyEngine | None = None
import threading as _threading
_engine_lock = _threading.Lock()


def get_experimental_engine() -> ExperimentalStrategyEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = ExperimentalStrategyEngine()
    return _engine
