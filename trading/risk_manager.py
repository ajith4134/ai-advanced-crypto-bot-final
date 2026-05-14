"""
Risk Manager — enforces all risk rules before and during trades.

Responsibilities:
  1. Position sizing (Kelly Criterion, fixed fractional, volatility-scaled)
  2. Max concurrent trades enforcement
  3. Correlation filter (no overexposure to correlated pairs)
  4. Daily drawdown kill switch
  5. Per-trade max capital cap
  6. Dynamic leverage calculation based on AI confidence + account performance
  7. Stop-loss validation and minimum R:R enforcement
  8. Portfolio heat monitoring (total % of capital at risk)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone, date
from typing import Dict, List, Optional, Tuple
import threading

from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import publish, Events
from database.db_manager import get_open_trades, get_trade_stats, get_strategy_kelly_stats

log = get_logger("risk_manager")


class RiskManager:
    """
    Stateful risk manager. Tracks open positions, daily P&L,
    and enforces all risk rules in real time.
    """

    def __init__(self):
        self._lock                   = threading.Lock()
        self._daily_pnl              = 0.0
        self._daily_pnl_date         = date.today().isoformat()
        self._total_capital          = 0.0
        self._open_positions: Dict[str, Dict] = {}   # trade_id → {symbol, pnl, capital}
        self._symbol_correlation_cache: Dict[str, float] = {}

        # Config
        self._mode                   = cfg.get("bot.mode", "paper")
        self._max_concurrent         = cfg.get("trading.max_concurrent_trades",    5)
        self._min_concurrent         = cfg.get("trading.min_concurrent_trades",    2)
        self._max_daily_loss_pct     = cfg.get("trading.max_daily_loss_pct",       5.0)
        self._max_capital_per_trade  = cfg.get("trading.max_capital_per_trade_pct", 50.0)
        self._max_leverage           = cfg.get("trading.max_leverage",              20)
        # Paper mode: no kill switch — trade until capital = 0 to gather max training data
        self._paper_no_kill_switch   = (self._mode == "paper")
        # Rough vol analyzer for better position sizing
        self._rough_vol_cache: Dict[str, Dict] = {}
        self._rough_vol_ts:    Dict[str, float] = {}
        self._correlation_threshold  = cfg.get("risk_management.correlation_threshold", 0.75)
        self._max_correlated         = cfg.get("risk_management.max_correlated_trades", 3)
        self._min_rr                 = 1.5
        self._kill_switch_active     = False
        self._cached_leverage_max    = self._max_leverage  # cached to avoid checkpoint reads every call
        self._leverage_cache_ts      = 0.0                 # timestamp of last cache refresh

    # ── Public API ─────────────────────────────────────────────────────────────

    def set_capital(self, capital: float) -> None:
        with self._lock:
            self._total_capital = capital
            # Track initial capital separately for heat % calculation
            if not hasattr(self, '_initial_capital') or self._initial_capital <= 0:
                self._initial_capital = capital

    def can_open_trade(self, symbol: str, direction: int,
                        confidence: float) -> Tuple[bool, str]:
        """
        Returns (allowed, reason).
        Called before every trade open.
        """
        with self._lock:
            # Live mode: enforce kill switch strictly
            # Paper mode: skip kill switch — trade until capital hits zero for ML data
            if not self._paper_no_kill_switch:
                if self._kill_switch_active:
                    return False, "Kill switch active — daily loss limit hit"
                if self._is_daily_loss_exceeded():
                    self._activate_kill_switch()
                    return False, f"Daily loss > {self._max_daily_loss_pct}% limit"

            if self._total_capital <= 0:
                return False, "Capital not set"

            # Paper mode: stop only when actual capital runs out
            if self._paper_no_kill_switch and self._total_capital < 5:
                return False, "Capital too low to open new trades"

            # Max concurrent trades
            if len(self._open_positions) >= self._max_concurrent:
                return False, f"Max concurrent trades ({self._max_concurrent}) reached"

            # Paper mode: low confidence threshold — maximize data collection.
            # More trades = more labeled examples = better-trained models for live.
            # Live mode: strict confidence gate — only high-conviction trades.
            if self._paper_no_kill_switch:
                # Paper: accept anything above 45% so diverse signal examples are collected
                effective_min_conf = 45.0
            else:
                below_min = len(self._open_positions) < self._min_concurrent
                effective_min_conf = 55.0 if below_min else 60.0

            if confidence < effective_min_conf:
                return False, f"Confidence {confidence:.1f}% below minimum {effective_min_conf}%"

            # Duplicate symbol check — with pyramid exception for high conviction.
            # Standard: block second position in same symbol.
            # Pyramid: allow up to 2 positions in same symbol when confidence ≥ 85%
            # and the existing position is ALSO in profit direction (adds to a winner).
            # This lets the AI scale into its highest-conviction calls.
            existing_symbols = [p["symbol"] for p in self._open_positions.values()]
            if symbol in existing_symbols:
                symbol_count = sum(1 for p in self._open_positions.values()
                                   if p["symbol"] == symbol)
                if confidence >= 85.0 and symbol_count < 2:
                    pass   # allow pyramid: second position in same symbol
                else:
                    return False, (
                        f"Already have {symbol_count} position(s) in {symbol} "
                        f"(pyramid requires conf ≥ 85%, have {confidence:.1f}%)"
                    )

            # Correlation filter
            correlated = self._count_correlated_positions(symbol)
            if correlated >= self._max_correlated:
                return False, f"Too many correlated positions ({correlated})"

            # Portfolio heat: paper has no limit (always trade for data collection),
            # live caps at 80% to protect real capital.
            if not self._paper_no_kill_switch:
                total_at_risk = sum(p.get("capital", 0) for p in self._open_positions.values())
                heat_pct = (total_at_risk / self._total_capital) * 100 if self._total_capital > 0 else 0
                if heat_pct > 80:
                    return False, f"Portfolio heat too high: {heat_pct:.1f}% capital at risk"

            return True, "OK"

    def calculate_position_size(self, symbol: str, entry_price: float,
                                  stop_loss: float, confidence: float,
                                  atr: float = 0.0,
                                  levy_scale: float = 1.0,
                                  strategy: str = "") -> Dict:
        """
        Self-evolving capital allocation.

        Design principle:
          CAPITAL per trade = total_capital / max_concurrent  (always 100% deployed)
          LEVERAGE          = intelligence decides (Kelly + confidence + performance)

        Capital is always fully deployed across max trade slots.
        Intelligence expresses its conviction through leverage, not by withholding capital.
        As the bot accumulates wins, Kelly increases leverage automatically.
        As losses mount, Kelly reduces leverage automatically.
        Portfolio optimizer gives higher capital to better-conviction symbols.
        """
        with self._lock:
            if self._total_capital <= 0 or entry_price <= 0:
                return {"capital_usdt": 0, "quantity": 0, "leverage": 1, "capital_pct": 0}

            open_count      = len(self._open_positions)
            remaining_slots = max(1, self._max_concurrent - open_count)
            used_capital    = sum(p.get("capital", 0) for p in self._open_positions.values())
            free_capital    = max(0, self._total_capital - used_capital)

            # ── Capital: 100% utilisation — total capital / max concurrent slots ──
            #
            # WHY old formula broke:
            #   free_capital / remaining_slots wastes capital on future slots that
            #   may never fill.  After losses, free_capital → 0 so every new trade
            #   got nearly nothing.
            #
            # NEW formula:
            #   Each slot targets  total_capital / max_concurrent  (equal share).
            #   Confidence redistributes BETWEEN trades — high-conf gets more,
            #   low-conf gets less — but the SUM across all max_concurrent slots
            #   still equals ~100% of total capital.
            #
            #   confidence  scale    example ($1000 capital, 10 max slots → base $100)
            #   45 %        0.85 ×   → $85   (lower conviction)
            #   60 %        0.94 ×   → $94   (moderate)
            #   70 %        1.02 ×   → $102  (neutral, ≈ equal share)
            #   80 %        1.17 ×   → $117  (strong signal)
            #   90 %+       1.50 ×   → $150  (maximum conviction)
            #
            # Cap at free_capital so we never over-commit the liquid cash on hand.

            target_per_slot = self._total_capital / max(1, self._max_concurrent)
            # Aggressive confidence scaling so the AI's conviction drives real
            # differentiation between trades (user feedback: every trade was
            # getting the same notional). 45% → 0.50× | 70% → 1.25× |
            # 90% → 2.00× — 4x range between weakest and strongest signals.
            _conf_clamped   = max(45.0, min(90.0, confidence))
            conf_scale      = 0.50 + (_conf_clamped - 45.0) / 45.0 * 1.50  # 0.50→2.00
            capital_usdt    = target_per_slot * conf_scale

            # Hard cap: never exceed what's actually liquid
            capital_usdt = min(capital_usdt, free_capital)

            # ── Portfolio Optimizer: give higher-conviction symbols more capital ──
            # Scale range: 0.8× (low conviction) to 1.2× (high conviction)
            try:
                import json as _json
                from pathlib import Path as _PPath
                _alloc_file = _PPath("storage/portfolio/latest_allocation.json")
                if _alloc_file.exists():
                    _alloc = _json.loads(_alloc_file.read_text())
                    _weights = _alloc.get("weights", {})
                    _sym_w   = _weights.get(symbol)
                    if _sym_w is not None and len(_weights) > 1:
                        _max_w = max(_weights.values())
                        if _max_w > 0:
                            _port_scale  = 0.80 + 0.40 * (_sym_w / _max_w)
                            capital_usdt *= _port_scale
            except Exception:
                pass

            # ── Genome Bridge: apply evolved max_position_pct soft cap ──────────
            # Reads the best active genome for this strategy and applies a soft
            # cap (30% weight) when the genome has learned a smaller position
            # size is optimal. Never increases capital above base_usdt.
            if strategy:
                try:
                    from ai_civilization.evolution.genome_trade_bridge import (
                        get_risk_genes_for_strategy)
                    capital_usdt = get_risk_genes_for_strategy(
                        strategy, capital_usdt, self._total_capital)
                except Exception:
                    pass

            # ── Ceiling: up to 100% of capital for maximum AI conviction ────────
            # At 90%+ confidence the AI can deploy up to 100% of total capital.
            # At lower confidence the ceiling is (100% / max_concurrent) × 1.5.
            if confidence >= 90.0:
                capital_ceiling = self._total_capital * 1.00   # full deployment allowed
            elif confidence >= 80.0:
                capital_ceiling = self._total_capital * 0.60   # 60% max per trade
            else:
                capital_ceiling = (self._total_capital / max(1, self._max_concurrent)) * 1.50
            capital_usdt = min(capital_usdt, capital_ceiling)

            # Reserve only enough for the entry fee itself (taker_fee × notional)
            # so the last trade can always be opened without running short.
            fee_reserve  = capital_usdt * self._max_leverage * 0.0004  # worst-case entry fee
            capital_usdt = min(capital_usdt, free_capital - fee_reserve)

            if capital_usdt <= 0:
                return {"capital_usdt": 0, "quantity": 0, "leverage": 1, "capital_pct": 0}

            # ── Leverage ──────────────────────────────────────────────────────
            # Paper: consistent moderate leverage — generates training data at
            #        realistic live-trading leverage levels without Kelly restriction.
            # Live:  Kelly-adjusted — self-evolves as wins accumulate.
            if self._paper_no_kill_switch:
                leverage = self._calculate_leverage_paper(confidence)
            else:
                leverage = self._calculate_leverage_intelligent(confidence)

            # Lévy jump-risk: reduce leverage (not capital) when jump risk is high
            if levy_scale != 1.0 and levy_scale < 1.0:
                leverage = max(10, int(leverage * float(levy_scale)))

            # ── Hawkes endogenous market: reduce capital in fragile order books ──
            # When branching ratio > 0.8 the market is self-reinforcing and
            # vulnerable to stop-hunts. Reduce capital by 30% as protection.
            try:
                from analysis.hawkes_order_flow import get_hawkes_features
                from data.market_data import get_ohlcv as _get_ohlcv_hk
                _hk_df = _get_ohlcv_hk(symbol, "15m", limit=60)
                if _hk_df is not None and len(_hk_df) >= 20:
                    _hk = get_hawkes_features(symbol, _hk_df)
                    _branching = float(_hk.get("hawkes_branching", 0.0))
                    if _branching > 0.80:
                        capital_usdt *= 0.70   # 30% reduction in fragile market
                        log.debug(f"[hawkes] {symbol} fragile (branching={_branching:.2f})"
                                  f" → capital ×0.70")
            except Exception:
                pass

            # ── Amihud Illiquidity: scale down position in thin markets ───────────
            # Reads the latest illiquidity_signal computed by market_microstructure.py.
            # illiquidity_signal = 0.0 → liquid, trade normally
            # illiquidity_signal = 1.0 → very illiquid, scale capital to 40% of normal
            # This prevents entering large positions where slippage would dominate P&L.
            try:
                from analysis.market_microstructure import get_microstructure_features
                from data.market_data import get_ohlcv as _get_ohlcv_ms
                _ms_df = _get_ohlcv_ms(symbol, "15m", limit=30)
                if _ms_df is not None and len(_ms_df) >= 20:
                    _ms = get_microstructure_features(symbol, _ms_df)
                    _illiq = float(_ms.get("illiquidity_signal", 0.0))
                    if _illiq > 0.3:
                        # Linear scaling: illiq=0.3 → 0.9x, illiq=1.0 → 0.4x
                        _illiq_scale = 1.0 - (_illiq - 0.3) / 0.7 * 0.6
                        capital_usdt *= max(0.4, _illiq_scale)
                        log.debug(f"[microstructure] {symbol} illiq={_illiq:.2f} "
                                  f"→ capital scaled ×{_illiq_scale:.2f}")
            except Exception:
                pass

            # ── CapitalBrain: learned multiplier from 509-trade history ───────────
            # Adjusts capital based on which confidence/strategy/regime/leverage
            # combinations historically produced the best capital efficiency.
            # Multiplier [0.5, 2.0] — neutral = 1.0 (no change to base formula).
            try:
                from ml.capital_brain import get_capital_brain
                _cb_mult = get_capital_brain().predict(
                    confidence=confidence,
                    strategy=symbol,   # use symbol as proxy until strategy available
                    regime="unknown",
                    leverage=leverage,
                )
                capital_usdt *= _cb_mult
                if _cb_mult != 1.0:
                    log.debug(f"[CapitalBrain] {symbol} mult={_cb_mult:.2f} → "
                              f"capital=${capital_usdt:.1f}")
            except Exception:
                pass

            # ── Kelly Criterion: per-strategy 25% fractional Kelly multiplier ──
            # Only activates when ≥20 closed trades exist for this strategy.
            # Multiplier range: [0.50, 1.50] — never zeros a position.
            # Falls back to 1.0 (no change) when insufficient data.
            if strategy:
                _kelly_mult = self._kelly_multiplier(strategy)
                if _kelly_mult != 1.0:
                    capital_usdt *= _kelly_mult
                    log.debug(f"[Kelly] {symbol} '{strategy}' "
                              f"mult={_kelly_mult:.2f} → ${capital_usdt:.1f}")

            # ── FINAL HARD FLOOR: enforce a viable-trade minimum ──────────────
            # The floor protects against the Hawkes (×0.70) / Amihud (×0.4-0.9)
            # reductions shrinking a position to a few dollars. Set low enough
            # that the confidence scale above (0.5x → 2.0x) still produces real
            # differentiation between low- and high-conviction trades — user
            # explicitly wanted unequal allocation per conviction.
            #
            # Rules:
            #  1. If free_capital < floor → skip trade entirely.
            #  2. capital_usdt is raised to floor only if it would otherwise
            #     fall below it AFTER conviction scaling (rare for confident
            #     trades; only low-conf weak signals will be near it).
            #  3. Never exceed free_capital.
            _final_min = max(50.0, self._total_capital * 0.02)

            if free_capital < _final_min:
                # Not enough liquid cash for minimum trade — skip, don't shrink.
                return {"capital_usdt": 0, "quantity": 0, "leverage": 1, "capital_pct": 0}

            # Enforce minimum — raise if below floor
            capital_usdt = max(capital_usdt, _final_min)
            # Never exceed actual available liquid cash
            capital_usdt = min(capital_usdt, free_capital * 0.95)  # keep 5% buffer

            # Notional = capital × leverage
            notional = capital_usdt * leverage
            from data.binance_client import get_quantity_precision
            try:
                qty_prec = get_quantity_precision(symbol)
            except Exception:
                qty_prec = 3
            quantity = round(notional / entry_price, qty_prec)
            quantity = max(quantity, 10 ** -qty_prec)

            capital_pct = (capital_usdt / self._total_capital) * 100

            return {
                "capital_usdt":   round(capital_usdt, 2),
                "quantity":       quantity,
                "leverage":       leverage,
                "capital_pct":    round(capital_pct, 2),
                "notional":       round(notional, 2),
                "risk_per_trade": round(abs(entry_price - stop_loss) * quantity
                                        if stop_loss > 0 else atr * quantity, 2),
            }

    def _kelly_multiplier(self, strategy: str) -> float:
        """
        Kelly Criterion per strategy: f* = (b*p - q) / b
          b = avg_win_pct / avg_loss_pct  (payoff ratio)
          p = win_rate for this strategy
          q = 1 - p

        Returns 25% fractional Kelly as a position-size MULTIPLIER [0.50, 1.50].
        Activates only when ≥ 20 closed trades exist for this strategy.
        Falls back to 1.0 (no adjustment) when data is insufficient.
        """
        try:
            stats = get_strategy_kelly_stats(strategy)
            if not stats:
                return 1.0   # < 20 trades — no Kelly adjustment yet

            p = stats["win_rate"]
            q = 1.0 - p
            b = stats["avg_win_pct"] / max(stats["avg_loss_pct"], 0.001)

            full_kelly = (b * p - q) / b
            frac_kelly = full_kelly * 0.25   # 25% fractional Kelly as specified

            # Map fractional Kelly fraction to a capital multiplier.
            # frac_kelly < 0  → strategy has negative edge → scale down to 0.50×
            # frac_kelly = 0  → break-even              → neutral 1.0×
            # frac_kelly > 0  → positive edge           → scale up, max 1.50×
            multiplier = 1.0 + frac_kelly   # e.g. Kelly=0.10 → mult=1.10
            return float(max(0.50, min(1.50, multiplier)))
        except Exception:
            return 1.0

    def _calculate_leverage_paper(self, confidence: float) -> int:
        """
        Paper-mode leverage: moderate, consistent levels based on confidence only.
        No Kelly reduction — goal is to generate realistic training data across
        all confidence levels so live models have diverse examples to learn from.
        Mirrors what live trading would use at similar confidence levels.
        """
        import time as _time
        base_max = self._cached_leverage_max
        if _time.time() - self._leverage_cache_ts > 300:
            try:
                from core.checkpoint import load as load_cp
                cp = load_cp()
                if cp.get("leverage", {}).get("unlocked"):
                    self._cached_leverage_max = cp["leverage"].get(
                        "current_max", self._max_leverage)
                self._leverage_cache_ts = _time.time()
            except Exception:
                pass
        base_max = self._cached_leverage_max

        # 20x default across all confidence levels — consistent training data
        lev = min(base_max, 20)

        # TDA crash risk: scale down leverage but never below 10x floor
        try:
            from portfolio.advanced_risk import get_advanced_risk_manager
            _tda_scale = get_advanced_risk_manager().get_tda_leverage_scale()
            lev = max(10, int(lev * _tda_scale))
        except Exception:
            pass
        return lev

    def _calculate_leverage_intelligent(self, confidence: float) -> int:
        """
        Self-evolving leverage decision using Kelly + confidence + win-rate history.

        As the bot accumulates winning trades:
          - Kelly fraction grows → leverage ceiling rises automatically
          - Higher confidence in any single signal → temporarily higher leverage

        As losses mount:
          - Kelly fraction shrinks → leverage ceiling falls automatically
          - Protects capital by reducing notional exposure, not by sitting idle
        """
        import time as _time
        base_max = self._cached_leverage_max
        if _time.time() - self._leverage_cache_ts > 300:
            try:
                from core.checkpoint import load as load_cp
                cp = load_cp()
                unlocked = cp.get("leverage", {}).get("unlocked", False)
                if unlocked:
                    self._cached_leverage_max = cp.get("leverage", {}).get(
                        "current_max", self._max_leverage)
                self._leverage_cache_ts = _time.time()
            except Exception:
                pass
        base_max = self._cached_leverage_max

        # Kelly-based leverage multiplier: ranges 0.25× (losing) to 1.5× (winning)
        kelly_mult = 1.0
        try:
            stats = get_trade_stats(mode="paper")
            if stats["total"] >= 10:
                wr      = stats["win_rate"]
                avg_win = abs(stats.get("avg_win_pct", 0.02))
                avg_loss= abs(stats.get("avg_loss_pct", 0.01)) or 0.01
                b       = avg_win / avg_loss
                kelly_f = max(0.0, (b * wr - (1 - wr)) / b)
                # Map kelly_f [0, 0.25+] → multiplier [0.25, 1.5]
                kelly_mult = 0.25 + (kelly_f / 0.25) * 1.25
                kelly_mult = max(0.25, min(1.5, kelly_mult))
        except Exception:
            pass

        # Confidence-based leverage floor/ceiling
        if confidence >= 90:
            conf_lev = base_max
        elif confidence >= 80:
            conf_lev = min(base_max, 15)
        elif confidence >= 70:
            conf_lev = min(base_max, 12)
        elif confidence >= 60:
            conf_lev = min(base_max, 10)
        else:
            conf_lev = 10

        # Final leverage: confidence ceiling × Kelly multiplier, floor 10x
        leverage = max(10, min(base_max, int(conf_lev * kelly_mult)))
        return leverage

    def _calculate_leverage(self, confidence: float) -> int:
        """
        Dynamic leverage based on:
          - Confidence score
          - Account win rate history
          - Whether AI has unlocked higher leverage
        """
        import time as _time
        base_max = self._max_leverage
        # Refresh leverage cache every 5 minutes max (not every call)
        if _time.time() - self._leverage_cache_ts > 300:
            try:
                from core.checkpoint import load as load_cp
                cp = load_cp()
                unlocked = cp.get("leverage", {}).get("unlocked", False)
                if unlocked:
                    self._cached_leverage_max = cp.get("leverage", {}).get("current_max", self._max_leverage)
                self._leverage_cache_ts = _time.time()
            except Exception:
                pass
        base_max = self._cached_leverage_max

        # 10x floor enforced; scales up with confidence to base_max
        if confidence >= 90:
            return base_max
        elif confidence >= 80:
            return min(base_max, 15)
        elif confidence >= 70:
            return min(base_max, 12)
        else:
            return 10

    def check_leverage_unlock(self, win_rate: float, trade_count: int) -> bool:
        """
        Check if AI has earned the right to use leverage > 20x.
        Criteria:
          - win_rate >= ai_leverage_unlock_winrate
          - trade_count >= ai_leverage_unlock_trades
        Updates checkpoint if conditions met.
        """
        req_wr     = cfg.get("trading.ai_leverage_unlock_winrate", 0.65)
        req_trades = cfg.get("trading.ai_leverage_unlock_trades", 100)

        if win_rate >= req_wr and trade_count >= req_trades:
            try:
                from core.checkpoint import load as load_cp, save as save_cp
                cp = load_cp()
                if not cp["leverage"]["unlocked"]:
                    # Escalate leverage by 5x beyond current max
                    new_max = cp["leverage"]["current_max"] + 5
                    cp["leverage"]["current_max"] = new_max
                    cp["leverage"]["unlocked"]    = True
                    cp["leverage"]["unlock_date"] = datetime.now(timezone.utc).isoformat()
                    save_cp(cp)
                    log.info(f"AI LEVERAGE UNLOCKED → new max: {new_max}x "
                             f"(WR={win_rate:.3f}, trades={trade_count})")
                    publish(Events.LEVERAGE_UPGRADED, {"new_max": new_max,
                                                        "win_rate": win_rate})
                    return True
            except Exception as e:
                log.error(f"Leverage unlock error: {e}")
        return False

    def register_open_trade(self, trade_id: str, symbol: str,
                             capital: float, direction: int) -> None:
        with self._lock:
            self._open_positions[trade_id] = {
                "symbol":    symbol,
                "capital":   capital,
                "direction": direction,
                "opened_at": datetime.now(timezone.utc).isoformat(),
                "pnl":       0.0,
            }

    def update_trade_pnl(self, trade_id: str, pnl: float) -> None:
        with self._lock:
            if trade_id in self._open_positions:
                self._open_positions[trade_id]["pnl"] = pnl

    def deregister_trade(self, trade_id: str, realized_pnl: float) -> None:
        with self._lock:
            if trade_id in self._open_positions:
                del self._open_positions[trade_id]
            self._update_daily_pnl(realized_pnl)

    def _update_daily_pnl(self, pnl: float) -> None:
        today = date.today().isoformat()
        if today != self._daily_pnl_date:
            self._daily_pnl      = 0.0
            self._daily_pnl_date = today
            self._kill_switch_active = False
        self._daily_pnl += pnl

    def _is_daily_loss_exceeded(self) -> bool:
        if self._total_capital <= 0:
            return False
        today = date.today().isoformat()
        if today != self._daily_pnl_date:
            return False
        loss_pct = (abs(min(0, self._daily_pnl)) / self._total_capital) * 100
        return loss_pct >= self._max_daily_loss_pct

    def _activate_kill_switch(self) -> None:
        if not self._kill_switch_active:
            self._kill_switch_active = True
            log.warning("KILL SWITCH ACTIVATED — Max daily loss reached")
            publish(Events.KILL_SWITCH, {
                "daily_pnl":     self._daily_pnl,
                "capital":       self._total_capital,
                "loss_pct":      abs(self._daily_pnl / self._total_capital) * 100,
            })

    def _count_correlated_positions(self, new_symbol: str) -> int:
        """
        Count how many existing positions are likely correlated with new_symbol.
        Uses sector-based grouping as correlation proxy — avoids slow Pearson
        correlation which would require historical data on every call.

        12 sector groups covering 100+ symbols.  Any coin not listed falls into
        its own singleton group (correlation count = 0) so it never gets blocked.
        """
        CORR_GROUPS = [
            # Layer-1 blockchains (highest BTC-beta, move together)
            {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "AVAXUSDT", "DOTUSDT",
             "ATOMUSDT", "NEARUSDT", "APTUSDT", "SUIUSDT", "SEIUSDT", "TONUSDT",
             "ALGOUSDT", "EGLDUSDT", "FTMUSDT", "ONEUSDT", "THETAUSDT", "HBARUSDT"},
            # Layer-2 / Scaling solutions
            {"MATICUSDT", "ARBUSDT", "OPUSDT", "STRKUSDT", "ZKUSDT",
             "IMXUSDT", "METISUSDT", "MANTAUSDT", "SCROLLUSDT", "BLASTUSDT"},
            # DeFi / DEX protocols
            {"UNIUSDT", "AAVEUSDT", "COMPUSDT", "MKRUSDT", "CRVUSDT",
             "SNXUSDT", "SUSHIUSDT", "BALUSDT", "YFIUSDT", "DYDXUSDT",
             "GMXUSDT", "INJUSDT", "JUPUSDT", "RNDRUSDT", "PERPUSDT"},
            # Oracle / Infrastructure / Data
            {"LINKUSDT", "BANDUSDT", "FILUSDT", "ARUSDT", "STORJUSDT",
             "GRTUSDT", "OCEANUSDT", "ANKRUSDT", "APIUSDT", "SFPUSDT"},
            # AI / Machine Learning tokens
            {"FETUSDT", "AGIXUSDT", "WORLDCOINUSDT", "AIUSDT",
             "NMRUSDT", "CTXCUSDT", "PHBUSDT"},
            # Gaming / Metaverse / NFT
            {"AXSUSDT", "SANDUSDT", "MANAUSDT", "GALAUSDT", "ILVUSDT",
             "GMTUSDT", "CFXUSDT", "BEAMUSDT", "RONUSDT", "MAGICUSDT",
             "HIGHUSDT", "PGAUSDT", "PIXELUSDT"},
            # Large-cap legacy alts (own cycle, moderate BTC correlation)
            {"XRPUSDT", "ADAUSDT", "LTCUSDT", "TRXUSDT", "ETCUSDT",
             "BCHUSDT", "XLMUSDT", "VETUSDT", "EOSUSDT", "NEOUSDT",
             "ZECUSDT", "DASHUSDT", "XMRUSDT"},
            # Meme / High-beta / Narrative coins
            {"DOGEUSDT", "SHIBUSDT", "PEPEUSDT", "FLOKIUSDT", "BONKUSDT",
             "WIFUSDT", "BOMEUSDT", "MEMEUSDT", "NFTUSDT", "TURBOUSDT"},
            # Exchange / CeFi tokens
            {"OKBUSDT", "HTUSDT", "KCSUSDT", "GTUSDT", "FTTUSDT",
             "CROUSUSDT", "CELOUSDT"},
            # Cross-chain bridges / Interoperability
            {"RUNEUSDT", "THORUSDT", "RENDERUSDT", "AXLUSDT", "LAYERUSDT",
             "WUSDT", "STGUSDT"},
            # Liquid staking / Restaking
            {"LSDOUSDT", "RPLUSUSDT", "ANKRUSDT", "SSVUSDT", "EIGENUSDT",
             "ETHFIUSDT", "ENAUSDT", "RSETHUSDT"},
            # Privacy coins
            {"XMRUSDT", "ZECUSDT", "SCRTUSDT", "OXENUSDT"},
        ]

        new_group = None
        for grp in CORR_GROUPS:
            if new_symbol in grp:
                new_group = grp
                break

        if new_group is None:
            return 0   # unknown sector — no correlation assumed

        count = 0
        for pos in self._open_positions.values():
            if pos["symbol"] in new_group:
                count += 1
        return count

    def validate_sl_tp(self, entry: float, stop_loss: float,
                         take_profit: float, direction: int) -> Tuple[float, float]:
        """Validate and fix SL/TP to ensure minimum R:R and correct placement."""
        atr_approx = entry * 0.01  # fallback if ATR not available

        # Ensure SL is on correct side
        if direction == 1 and stop_loss >= entry:
            stop_loss = entry * 0.99
        elif direction == -1 and stop_loss <= entry:
            stop_loss = entry * 1.01

        risk   = abs(entry - stop_loss)
        reward = abs(take_profit - entry)

        # Enforce minimum R:R
        if risk > 0 and (reward / risk) < self._min_rr:
            take_profit = entry + direction * risk * self._min_rr

        return stop_loss, take_profit

    def get_status(self) -> Dict:
        with self._lock:
            total_at_risk = sum(p.get("capital", 0) for p in self._open_positions.values())
            # Use initial capital for heat % so it stays meaningful even as free capital shrinks
            ref_capital = getattr(self, '_initial_capital', self._total_capital)
            if ref_capital <= 0:
                ref_capital = max(self._total_capital, 1.0)
            return {
                "open_positions":   len(self._open_positions),
                "total_at_risk":    total_at_risk,
                "heat_pct":         (total_at_risk / ref_capital * 100),
                "daily_pnl":        self._daily_pnl,
                "kill_switch":      self._kill_switch_active,
                "capital":          self._total_capital,
                "free_capital":     max(0, self._total_capital - total_at_risk),
            }
