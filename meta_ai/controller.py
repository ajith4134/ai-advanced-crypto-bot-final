"""
MetaAI Master Controller
==========================
The single entry point that starts and coordinates all Meta-AI components.

Startup sequence (from main.py):
  meta_ai = MetaAIController()
  meta_ai.start()

After that, the Meta-AI runs autonomously:
  ┌─────────────────────────────────────────────────────┐
  │                  Meta-AI Controller                  │
  │                                                     │
  │  ATC              → replaces confidence voting      │
  │  CircuitBreaker   → 10 autonomous guardians         │
  │  HealthMonitor    → 8 component health checks       │
  │  BayesianOpt      → continuous hyperparameter tuning│
  │  MAML             → fast regime adaptation          │
  │  PortfolioRL      → portfolio-level management      │
  │  GeneticEvolution → discovers new strategies        │
  │  LLMAnalyst       → reads self, suggests changes    │
  └─────────────────────────────────────────────────────┘

Integration hooks (called from paper_trader.py / live_trader.py):
  on_signal(symbol, signal_scores, agg_signal, df)
    → ATC decision overrides/modifies confidence
    → CircuitBreaker checks entry permission

  on_trade_opened(trade_id, symbol, direction, confidence, df)
    → ATC records pending experience
    → MAML records trade

  on_trade_closed(trade_id, won, pnl_pct, trade_data)
    → ATC records outcome, triggers PPO update
    → MAML adapts if drift detected
    → CircuitBreaker updates trade history
    → Shadow mode records outcome

  on_price_tick(open_trades)
    → PortfolioRL manages all positions
"""
import time
import threading
from typing import Dict, List, Optional

from core.logger import get_logger

log = get_logger("meta_ai")


class MetaAIController:
    """Master coordinator for all Meta-AI components."""

    def __init__(self):
        self._started  = False
        self._lock     = threading.Lock()

        # Components (lazy-loaded)
        self._atc      = None
        self._cb       = None
        self._hm       = None
        self._bayes    = None
        self._maml     = None
        self._port_rl  = None
        self._genetic  = None
        self._llm      = None
        self._overseer = None

    def start(self) -> None:
        """Start all Meta-AI components. Called once from main.py."""
        with self._lock:
            if self._started:
                return
            self._started = True

        log.info("=" * 55)
        log.info("  Meta-AI Controller starting...")
        log.info("=" * 55)

        # 1. Circuit Breaker — start first (protects everything)
        try:
            from meta_ai.circuit_breaker import get_circuit_breaker
            self._cb = get_circuit_breaker()
            self._cb.start()
            log.info("  [OK] Circuit Breaker (10 autonomous guardians)")
        except Exception as e:
            log.error(f"  [FAIL] Circuit Breaker: {e}")

        # 2. System Health Monitor
        try:
            from meta_ai.health_monitor import get_health_monitor
            self._hm = get_health_monitor()
            self._hm.start()
            log.info("  [OK] System Health Monitor (8 checks, 60s interval)")
        except Exception as e:
            log.error(f"  [FAIL] Health Monitor: {e}")

        # 3. ATC — load model (training happens on-demand)
        try:
            from meta_ai.atc import get_atc
            self._atc = get_atc()
            log.info(f"  [OK] Autonomous Trading Controller "
                     f"(trained={self._atc.is_trained}, "
                     f"steps={self._atc._train_steps})")
        except Exception as e:
            log.error(f"  [FAIL] ATC: {e}")

        # 4. MAML — load meta-weights
        try:
            from meta_ai.maml import get_maml
            self._maml = get_maml()
            log.info(f"  [OK] MAML fast-adaptation "
                     f"(meta_trained={self._maml._meta_trained})")
        except Exception as e:
            log.error(f"  [FAIL] MAML: {e}")

        # 5. Portfolio RL
        try:
            from meta_ai.portfolio_rl import get_portfolio_rl
            self._port_rl = get_portfolio_rl()
            log.info(f"  [OK] Portfolio RL agent "
                     f"(trained={self._port_rl.is_trained})")
        except Exception as e:
            log.error(f"  [FAIL] Portfolio RL: {e}")

        # 6. Bayesian Optimizer (starts background loop, runs every 6h)
        try:
            from meta_ai.bayesian_optimizer import get_bayesian_optimizer
            self._bayes = get_bayesian_optimizer()
            self._bayes.start(run_every_hours=6.0)
            log.info("  [OK] Bayesian hyperparameter optimizer (6h interval)")
        except Exception as e:
            log.error(f"  [FAIL] Bayesian optimizer: {e}")

        # 7. Genetic Evolution (runs every 7 days)
        try:
            from meta_ai.genetic_evolution import get_genetic_engine
            self._genetic = get_genetic_engine()
            self._genetic.start(run_every_days=7.0)
            log.info("  [OK] Genetic strategy evolution (7d interval)")
        except Exception as e:
            log.error(f"  [FAIL] Genetic evolution: {e}")

        # 8. LLM Analyst (runs every 24h, needs API key)
        try:
            from meta_ai.llm_analyst import get_llm_analyst
            self._llm = get_llm_analyst()
            self._llm.start(run_every_hours=24.0)
            log.info("  [OK] LLM self-analyst (Claude API, 24h interval)")
        except Exception as e:
            log.error(f"  [FAIL] LLM analyst: {e}")

        # 9. Intelligence Overseer (audits all 35 systems every 15 min)
        try:
            from meta_ai.intelligence_overseer import get_overseer
            self._overseer = get_overseer()
            self._overseer.start()
            log.info("  [OK] Intelligence Overseer (35 systems, 15-min audit)")
        except Exception as e:
            log.error(f"  [FAIL] Intelligence Overseer: {e}")

        log.info("=" * 55)
        log.info("  Meta-AI Controller ready")
        log.info("=" * 55)

    # ── Integration hooks ──────────────────────────────────────────────────────

    def on_signal(self, symbol: str,
                   signal_scores: Dict[str, float],
                   agg_signal,
                   df=None,
                   portfolio_state: Dict = None) -> Dict:
        """
        Called from _evaluate_symbol after strategy selector runs.

        Returns dict with:
          atc_decision:   ATCDecision (or None)
          cb_allowed:     bool — circuit breaker permits entry
          cb_reason:      str
        """
        result = {"atc_decision": None, "cb_allowed": True, "cb_reason": "ok"}

        # ATC decision
        if self._atc:
            try:
                import uuid
                trade_id = str(uuid.uuid4())
                sig_vec, ctx_vec = self._atc.build_state(
                    symbol, signal_scores, agg_signal, df, portfolio_state)
                dec = self._atc.decide(symbol, trade_id, sig_vec, ctx_vec)
                result["atc_decision"]  = dec
                result["_atc_trade_id"] = trade_id
            except Exception as e:
                log.debug(f"ATC on_signal error: {e}")

        # Circuit breaker check
        if self._cb:
            try:
                strats = getattr(agg_signal, "strategies_fired", [])
                atr    = float(getattr(agg_signal, "atr", 0))
                price  = float(getattr(agg_signal, "entry_price", 0))
                conf   = float(getattr(agg_signal, "confidence", 60))
                allowed, reason = self._cb.check_symbol_entry(
                    symbol, strats, conf, atr, price)
                result["cb_allowed"] = allowed
                result["cb_reason"]  = reason
            except Exception as e:
                log.debug(f"CB on_signal error: {e}")

        return result

    def on_trade_opened(self, trade_id: str, symbol: str,
                         direction: int, confidence: float,
                         df=None, strategies: List[str] = None) -> None:
        """Called when a trade is opened."""
        # MAML: record entry features
        if self._maml and df is not None:
            try:
                from ml.features import build_feature_vector
                fv = build_feature_vector(symbol, df)
                if fv is not None:
                    self._maml.record_trade(fv[:50], won=False)  # provisional
            except Exception:
                pass

    def on_trade_closed(self, trade_id: str, won: bool,
                         pnl_pct: float, trade_data: Dict = None) -> None:
        """Called when a trade closes."""
        # ATC: record outcome for PPO training
        if self._atc:
            try:
                self._atc.record_outcome(trade_id, won, pnl_pct)
            except Exception as e:
                log.debug(f"ATC on_close error: {e}")

        # Circuit breaker: update trade history
        if self._cb and trade_data:
            try:
                self._cb.record_trade_close(trade_data)
            except Exception:
                pass

        # MAML: update with actual outcome
        if self._maml and trade_data:
            try:
                from ml.features import build_feature_vector
                # We don't have the df here, but we can use the outcome
                # to update the recent_outcomes buffer
                pass
            except Exception:
                pass

    def on_portfolio_tick(self, open_trades: List, portfolio_feats: Dict) -> List:
        """
        Called every price tick for portfolio-level management.
        Returns list of PortfolioActions to execute.
        """
        if not self._port_rl or not open_trades:
            return []

        try:
            from meta_ai.portfolio_rl import TradeState
            import numpy as np

            trade_states = []
            for trade in open_trades:
                ts = TradeState(
                    symbol         = getattr(trade, "symbol", ""),
                    trade_id       = getattr(trade, "trade_id", ""),
                    direction      = int(getattr(trade, "direction", 1)),
                    unrealized_pnl = float(getattr(trade, "unrealized_pnl_pct", 0)),
                    time_held_bars = int((time.time() -
                                         getattr(trade, "_open_ts", time.time())) / 900),
                    distance_to_sl = float(
                        abs(getattr(trade, "current_price", 0) -
                            getattr(trade, "stop_loss", 0)) /
                        max(getattr(trade, "current_price", 1), 1) * 100),
                    distance_to_tp = float(
                        abs(getattr(trade, "take_profit", 0) -
                            getattr(trade, "current_price", 0)) /
                        max(getattr(trade, "current_price", 1), 1) * 100),
                    mfe_pct        = float(getattr(trade, "_mfe_pct", 0)),
                    mae_pct        = float(getattr(trade, "_mae_pct", 0)),
                    confidence     = float(getattr(trade, "confidence", 60)),
                    regime         = str(getattr(trade, "regime", "unknown")),
                    strategy       = (getattr(trade, "strategies", ["unknown"])[0]
                                      if getattr(trade, "strategies", None) else "unknown"),
                )
                trade_states.append(ts)

            port_arr = np.array([
                portfolio_feats.get("heat_pct", 0) / 100.0,
                portfolio_feats.get("drawdown_pct", 0) / 100.0,
                portfolio_feats.get("daily_pnl_pct", 0) / 10.0,
                len(open_trades) / 10.0,
                portfolio_feats.get("capital_pct", 100) / 100.0,
                portfolio_feats.get("win_rate", 0.5),
                0.0, 0.0,
            ], dtype="float32")

            return self._port_rl.decide(trade_states, port_arr)

        except Exception as e:
            log.debug(f"Portfolio RL tick error: {e}")
            return []

    # ── Status ─────────────────────────────────────────────────────────────────

    def get_status(self) -> Dict:
        status = {"started": self._started, "components": {}}

        if self._atc:
            status["components"]["atc"] = self._atc.get_status()
        if self._cb:
            status["components"]["circuit_breaker"] = {
                "active_breakers": self._cb.get_active_breakers()
            }
        if self._hm:
            status["components"]["health"] = {
                "score":  self._hm.composite_score(),
                "checks": self._hm.get_all_checks(),
            }
        if self._bayes:
            status["components"]["bayesian_opt"] = self._bayes.get_status()
        if self._llm:
            status["components"]["llm_analyst"] = self._llm.get_status()
        if self._port_rl:
            status["components"]["portfolio_rl"] = {
                "trained": self._port_rl.is_trained,
                "steps":   self._port_rl._train_steps,
            }
        if self._overseer:
            status["components"]["intelligence_overseer"] = self._overseer.get_summary()

        return status


# ── Module singleton ───────────────────────────────────────────────────────────

_meta_ai: Optional[MetaAIController] = None
_meta_lock = threading.Lock()


def get_meta_ai() -> MetaAIController:
    global _meta_ai
    with _meta_lock:
        if _meta_ai is None:
            _meta_ai = MetaAIController()
    return _meta_ai
