"""
RegimeView — civilization's reading of the current market regime.

Reads (best-effort) from the bot's intelligence snapshot, and refines the
continuation probability using procedural memory of how the bot performed
historically in the same regime+hour-bucket.
"""
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from core.logger import get_logger
from ai_civilization.data_bus.bot_reader import get_bot_reader
from ai_civilization.memory.procedural   import get_procedural

log = get_logger("civ.world.regime")


@dataclass
class RegimeReading:
    regime:                  str   = "unknown"
    confidence:              float = 0.5
    continuation_prob:       float = 0.5
    recent_transitions:      int   = 0
    samples_in_recent_window: int  = 0


class RegimeView:

    def read(self) -> RegimeReading:
        snap = self._snapshot()
        regime = self._extract_regime(snap)
        regime_conf = self._extract_regime_confidence(snap)

        # Continuation probability — bot's own data informs this, refined by
        # bot's historical hit rate in this regime
        cont_prob = self._continuation_probability(regime)

        # Transition count — count regime changes over recent closed trades
        n_trans, n_recent = self._recent_transitions(window=200)

        return RegimeReading(
            regime=regime,
            confidence=float(np.clip(regime_conf, 0.0, 1.0)),
            continuation_prob=float(np.clip(cont_prob, 0.0, 1.0)),
            recent_transitions=int(n_trans),
            samples_in_recent_window=int(n_recent),
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _snapshot() -> dict:
        try:
            return get_bot_reader().get_intelligence_snapshot() or {}
        except Exception:
            return {}

    @staticmethod
    def _extract_regime(snap: dict) -> str:
        for k in ("regime", "current_regime", "market_regime", "hmm_regime"):
            v = snap.get(k)
            if v:
                return str(v).lower()
        return "unknown"

    @staticmethod
    def _extract_regime_confidence(snap: dict) -> float:
        for k in ("regime_confidence", "hmm_regime_confidence", "regime_prob"):
            v = snap.get(k)
            if v is None:
                continue
            try:
                return float(v)
            except Exception:
                pass
        return 0.5

    @staticmethod
    def _continuation_probability(regime: str) -> float:
        # Aggregate WR across hour-buckets for this regime
        try:
            store = get_procedural()._store
            rows = store.query(
                "SELECT n_trades, win_rate FROM procedural WHERE regime=?",
                (regime,),
            )
            if not rows:
                return 0.5
            total_n = sum(int(r["n_trades"]) for r in rows)
            if total_n <= 0:
                return 0.5
            wr = sum(float(r["win_rate"]) * int(r["n_trades"]) for r in rows) / total_n
            # Continuation prob = base mix of regime stickiness + observed WR
            base = {
                "bull":            0.65,
                "bear":            0.60,
                "ranging":         0.45,
                "high_volatility": 0.35,
            }.get(regime, 0.50)
            return float(0.5 * base + 0.5 * wr)
        except Exception:
            return 0.5

    @staticmethod
    def _recent_transitions(window: int) -> tuple[int, int]:
        try:
            closed = get_bot_reader().get_closed_trades(limit=window)
        except Exception:
            return 0, 0
        if not closed:
            return 0, 0
        regimes = [str(t.get("regime") or t.get("market_regime") or "unknown").lower()
                   for t in closed]
        transitions = sum(1 for a, b in zip(regimes, regimes[1:]) if a != b)
        return transitions, len(regimes)
