"""
Symbol Multi-Armed Bandit

Uses Thompson Sampling with Beta distributions to learn which symbols
produce profitable trades and steer the scanner toward them.

Each symbol gets a Beta(alpha, beta) distribution where:
  alpha = wins + 1   (prior: 1 win already seen — optimistic start)
  beta  = losses + 1 (prior: 1 loss already seen — fair start)

On each call to sample_score():
  - Draw a random sample from Beta(alpha, beta)
  - This naturally balances explore/exploit:
      * Symbol with 2 wins, 0 losses → Beta(3,1) → samples ~0.75 but has wide variance
      * Symbol with 50 wins, 20 losses → Beta(51,21) → samples ~0.71 with narrow variance
      * New symbol with no history → Beta(1,1) = Uniform → equally likely anywhere 0-1
  - The bandit naturally gives uncertain symbols a chance (exploration)
    while reliably rewarding proven symbols (exploitation)

get_mean_score() returns the posterior mean (alpha / (alpha + beta)) — used for
logging and dashboard display without the random exploration component.

Direction-aware: tracks LONG and SHORT outcomes separately.
When direction is known (1 or -1), samples from the direction-specific
distribution rather than the pooled one.

Integration:
  - scanner._score_symbol() calls sample_score(symbol) for a bandit bonus
  - paper_trader + live_trader call record_outcome() after every closed trade
  - Persists to storage/symbol_bandit.json on every update

Cold-start: with fewer than 30 total closed trades, the bandit runs in
pure exploration mode (always returns 0.5 — no symbol is preferred).
"""

import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("symbol_bandit")

_STATE_PATH   = Path("storage/symbol_bandit.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_COLD_START   = 30     # below this many total trades, return neutral 0.5
_MAX_HISTORY  = 200    # cap per symbol to prevent overfitting to old regimes
_DECAY_FACTOR = 0.98   # each new trade decays old counts slightly → forgets old regime


class _ArmState:
    """Beta distribution state for one symbol (and optionally one direction)."""

    __slots__ = ("alpha", "beta", "last_updated")

    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self.alpha        = alpha
        self.beta         = beta
        self.last_updated = time.time()

    def update(self, won: bool) -> None:
        # Soft decay: slightly discount old evidence before adding new
        self.alpha = self.alpha * _DECAY_FACTOR + (1.0 if won else 0.0)
        self.beta  = self.beta  * _DECAY_FACTOR + (0.0 if won else 1.0)
        self.last_updated = time.time()

    def sample(self) -> float:
        """Draw one Thompson sample from Beta(alpha, beta)."""
        return float(np.random.beta(max(self.alpha, 0.01), max(self.beta, 0.01)))

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def n_effective(self) -> float:
        """Effective number of samples (sum of alpha+beta minus 2 priors)."""
        return max(0.0, self.alpha + self.beta - 2.0)

    def to_dict(self) -> Dict:
        return {"alpha": self.alpha, "beta": self.beta,
                "last_updated": self.last_updated}

    @classmethod
    def from_dict(cls, d: Dict) -> "_ArmState":
        arm = cls(alpha=d.get("alpha", 1.0), beta=d.get("beta", 1.0))
        arm.last_updated = d.get("last_updated", time.time())
        return arm


class SymbolBandit:
    """Singleton.  Use get_symbol_bandit() to access."""

    def __init__(self):
        self._lock         = threading.Lock()
        self._arms:        Dict[str, _ArmState] = {}   # pooled (both directions)
        self._long_arms:   Dict[str, _ArmState] = {}   # LONG-only
        self._short_arms:  Dict[str, _ArmState] = {}   # SHORT-only
        self._total_trades: int = 0
        self._load_state()
        self._seed_from_db()

    # ── Public API ─────────────────────────────────────────────────────────────

    def sample_score(self, symbol: str, direction: int = 0) -> float:
        """
        Draw a Thompson sample for this symbol.
        Returns float in [0, 1] — higher = historically more profitable.
        Returns 0.5 (neutral) during cold-start (<30 total trades).

        direction: 1=LONG, -1=SHORT, 0=pooled
        """
        with self._lock:
            total = self._total_trades
            if total < _COLD_START:
                return 0.5

            if direction == 1 and symbol in self._long_arms:
                arm = self._long_arms[symbol]
                if arm.n_effective >= 3:
                    return arm.sample()
            elif direction == -1 and symbol in self._short_arms:
                arm = self._short_arms[symbol]
                if arm.n_effective >= 3:
                    return arm.sample()

            arm = self._arms.get(symbol)
            if arm is None:
                return float(np.random.beta(1, 1))   # uniform — unexplored symbol
            return arm.sample()

    def get_mean_score(self, symbol: str, direction: int = 0) -> float:
        """
        Return the posterior mean win-rate estimate (no random sampling).
        Used for logging and deterministic reporting.
        """
        with self._lock:
            if direction == 1 and symbol in self._long_arms:
                arm = self._long_arms[symbol]
                if arm.n_effective >= 3:
                    return arm.mean
            elif direction == -1 and symbol in self._short_arms:
                arm = self._short_arms[symbol]
                if arm.n_effective >= 3:
                    return arm.mean
            arm = self._arms.get(symbol)
            return arm.mean if arm else 0.5

    def record_outcome(self, symbol: str, won: bool,
                       direction: int = 0) -> None:
        """Call after every closed trade. Updates Beta distributions."""
        with self._lock:
            # Pooled arm
            if symbol not in self._arms:
                self._arms[symbol] = _ArmState()
            self._arms[symbol].update(won)

            # Direction-specific arms
            if direction == 1:
                if symbol not in self._long_arms:
                    self._long_arms[symbol] = _ArmState()
                self._long_arms[symbol].update(won)
            elif direction == -1:
                if symbol not in self._short_arms:
                    self._short_arms[symbol] = _ArmState()
                self._short_arms[symbol].update(won)

            self._total_trades += 1

        self._save_async()

    def get_stats(self, top_n: int = 10) -> list:
        """Return top-N symbols ranked by posterior mean win rate."""
        with self._lock:
            stats = [
                {"symbol": sym, "mean_wr": arm.mean,
                 "n_eff": arm.n_effective,
                 "alpha": round(arm.alpha, 2), "beta": round(arm.beta, 2)}
                for sym, arm in self._arms.items()
                if arm.n_effective >= 3
            ]
        stats.sort(key=lambda x: x["mean_wr"], reverse=True)
        return stats[:top_n]

    # ── Internal ───────────────────────────────────────────────────────────────

    def _seed_from_db(self) -> None:
        """Seed Beta distributions from all historical closed trades in DB."""
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(limit=10_000)
        except Exception as _e:
            log.debug(f"[SymbolBandit] DB seed failed: {_e}")
            return

        seeded = 0
        with self._lock:
            for t in trades:
                sym  = t.get("symbol", "")
                won  = float(t.get("pnl_usdt", 0.0) or 0.0) > 0
                dirn = int(t.get("direction", 0) or 0)
                if not sym:
                    continue

                # Only seed if not already populated from saved state
                if sym not in self._arms:
                    self._arms[sym] = _ArmState()
                self._arms[sym].update(won)

                if dirn == 1:
                    if sym not in self._long_arms:
                        self._long_arms[sym] = _ArmState()
                    self._long_arms[sym].update(won)
                elif dirn == -1:
                    if sym not in self._short_arms:
                        self._short_arms[sym] = _ArmState()
                    self._short_arms[sym].update(won)

                self._total_trades += 1
                seeded += 1

        if seeded:
            log.info(f"[SymbolBandit] seeded {seeded} trades from DB — "
                     f"{len(self._arms)} symbols tracked")

    def _save_async(self) -> None:
        threading.Thread(target=self._save_state, daemon=True).start()

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "total_trades": self._total_trades,
                    "saved_at":     time.time(),
                    "arms": {
                        sym: arm.to_dict()
                        for sym, arm in self._arms.items()
                    },
                    "long_arms": {
                        sym: arm.to_dict()
                        for sym, arm in self._long_arms.items()
                    },
                    "short_arms": {
                        sym: arm.to_dict()
                        for sym, arm in self._short_arms.items()
                    },
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(payload, fp, indent=2)
        except Exception as _e:
            log.debug(f"[SymbolBandit] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._total_trades = payload.get("total_trades", 0)
                for sym, d in payload.get("arms", {}).items():
                    self._arms[sym] = _ArmState.from_dict(d)
                for sym, d in payload.get("long_arms", {}).items():
                    self._long_arms[sym] = _ArmState.from_dict(d)
                for sym, d in payload.get("short_arms", {}).items():
                    self._short_arms[sym] = _ArmState.from_dict(d)
            log.info(f"[SymbolBandit] loaded — {len(self._arms)} symbols, "
                     f"{self._total_trades} trades")
        except Exception as _e:
            log.debug(f"[SymbolBandit] load failed: {_e}")


# ── Singleton accessor ─────────────────────────────────────────────────────────

_instance: Optional[SymbolBandit] = None
_inst_lock = threading.Lock()


def get_symbol_bandit() -> SymbolBandit:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = SymbolBandit()
    return _instance
