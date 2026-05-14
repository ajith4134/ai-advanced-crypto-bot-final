"""
Rejection Shadow Tracker

Answers the critical question: "Are our gates actually blocking losing trades,
or are they blocking trades that would have won?"

Every time a gate rejects a trade, this module records the rejection with full
context (symbol, direction, entry price, signal confidence, regime, gate name).
On subsequent price ticks, it simulates what would have happened — tracking
hypothetical MFE and MAE for 20 bars after rejection.

After enough data accumulates, `get_gate_effectiveness()` returns per-gate
statistics:
  - correct_blocks_pct: % of rejections that would have LOST (gate was right)
  - wrong_blocks_pct:   % of rejections that would have WON  (gate was wrong = Type II error)
  - avg_hypothetical_pnl: avg outcome if all rejections had been allowed through

If wrong_blocks_pct consistently exceeds 45% for a gate, the gate is causing
more harm than good and should be softened.

Storage: storage/rejection_shadow.json
Max tracked: 500 active rejections (circular buffer)
Simulate for: 20 bars after rejection
"""

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from core.logger import get_logger

log = get_logger("rejection_tracker")

_STATE_PATH   = Path("storage/rejection_shadow.json")
_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

_MAX_ACTIVE   = 500   # max simultaneously tracked rejections
_SIM_BARS     = 20    # simulate this many bars after rejection
_MIN_SAMPLE   = 3     # minimum completed rejections per gate for stats


@dataclass
class _Rejection:
    """One tracked gate rejection."""
    rejection_id:  str
    gate:          str
    symbol:        str
    direction:     int     # 1 LONG, -1 SHORT
    entry_price:   float
    confidence:    float
    regime:        str
    strategy:      str
    rejected_at:   float   # unix timestamp

    # Simulation state
    bars_simulated: int = 0
    peak_profit:    float = 0.0   # max favorable excursion %
    peak_loss:      float = 0.0   # max adverse excursion %
    final_pnl_pct:  float = 0.0
    completed:      bool  = False
    would_have_won: Optional[bool] = None


class RejectionTracker:
    """Singleton. Use get_rejection_tracker()."""

    def __init__(self):
        self._lock      = threading.Lock()
        self._active:   Dict[str, _Rejection] = {}   # rejection_id → rejection
        self._completed: deque = deque(maxlen=2000)  # finished rejections (all gates)
        self._seq       = 0
        self._load_state()

    # ── Public API ─────────────────────────────────────────────────────────────

    def record_rejection(self, gate: str, symbol: str, direction: int,
                         entry_price: float, confidence: float = 60.0,
                         regime: str = "unknown", strategy: str = "") -> str:
        """
        Record that a gate blocked a trade.  Returns a rejection_id.
        Call this immediately after the gate blocks the trade.
        """
        with self._lock:
            self._seq += 1
            rid = f"{gate}_{self._seq}_{int(time.time())}"
            rej = _Rejection(
                rejection_id = rid,
                gate         = gate,
                symbol       = symbol,
                direction    = direction,
                entry_price  = entry_price,
                confidence   = confidence,
                regime       = regime,
                strategy     = strategy,
                rejected_at  = time.time(),
            )
            # Evict oldest if at capacity
            if len(self._active) >= _MAX_ACTIVE:
                oldest_id = min(self._active, key=lambda k: self._active[k].rejected_at)
                evicted = self._active.pop(oldest_id)
                evicted.completed = True
                evicted.would_have_won = None  # unknown (evicted)
                self._completed.append(self._to_dict(evicted))

            self._active[rid] = rej
        return rid

    def on_price_update(self, symbol: str, current_price: float) -> None:
        """
        Call on every price tick/bar for a symbol.
        Advances simulation for all active rejections on this symbol.
        """
        with self._lock:
            to_complete = []
            for rid, rej in self._active.items():
                if rej.symbol != symbol or rej.completed:
                    continue
                # Simulate P&L from hypothetical entry at rejection price
                ret = ((current_price - rej.entry_price)
                       / rej.entry_price * rej.direction)
                rej.bars_simulated += 1
                if ret > rej.peak_profit:
                    rej.peak_profit = ret
                if ret < -rej.peak_loss:
                    rej.peak_loss = abs(ret)
                if rej.bars_simulated >= _SIM_BARS:
                    rej.final_pnl_pct   = ret * 100
                    rej.completed       = True
                    # "Would have won" = final P&L positive
                    # Use a small fee buffer (0.08% round-trip)
                    rej.would_have_won  = rej.final_pnl_pct > 0.08
                    to_complete.append(rid)

            for rid in to_complete:
                rej = self._active.pop(rid)
                self._completed.append(self._to_dict(rej))

        if to_complete:
            self._save_async()

    def get_gate_effectiveness(self) -> Dict[str, Dict]:
        """
        Return per-gate statistics on how accurately each gate blocks losing trades.

        For each gate:
          n_completed      — total completed simulations for this gate
          correct_blocks   — gate blocked a trade that would have LOST (good)
          wrong_blocks     — gate blocked a trade that would have WON  (bad = Type II error)
          correct_pct      — correct_blocks / n_completed * 100
          wrong_pct        — wrong_blocks   / n_completed * 100
          avg_pnl_if_allowed — mean final P&L % if all these had been allowed through
          verdict          — "effective" | "neutral" | "harmful"
        """
        with self._lock:
            completed = list(self._completed)

        stats: Dict[str, Dict] = {}
        for rec in completed:
            gate = rec.get("gate", "unknown")
            won  = rec.get("would_have_won")
            pnl  = rec.get("final_pnl_pct", 0.0)
            if won is None:
                continue
            s = stats.setdefault(gate, {"n": 0, "correct": 0, "wrong": 0, "pnls": []})
            s["n"] += 1
            if won:
                s["wrong"] += 1    # gate blocked a winner → Type II error
            else:
                s["correct"] += 1  # gate blocked a loser  → correct
            s["pnls"].append(pnl)

        result = {}
        for gate, s in stats.items():
            n = s["n"]
            if n < _MIN_SAMPLE:
                continue
            correct_pct = s["correct"] / n * 100
            wrong_pct   = s["wrong"]   / n * 100
            avg_pnl     = float(np.mean(s["pnls"]))
            # Verdict: if gate is blocking >45% winners → harmful
            if wrong_pct > 55:
                verdict = "harmful"
            elif wrong_pct > 40:
                verdict = "neutral"
            else:
                verdict = "effective"
            result[gate] = {
                "n_completed":       n,
                "correct_blocks":    s["correct"],
                "wrong_blocks":      s["wrong"],
                "correct_pct":       round(correct_pct, 1),
                "wrong_pct":         round(wrong_pct,   1),
                "avg_pnl_if_allowed": round(avg_pnl, 3),
                "verdict":           verdict,
            }

        return dict(sorted(result.items(), key=lambda x: x[1]["wrong_pct"], reverse=True))

    def get_summary(self) -> Dict:
        """Quick summary for dashboard display."""
        with self._lock:
            n_active    = len(self._active)
            n_completed = len(self._completed)
        effectiveness = self.get_gate_effectiveness()
        harmful_gates = [g for g, s in effectiveness.items() if s["verdict"] == "harmful"]
        return {
            "active_simulations":  n_active,
            "completed_simulations": n_completed,
            "gates_analysed":      len(effectiveness),
            "harmful_gates":       harmful_gates,
            "gate_stats":          effectiveness,
        }

    def get_holistic_comparison(self, accepted_pnls: List[float]) -> Dict:
        """
        Compare the aggregate P&L of ALL rejected trades (hypothetical)
        vs ALL accepted trades (actual).

        If rejected_avg > accepted_avg by a meaningful margin the selection
        logic is likely choosing the wrong side of the signal distribution.

        Returns:
          accepted_n, accepted_avg_pnl, accepted_win_rate
          rejected_n, rejected_avg_pnl, rejected_win_rate
          margin          — rejected_avg minus accepted_avg (positive = inversion)
          inverted        — True when margin > 0.10 and both pools >= min_samples
          confidence_pct  — how certain (fraction of rolling windows showing same sign)
        """
        with self._lock:
            completed = list(self._completed)

        rejected_pnls = [
            rec["final_pnl_pct"]
            for rec in completed
            if rec.get("would_have_won") is not None
        ]

        if not accepted_pnls or not rejected_pnls:
            return {
                "accepted_n": len(accepted_pnls),
                "rejected_n": len(rejected_pnls),
                "inverted": False,
                "margin": 0.0,
                "message": "insufficient data",
            }

        acc_arr = np.array(accepted_pnls)
        rej_arr = np.array(rejected_pnls)

        acc_avg  = float(np.mean(acc_arr))
        rej_avg  = float(np.mean(rej_arr))
        acc_wr   = float(np.mean(acc_arr > 0.08))
        rej_wr   = float(np.mean(rej_arr > 0.08))
        margin   = round(rej_avg - acc_avg, 4)
        inverted = (margin > 0.10
                    and len(accepted_pnls) >= _MIN_SAMPLE
                    and len(rejected_pnls) >= _MIN_SAMPLE)

        return {
            "accepted_n":        len(accepted_pnls),
            "accepted_avg_pnl":  round(acc_avg, 4),
            "accepted_win_rate": round(acc_wr * 100, 1),
            "rejected_n":        len(rejected_pnls),
            "rejected_avg_pnl":  round(rej_avg, 4),
            "rejected_win_rate": round(rej_wr * 100, 1),
            "margin":            margin,
            "inverted":          inverted,
        }

    def check_inversion(self, accepted_pnls: List[float]) -> Dict:
        """
        Full inversion check with Telegram alert on confirmed inversion.

        Fires at most once per hour to prevent alert spam.
        Returns the holistic comparison dict plus an 'alerted' key.
        """
        result = self.get_holistic_comparison(accepted_pnls)

        if not result.get("inverted"):
            return {**result, "alerted": False}

        # Rate-limit: don't alert more than once per hour
        now = time.time()
        last = getattr(self, "_last_inversion_alert_ts", 0.0)
        if now - last < 3600:
            return {**result, "alerted": False}

        self._last_inversion_alert_ts = now

        acc_avg  = result["accepted_avg_pnl"]
        rej_avg  = result["rejected_avg_pnl"]
        margin   = result["margin"]
        acc_n    = result["accepted_n"]
        rej_n    = result["rejected_n"]

        log.warning(
            f"[INVERSION DETECTED] Rejected trades are outperforming accepted trades! "
            f"Rejected avg={rej_avg:+.3f}% (n={rej_n}) vs "
            f"Accepted avg={acc_avg:+.3f}% (n={acc_n}) — margin={margin:+.3f}%. "
            f"Selection logic may be filtering the wrong trades."
        )

        try:
            from notifications.telegram_bot import get_telegram_bot
            msg = (
                "ALERT — Trade Selection INVERSION Detected\n"
                f"Rejected trades (hypothetical): avg {rej_avg:+.3f}% P&L "
                f"(n={rej_n}, WR={result['rejected_win_rate']}%)\n"
                f"Accepted trades (actual):       avg {acc_avg:+.3f}% P&L "
                f"(n={acc_n}, WR={result['accepted_win_rate']}%)\n"
                f"Gap: {margin:+.3f}% — the gates are blocking better trades than they allow.\n"
                f"Check gate audit panel for harmful gates."
            )
            get_telegram_bot().send_message(msg)
        except Exception as _te:
            log.debug(f"[inversion_alert] Telegram send failed: {_te}")

        return {**result, "alerted": True}

    # ── Internal ───────────────────────────────────────────────────────────────

    def _to_dict(self, rej: _Rejection) -> Dict:
        return {
            "rejection_id":  rej.rejection_id,
            "gate":          rej.gate,
            "symbol":        rej.symbol,
            "direction":     rej.direction,
            "entry_price":   rej.entry_price,
            "confidence":    rej.confidence,
            "regime":        rej.regime,
            "strategy":      rej.strategy,
            "rejected_at":   rej.rejected_at,
            "bars_simulated":rej.bars_simulated,
            "peak_profit":   round(rej.peak_profit * 100, 4),
            "peak_loss":     round(rej.peak_loss   * 100, 4),
            "final_pnl_pct": round(rej.final_pnl_pct, 4),
            "would_have_won":rej.would_have_won,
        }

    def _save_async(self) -> None:
        threading.Thread(target=self._save_state, daemon=True).start()

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "saved_at":  time.time(),
                    "seq":       self._seq,
                    "active":    [self._to_dict(r) for r in self._active.values()],
                    "completed": list(self._completed),
                }
            with open(_STATE_PATH, "w") as fp:
                json.dump(payload, fp, indent=2)
        except Exception as _e:
            log.debug(f"[RejectionTracker] save failed: {_e}")

    def _load_state(self) -> None:
        try:
            if not _STATE_PATH.exists():
                return
            with open(_STATE_PATH) as fp:
                payload = json.load(fp)
            with self._lock:
                self._seq = payload.get("seq", 0)
                for rec in payload.get("completed", []):
                    self._completed.append(rec)
                # Active rejections from prior session: restart simulation
                for rec in payload.get("active", []):
                    if rec.get("completed"):
                        self._completed.append(rec)
                    else:
                        rej = _Rejection(
                            rejection_id  = rec["rejection_id"],
                            gate          = rec["gate"],
                            symbol        = rec["symbol"],
                            direction     = rec["direction"],
                            entry_price   = rec["entry_price"],
                            confidence    = rec.get("confidence", 60.0),
                            regime        = rec.get("regime", "unknown"),
                            strategy      = rec.get("strategy", ""),
                            rejected_at   = rec.get("rejected_at", time.time()),
                            bars_simulated= rec.get("bars_simulated", 0),
                        )
                        self._active[rej.rejection_id] = rej
            log.info(f"[RejectionTracker] loaded — {len(self._active)} active, "
                     f"{len(self._completed)} completed")
        except Exception as _e:
            log.debug(f"[RejectionTracker] load failed: {_e}")


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[RejectionTracker] = None
_inst_lock = threading.Lock()


def get_rejection_tracker() -> RejectionTracker:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = RejectionTracker()
    return _instance
