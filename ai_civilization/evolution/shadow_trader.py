"""
ShadowTrader — paper-trades sandbox genomes alongside live execution.

Foundation for v1: subscribes to core.event_bus.TRADE_OPENED and records,
for each sandbox genome, whether its gates would have passed for that trade.
At trade close it applies the realized pnl_pct as if the genome had taken
the trade. This is "would-have" tracking, not real shadow execution — but
it builds an evidence trail of how each sandbox genome would have behaved
on the live tape.

Persistence: storage/ai_civilization/shadow_trader_state.json
Step 12 wires this in alongside the real bot. Step 8 / Step 10 read its
output before deciding to promote a sandbox genome.
"""
import json
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from core.logger import get_logger
from core import event_bus

from ai_civilization.config import STORAGE_ROOT
from ai_civilization.evolution.registry import get_genome_registry
from ai_civilization.evolution.sandbox  import SandboxWorld
from ai_civilization.evolution.genome   import STATUS_SANDBOX

log = get_logger("civ.evolution.shadow_trader")

_SHADOW_STATE = STORAGE_ROOT / "shadow_trader_state.json"


class ShadowTrader:

    def __init__(self):
        self._lock = threading.Lock()
        self._open_attribution: dict[str, set[str]] = {}   # trade_id -> {genome_ids that gated-passed}
        self._stats: dict[str, dict] = {}                  # genome_id -> {n, wins, pnl_sum, ...}
        self._subscribed = False
        self._load()

    # ── Event handlers ──────────────────────────────────────────────────────

    def _on_trade_opened(self, trade: Any) -> None:
        try:
            t = trade if isinstance(trade, dict) else (
                dict(vars(trade)) if hasattr(trade, "__dict__") else {}
            )
            tid = str(t.get("id") or t.get("trade_id") or "")
            if not tid:
                return
            reg = get_genome_registry()
            sandbox_genomes = reg.by_status(STATUS_SANDBOX)
            for g in sandbox_genomes:
                world = SandboxWorld(g)
                if world._passes_gates(t, min_regime_compat=0.40):
                    with self._lock:
                        self._open_attribution.setdefault(tid, set()).add(g.genome_id)
        except Exception as e:
            log.debug(f"ShadowTrader._on_trade_opened failed: {e}")

    def _on_trade_closed(self, trade: Any) -> None:
        try:
            t = trade if isinstance(trade, dict) else (
                dict(vars(trade)) if hasattr(trade, "__dict__") else {}
            )
            tid = str(t.get("id") or t.get("trade_id") or "")
            if not tid:
                return
            with self._lock:
                attribs = self._open_attribution.pop(tid, set())
            if not attribs:
                return
            pnl = 0.0
            for k in ("pnl_pct", "pnl_percent", "pnl_pct_realized"):
                if t.get(k) is not None:
                    try:
                        pnl = float(t[k]); break
                    except Exception:
                        pass
            won = pnl > 0
            with self._lock:
                for gid in attribs:
                    s = self._stats.setdefault(gid, {
                        "n": 0, "wins": 0, "pnl_sum": 0.0,
                        "first_ts": datetime.now(timezone.utc).isoformat(),
                        "last_ts":  None,
                    })
                    s["n"]       += 1
                    s["wins"]    += 1 if won else 0
                    s["pnl_sum"] += pnl
                    s["last_ts"] = datetime.now(timezone.utc).isoformat()
                self._save_locked()
        except Exception as e:
            log.debug(f"ShadowTrader._on_trade_closed failed: {e}")

    # ── Subscription ────────────────────────────────────────────────────────

    def subscribe_to_event_bus(self) -> None:
        if self._subscribed:
            return
        try:
            event_bus.subscribe(event_bus.Events.TRADE_OPENED, self._on_trade_opened)
            event_bus.subscribe(event_bus.Events.TRADE_CLOSED, self._on_trade_closed)
            self._subscribed = True
            log.info("ShadowTrader subscribed to TRADE_OPENED + TRADE_CLOSED")
        except Exception as e:
            log.error(f"ShadowTrader event_bus subscribe failed: {e}")

    # ── Reads ───────────────────────────────────────────────────────────────

    def stats(self, genome_id: str) -> dict:
        with self._lock:
            s = dict(self._stats.get(genome_id, {}))
            n = int(s.get("n", 0))
            wr = (s.get("wins", 0) / n) if n > 0 else 0.0
            avg_pnl = (s.get("pnl_sum", 0.0) / n) if n > 0 else 0.0
            s["win_rate"] = round(wr, 3)
            s["avg_pnl"]  = round(avg_pnl, 3)
            return s

    def all_stats(self) -> dict:
        with self._lock:
            return {gid: self.stats(gid) for gid in self._stats}

    # ── Persistence ─────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {
                "open_attribution": {k: list(v) for k, v in self._open_attribution.items()},
                "stats":            self._stats,
            }
            _SHADOW_STATE.write_text(json.dumps(payload, indent=2, default=str))
        except Exception as e:
            log.error(f"ShadowTrader save failed: {e}")

    def _load(self) -> None:
        if not _SHADOW_STATE.exists():
            return
        try:
            data = json.loads(_SHADOW_STATE.read_text())
            self._open_attribution = {
                k: set(v) for k, v in data.get("open_attribution", {}).items()
            }
            self._stats = data.get("stats", {})
        except Exception as e:
            log.error(f"ShadowTrader load failed: {e}")


_singleton: Optional[ShadowTrader] = None
_lock = threading.Lock()


def get_shadow_trader() -> ShadowTrader:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = ShadowTrader()
    return _singleton
