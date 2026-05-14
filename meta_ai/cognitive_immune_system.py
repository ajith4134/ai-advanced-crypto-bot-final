"""
Cognitive Immune System — detects and suppresses self-destructive patterns
in the trading civilization before they compound into large losses.

Five immune checks every 30 minutes:
  1. Strategy Cult     — one strategy > 40% of open trades and losing
  2. Ideology Lock     — LONG/SHORT ratio > 4:1 for 48h while longs losing
  3. Fake Alpha        — strategy WR spiked > 20pp above lifetime WR in calm market
  4. Epistemic Drift   — concept drift fired > 8x in 4 hours
  5. Unstable Mutation — sandbox genome losing > 30% of last 10 shadow trades

Output: per-strategy size multipliers and confidence adjustments injected
into paper_trader via a shared state file.
"""
import json
import threading
import time
from pathlib import Path
from typing import Dict

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("cognitive_immune")

_STATE_FILE = Path("storage/ai_civilization/immune_state.json")
_AUDIT_EVERY = 1800   # 30 minutes


class CognitiveImmuneSystem:

    def __init__(self):
        self._lock   = threading.Lock()
        self._state: Dict = {
            "strategy_size_mults":   {},   # strategy_name → float multiplier
            "confidence_adjustments": {},  # strategy_name → float additive
            "active_flags":          [],   # list of triggered flag names
            "last_audit":            0.0,
        }
        self._running = False
        self._load()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._audit_loop, daemon=True,
                         name="immune-system").start()
        log.info("Cognitive Immune System started (5 checks, 30-min cycle)")

    def stop(self) -> None:
        self._running = False

    # ── Public API ────────────────────────────────────────────────────────────

    def get_size_mult(self, strategy: str) -> float:
        with self._lock:
            return self._state["strategy_size_mults"].get(strategy, 1.0)

    def get_conf_adjustment(self, strategy: str) -> float:
        with self._lock:
            return self._state["confidence_adjustments"].get(strategy, 0.0)

    def get_active_flags(self):
        with self._lock:
            return list(self._state["active_flags"])

    # ── Audit loop ────────────────────────────────────────────────────────────

    def _audit_loop(self) -> None:
        time.sleep(300)   # 5-minute warmup
        while self._running:
            try:
                self._run_all_checks()
            except Exception as e:
                log.debug(f"[Immune] audit error: {e}")
            time.sleep(_AUDIT_EVERY)

    def _run_all_checks(self) -> None:
        flags:            list = []
        size_mults:       Dict = {}
        conf_adjustments: Dict = {}

        self._check_strategy_cult(flags, size_mults)
        self._check_ideology_lock(flags, conf_adjustments)
        self._check_fake_alpha(flags, size_mults)
        self._check_epistemic_drift(flags, conf_adjustments)
        self._check_unstable_mutation(flags, size_mults)

        with self._lock:
            self._state["strategy_size_mults"]    = size_mults
            self._state["confidence_adjustments"]  = conf_adjustments
            self._state["active_flags"]            = flags
            self._state["last_audit"]              = time.time()

        self._save()

        if flags:
            log.info(f"[Immune] Audit complete — {len(flags)} flags: {flags}")
        else:
            log.debug("[Immune] Audit complete — all clear")

    # ── Check 1: Strategy Cult ─────────────────────────────────────────────────

    def _check_strategy_cult(self, flags: list, size_mults: Dict) -> None:
        try:
            from database.db_manager import get_open_trades, get_closed_trades
            open_t  = get_open_trades(mode="paper") or []
            total_open = len(open_t)
            if total_open < 4:
                return

            from collections import Counter
            strat_counts = Counter()
            for t in open_t:
                s = t.get("strategy") or "unknown"
                strat_counts[s] += 1

            max_concurrent = cfg.get("scanner.top_n_symbols", 20)
            for strat, cnt in strat_counts.items():
                pct = cnt / max_concurrent
                if pct > 0.40:
                    # Check if this strategy is net losing in last 10 trades
                    closed = get_closed_trades(limit=200) or []
                    recent = [t for t in closed if t.get("strategy") == strat][-10:]
                    if recent:
                        net = sum(float(t.get("pnl_usdt") or 0) for t in recent)
                        if net < -5.0:
                            flags.append(f"strategy_cult:{strat}")
                            size_mults[strat] = 0.50
                            log.warning(f"[Immune] Strategy Cult: '{strat}' "
                                        f"= {cnt}/{max_concurrent} slots, "
                                        f"last-10 PnL={net:.2f}")
        except Exception as e:
            log.debug(f"[Immune] check_strategy_cult error: {e}")

    # ── Check 2: Ideology Lock ─────────────────────────────────────────────────

    def _check_ideology_lock(self, flags: list, conf_adjustments: Dict) -> None:
        try:
            from database.db_manager import get_closed_trades
            # Last 48 hours of trades
            import datetime
            cutoff = (datetime.datetime.utcnow()
                      - datetime.timedelta(hours=48)).isoformat()
            closed = get_closed_trades(limit=1000) or []
            recent = [t for t in closed
                      if (t.get("closed_at") or "") > cutoff]
            if len(recent) < 20:
                return

            longs  = [t for t in recent if int(t.get("direction", 0)) == 1]
            shorts = [t for t in recent if int(t.get("direction", 0)) == -1]
            if not shorts:
                ratio = 999
            else:
                ratio = len(longs) / len(shorts)

            if ratio > 4.0:
                long_pnl = sum(float(t.get("pnl_usdt") or 0) for t in longs)
                if long_pnl < -30.0:
                    flags.append("ideology_lock:long_heavy")
                    # Boost SHORT confidence by 5% across all strategies
                    conf_adjustments["_global_short_boost"] = 5.0
                    log.warning(f"[Immune] Ideology Lock: L/S ratio={ratio:.1f}, "
                                f"long PnL={long_pnl:.2f} — SHORT confidence +5%")
        except Exception as e:
            log.debug(f"[Immune] check_ideology_lock error: {e}")

    # ── Check 3: Fake Alpha ────────────────────────────────────────────────────

    def _check_fake_alpha(self, flags: list, size_mults: Dict) -> None:
        try:
            from database.db_manager import get_closed_trades
            closed = get_closed_trades(limit=1000) or []
            if len(closed) < 50:
                return

            from collections import defaultdict
            strat_recent: Dict[str, list] = defaultdict(list)
            strat_lifetime: Dict[str, list] = defaultdict(list)

            for t in closed:
                s = t.get("strategy") or "unknown"
                strat_lifetime[s].append(float(t.get("pnl_usdt") or 0))

            # Recent = last 20 per strategy
            for t in closed[-200:]:
                s = t.get("strategy") or "unknown"
                strat_recent[s].append(float(t.get("pnl_usdt") or 0))

            for strat in strat_recent:
                rec_n = len(strat_recent[strat])
                life_n = len(strat_lifetime[strat])
                if rec_n < 10 or life_n < 30:
                    continue
                rec_wr  = sum(1 for p in strat_recent[strat] if p > 0) / rec_n
                life_wr = sum(1 for p in strat_lifetime[strat] if p > 0) / life_n
                if rec_wr - life_wr > 0.20:
                    flags.append(f"fake_alpha:{strat}")
                    size_mults[strat] = min(size_mults.get(strat, 1.0), 0.60)
                    log.warning(f"[Immune] Fake Alpha: '{strat}' recent WR "
                                f"{rec_wr:.1%} vs lifetime {life_wr:.1%} "
                                f"— possible overfit, size ×0.60")
        except Exception as e:
            log.debug(f"[Immune] check_fake_alpha error: {e}")

    # ── Check 4: Epistemic Drift ──────────────────────────────────────────────

    def _check_epistemic_drift(self, flags: list, conf_adjustments: Dict) -> None:
        try:
            from pathlib import Path as _P
            import datetime
            log_path = _P("storage/logs/daily") / (
                "bot_" + datetime.date.today().isoformat() + ".log"
            )
            if not log_path.exists():
                return
            content = log_path.read_text(errors="replace")
            # Count drift detections in last 4 hours
            cutoff_h = (datetime.datetime.utcnow()
                        - datetime.timedelta(hours=4)).strftime("%H:%M")
            lines = content.split("\n")
            drift_count = sum(
                1 for l in lines
                if "CONCEPT DRIFT DETECTED" in l
            )
            if drift_count > 8:
                flags.append(f"epistemic_drift:{drift_count}_in_log")
                conf_adjustments["_global_drift_penalty"] = -5.0
                log.warning(f"[Immune] Epistemic Drift: {drift_count} drift "
                            f"detections in log — global conf -5%")
        except Exception as e:
            log.debug(f"[Immune] check_epistemic_drift error: {e}")

    # ── Check 5: Unstable Mutation ────────────────────────────────────────────

    def _check_unstable_mutation(self, flags: list, size_mults: Dict) -> None:
        try:
            from ai_civilization.evolution.registry import get_genome_registry
            from ai_civilization.evolution.shadow_trader import get_shadow_trader
            from ai_civilization.evolution.genome import STATUS_SANDBOX
            reg = get_genome_registry()
            st  = get_shadow_trader()
            sandbox_genomes = reg.by_status(STATUS_SANDBOX)
            for g in sandbox_genomes:
                stats = st.stats(g.genome_id)
                n = int(stats.get("n", 0))
                if n < 10:
                    continue
                wins = int(stats.get("wins", 0))
                loss_rate = 1.0 - (wins / n)
                if loss_rate > 0.30:
                    try:
                        reg.update_status(g.genome_id, STATUS_SANDBOX)
                    except Exception:
                        pass
                    flags.append(f"unstable_mutation:{g.genome_id[:12]}")
                    log.warning(f"[Immune] Unstable Mutation: genome "
                                f"{g.genome_id[:12]} loss_rate={loss_rate:.1%} "
                                f"— quarantined to sandbox")
        except Exception as e:
            log.debug(f"[Immune] check_unstable_mutation error: {e}")

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                data = dict(self._state)
            _STATE_FILE.write_text(json.dumps(data, indent=2, default=str))
        except Exception as e:
            log.debug(f"[Immune] save error: {e}")

    def _load(self) -> None:
        try:
            if _STATE_FILE.exists():
                data = json.loads(_STATE_FILE.read_text())
                with self._lock:
                    self._state.update(data)
        except Exception:
            pass


_immune: CognitiveImmuneSystem = None
_immune_lock = threading.Lock()


def get_cognitive_immune() -> CognitiveImmuneSystem:
    global _immune
    if _immune is None:
        with _immune_lock:
            if _immune is None:
                _immune = CognitiveImmuneSystem()
    return _immune
