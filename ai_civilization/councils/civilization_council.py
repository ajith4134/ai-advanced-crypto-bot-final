"""
CivilizationCouncil — wraps the existing meta_ai.debate_council.DebateCouncil.

API contract:
  - deliberate(...)     mirrors DebateCouncil.debate(...) inputs but returns
                        EnrichedVerdict (a strict superset of DebateVerdict).
  - record_outcome(id, won)   forwards to existing council AND records
                              civilization-level outcome state.
  - get_status()        returns combined civ + base status.

The existing DebateCouncil is NEVER modified. Step 12 hooks decide whether
to consume the enriched fields based on ControlAuthority for each organ.
"""
import json
import threading
from typing import Optional

from core.logger import get_logger
from meta_ai.debate_council import get_debate_council, DebateVerdict

from ai_civilization.councils.enriched_verdict           import EnrichedVerdict
from ai_civilization.councils.alpha_architect            import AlphaArchitect
from ai_civilization.councils.catastrophe_intelligence   import CatastropheIntelligence
from ai_civilization.councils.executive_capital_governor import ExecutiveCapitalGovernor
from ai_civilization.data_bus.bot_reader                 import get_bot_reader
from ai_civilization.governance.kill_switch              import get_kill_switch
from ai_civilization.config                              import STORAGE_ROOT

log = get_logger("civ.council")

_CIV_STATE_FILE = STORAGE_ROOT / "civilization_council_state.json"


class CivilizationCouncil:

    def __init__(self):
        self._lock      = threading.Lock()
        self._architect = AlphaArchitect()
        self._catastrophe = CatastropheIntelligence()
        self._governor  = ExecutiveCapitalGovernor()
        self._base      = get_debate_council()

        # Civ-level performance counters (record_outcome populates these)
        self._civ_total          = 0
        self._civ_civ_decision_correct = 0
        self._civ_governor_overrides   = 0
        self._civ_pending = {}   # trade_id -> snapshot for outcome learning
        self._load()

    # ── Main entry ───────────────────────────────────────────────────────────

    def deliberate(
        self,
        signal_confidence:  float,
        dna_score:          float,
        strategy:           str,
        regime:             str,
        mfe_ratio:          float,
        mae_ratio:          float,
        capital_heat:       float,
        n_open_trades:      int,
        fees_pct:           float = 0.08,
        hour:               Optional[int] = None,
        trade_id:           str   = "",
    ) -> EnrichedVerdict:
        # Always run the existing council so the bot's contract is honored.
        base = self._base.debate(
            signal_confidence=signal_confidence,
            dna_score=dna_score,
            strategy=strategy,
            regime=regime,
            mfe_ratio=mfe_ratio,
            mae_ratio=mae_ratio,
            capital_heat=capital_heat,
            n_open_trades=n_open_trades,
            fees_pct=fees_pct,
            hour=hour,
            trade_id=trade_id,
        )

        # Kill switch short-circuits all civilization analysis.
        if get_kill_switch().is_engaged():
            return EnrichedVerdict.from_legacy(base)

        try:
            thesis = self._architect.build_thesis(
                signal_confidence, dna_score, strategy, regime,
                mfe_ratio, mae_ratio, capital_heat, n_open_trades,
                hour=int(hour) if hour is not None else 12,
            )
            report = self._catastrophe.assess(
                signal_confidence, dna_score, strategy, regime,
                mae_ratio, capital_heat, n_open_trades,
            )
            cap_state = get_bot_reader().get_capital_state()
            governor  = self._governor.decide(
                base_verdict   = base,
                thesis         = thesis,
                report         = report,
                capital_state  = cap_state,
                n_open_trades  = n_open_trades,
            )
        except Exception as e:
            log.error(f"Civilization deliberation error: {e}")
            return EnrichedVerdict.from_legacy(base)

        verdict = EnrichedVerdict.from_legacy(base)
        verdict.alpha_thesis        = thesis
        verdict.catastrophe_report  = report
        verdict.governor_decision   = governor
        verdict.civ_decision        = governor.final_decision
        verdict.civ_size_multiplier = governor.final_size_multiplier
        verdict.civ_sl_tighten_pct  = governor.final_sl_tighten_pct
        verdict.civ_reasoning       = governor.reasoning_text

        with self._lock:
            self._civ_total += 1
            if governor.final_decision != base.decision:
                self._civ_governor_overrides += 1
            if trade_id:
                self._civ_pending[trade_id] = {
                    "civ_decision": governor.final_decision,
                    "thesis_score": thesis.thesis_score,
                    "agg_risk":     report.aggregate_risk,
                    "strategy":     strategy,
                    "regime":       regime,
                }
        return verdict

    # ── Outcome feedback ─────────────────────────────────────────────────────

    def record_outcome(self, trade_id: str, won: bool) -> None:
        # Always forward to existing council so its reputation updates run.
        self._base.record_outcome(trade_id, won)
        if not trade_id:
            return
        with self._lock:
            pending = self._civ_pending.pop(trade_id, None)
            if pending is None:
                return
            civ_pred_win = pending["civ_decision"] in ("APPROVE", "APPROVE_SIZED", "APPROVE_DEFER")
            if civ_pred_win == won:
                self._civ_civ_decision_correct += 1
            if self._civ_total % 50 == 0:
                self._save_locked()

    # ── Status ───────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        base_status = self._base.get_status()
        with self._lock:
            override_rate = (
                self._civ_governor_overrides / max(self._civ_total, 1) * 100
            )
            civ_accuracy = (
                self._civ_civ_decision_correct / max(self._civ_total, 1) * 100
            )
            return {
                "base":                       base_status,
                "civ_total_deliberations":    self._civ_total,
                "civ_governor_overrides":     self._civ_governor_overrides,
                "civ_override_rate_pct":      round(override_rate, 1),
                "civ_decision_accuracy_pct":  round(civ_accuracy, 1),
                "kill_switch":                get_kill_switch().status(),
            }

    # ── Persistence ──────────────────────────────────────────────────────────

    def _save_locked(self) -> None:
        try:
            payload = {
                "civ_total":                    self._civ_total,
                "civ_governor_overrides":       self._civ_governor_overrides,
                "civ_decision_correct":         self._civ_civ_decision_correct,
            }
            _CIV_STATE_FILE.write_text(json.dumps(payload, indent=2))
        except Exception as e:
            log.error(f"CivilizationCouncil save failed: {e}")

    def _load(self) -> None:
        if not _CIV_STATE_FILE.exists():
            return
        try:
            data = json.loads(_CIV_STATE_FILE.read_text())
            self._civ_total              = int(data.get("civ_total", 0))
            self._civ_governor_overrides = int(data.get("civ_governor_overrides", 0))
            self._civ_civ_decision_correct = int(data.get("civ_decision_correct", 0))
            log.info(f"CivilizationCouncil loaded ({self._civ_total} deliberations)")
        except Exception as e:
            log.error(f"CivilizationCouncil load failed: {e}")


_singleton: Optional[CivilizationCouncil] = None
_singleton_lock = threading.Lock()


def get_civilization_council() -> CivilizationCouncil:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = CivilizationCouncil()
    return _singleton
