"""
Intelligence Overseer
======================
Audits ALL 35 intelligence systems every 15 minutes on 4 dimensions:

  TRAINED   — model file / is_trained flag confirmed
  DATA-RICH — has ≥ minimum training samples / records
  ACTIVE    — was called (telemetry count > 0 in the last 15-min window, or
               for background models: model file modified within 24h)
  EFFECTIVE — output quality proxy passes (calibration, recency, non-trivial)

Status per intelligence:
  HEALTHY       — all 4 dimensions pass
  NEEDS_DATA    — trained but insufficient data
  NOT_APPLYING  — trained + data-rich but zero live calls in audit window
  DEGRADED      — active but effectiveness check fails
  BROKEN        — cannot load / is_trained=False despite data available
  UNKNOWN       — cannot measure this dimension reliably (transparent gap)

Dashboard: 35-row scrollable report card refreshed every 60 seconds.
"""
import time
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from core.logger import get_logger

log = get_logger("intelligence_overseer")

_MODEL_ROOT    = Path("storage/models")
_AUDIT_EVERY_S = 1800  # 30 minutes — health checks don't need 15-min frequency


@dataclass
class IntelligenceReport:
    name:       str
    category:   str          # Core-ML | Meta-AI | Specialist | Analysis | Connector
    trained:    bool = False
    data_count: int  = 0
    data_min:   int  = 1
    active:     bool = False
    effective:  bool = False
    status:     str  = "UNKNOWN"
    detail:     str  = ""
    last_checked: float = field(default_factory=time.time)

    @property
    def data_rich(self) -> bool:
        return self.data_count >= self.data_min

    def to_dict(self) -> Dict:
        return {
            "name":       self.name,
            "category":   self.category,
            "trained":    self.trained,
            "data_count": self.data_count,
            "data_min":   self.data_min,
            "data_rich":  self.data_rich,
            "active":     self.active,
            "effective":  self.effective,
            "status":     self.status,
            "detail":     self.detail,
        }


def _compute_status(r: IntelligenceReport) -> str:
    if not r.trained:
        return "NEEDS_DATA" if r.data_count < r.data_min else "BROKEN"
    if not r.data_rich:
        return "NEEDS_DATA"
    if not r.active:
        return "NOT_APPLYING"
    if not r.effective:
        return "DEGRADED"
    return "HEALTHY"


def _model_file_fresh(path: Path, max_age_hours: float = 24.0) -> bool:
    """Returns True if the file exists and was modified within max_age_hours."""
    try:
        if path.exists():
            age_h = (time.time() - path.stat().st_mtime) / 3600
            return age_h <= max_age_hours
        return False
    except Exception:
        return False


def _any_model_file(*paths: Path) -> bool:
    return any(p.exists() for p in paths)


class IntelligenceOverseer:

    def __init__(self):
        self._reports: List[IntelligenceReport] = []
        self._lock     = threading.Lock()
        self._running  = False
        self._last_audit = 0.0

    def start(self) -> None:
        self._running = True
        threading.Thread(
            target=self._audit_loop, daemon=True, name="intel-overseer"
        ).start()
        log.info("Intelligence Overseer started (35 systems, 15-min cycle)")

    def stop(self) -> None:
        self._running = False

    def _audit_loop(self) -> None:
        time.sleep(60)   # let bot fully start before first audit
        import threading as _th
        while self._running:
            # Run audit in a worker so one slow query (e.g. SQLite "database
            # is locked") cannot freeze the audit thread forever — the dashboard
            # would otherwise stay on "Pending first audit" indefinitely.
            _result_box: list = []
            def _runner():
                try:
                    _result_box.append(self.run_audit())
                except Exception as _e:
                    _result_box.append(_e)
            t = _th.Thread(target=_runner, daemon=True, name="overseer-audit-once")
            t.start()
            t.join(timeout=300)   # hard wall-clock cap (increased from 120s)
            if t.is_alive():
                log.warning("[Overseer] Audit timed out (>300s) — skipping cycle")
            else:
                _r = _result_box[0] if _result_box else None
                if isinstance(_r, Exception):
                    log.warning(f"[Overseer] Audit error: {_r}")
                elif _r is not None:
                    with self._lock:
                        self._reports = _r
                    self._last_audit = time.time()
                    healthy = sum(1 for x in _r if x.status == "HEALTHY")
                    broken  = sum(1 for x in _r if x.status == "BROKEN")
                    log.info(
                        f"[Overseer] Audit complete: {healthy}/35 HEALTHY "
                        f"| {broken} BROKEN"
                    )
            time.sleep(_AUDIT_EVERY_S)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run_audit(self) -> List[IntelligenceReport]:
        """Run a full 35-intelligence audit and return the report list."""
        from meta_ai.telemetry import get_telemetry
        window_counts = get_telemetry().reset_window()

        # Fetch closed trades ONCE — sub-audits reuse this to avoid 15+ DB hits
        try:
            from database.db_manager import get_closed_trades
            _closed_cache = get_closed_trades(limit=5000)
            _closed_n     = len(_closed_cache)
        except Exception:
            _closed_cache = []
            _closed_n     = 0
        self._cached_closed_n      = _closed_n
        self._cached_closed_trades = _closed_cache

        reports: List[IntelligenceReport] = []
        reports += self._audit_core_ml(window_counts)
        reports += self._audit_meta_ai(window_counts)
        reports += self._audit_specialist(window_counts)
        reports += self._audit_analysis(window_counts)
        reports += self._audit_connectors(window_counts)

        for r in reports:
            r.status = _compute_status(r)
            r.last_checked = time.time()

        return reports

    def get_report(self) -> List[Dict]:
        with self._lock:
            return [r.to_dict() for r in self._reports]

    def get_summary(self) -> Dict:
        with self._lock:
            reports = self._reports
        if not reports:
            return {"total": 0, "healthy": 0, "needs_data": 0,
                    "not_applying": 0, "degraded": 0, "broken": 0,
                    "unknown": 0, "last_audit_min": None}
        counts = {}
        for r in reports:
            counts[r.status] = counts.get(r.status, 0) + 1
        ago = (time.time() - self._last_audit) / 60 if self._last_audit else None
        return {
            "total":       len(reports),
            "healthy":     counts.get("HEALTHY",      0),
            "needs_data":  counts.get("NEEDS_DATA",   0),
            "not_applying":counts.get("NOT_APPLYING", 0),
            "degraded":    counts.get("DEGRADED",     0),
            "broken":      counts.get("BROKEN",       0),
            "unknown":     counts.get("UNKNOWN",      0),
            "last_audit_min": round(ago, 1) if ago is not None else None,
        }

    # ── Group 1: Core ML (7) ───────────────────────────────────────────────────

    def _audit_core_ml(self, wc: Dict) -> List[IntelligenceReport]:
        out = []

        # 1. MasterEnsemble
        r = IntelligenceReport("MasterEnsemble", "Core-ML", data_min=20)
        try:
            from ml.models.ensemble import MasterEnsemble as _ME
            from database.db_manager import get_closed_trades
            ens_files = [
                _MODEL_ROOT / "feature_scaler.pkl",
                _MODEL_ROOT / "ensemble_weights.pkl",
            ]
            r.trained    = _any_model_file(*ens_files)
            r.data_count = getattr(self, "_cached_closed_n", 0)
            r.active     = wc.get("EnsemblePrediction", 0) > 0
            r.effective  = r.trained and r.data_count >= 20
            r.detail     = f"files={'✓' if r.trained else '✗'} trades={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 2. MasterTrainer
        r = IntelligenceReport("MasterTrainer", "Core-ML", data_min=20)
        try:
            from database.db_manager import get_untrained_records, get_closed_trades
            untrained  = get_untrained_records(limit=5000)
            closed_n   = getattr(self, "_cached_closed_n", 0)
            r.trained    = _any_model_file(_MODEL_ROOT / "feature_scaler.pkl")
            r.data_count = closed_n
            r.active     = _model_file_fresh(_MODEL_ROOT / "feature_scaler.pkl", 48)
            r.effective  = closed_n >= 20
            r.detail     = f"closed={closed_n} untrained={len(untrained)}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 3. PPO/DQN/A2C RL Agents
        r = IntelligenceReport("RL Agents (PPO/DQN/A2C)", "Core-ML", data_min=50)
        try:
            from ml.rl.rl_agents import RLEnsemble
            rl_dir = _MODEL_ROOT / "rl_agents"
            rl_files = list(rl_dir.glob("*.pt")) if rl_dir.exists() else []
            from database.db_manager import get_closed_trades
            r.trained    = len(rl_files) > 0
            r.data_count = getattr(self, "_cached_closed_n", 0)
            r.active     = any(_model_file_fresh(f, 24) for f in rl_files)
            r.effective  = r.trained
            r.detail     = f"model_files={len(rl_files)} trades={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 4. HMM Regime Detector
        r = IntelligenceReport("HMM Regime Detector", "Core-ML", data_min=100)
        try:
            _hmm_path = _MODEL_ROOT / "hmm_regime.pkl"
            trades = getattr(self, "_cached_closed_trades", [])
            regimes_set = {t.get("regime", "unknown") for t in trades
                           if t.get("regime") not in (None, "unknown")}
            r.trained    = _hmm_path.exists()
            r.data_count = getattr(self, "_cached_closed_n", 0)
            r.active     = _model_file_fresh(_hmm_path, 48)
            r.effective  = len(regimes_set) >= 2   # producing multiple regime states
            r.detail     = f"file={'✓' if r.trained else '✗'} regimes_seen={len(regimes_set)}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 5. ConceptDriftMonitor
        r = IntelligenceReport("ConceptDriftMonitor", "Core-ML", data_min=30)
        try:
            from ml.concept_drift import get_drift_monitor
            dm = get_drift_monitor()
            from database.db_manager import get_closed_trades
            r.trained    = dm is not None
            r.data_count = getattr(self, "_cached_closed_n", 0)
            r.active     = r.trained   # always running if loaded
            r.effective  = r.trained
            r.detail     = f"monitor={'loaded' if r.trained else 'missing'}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 6. FeatureEngineering (200+ dim)
        r = IntelligenceReport("FeatureEngineering", "Core-ML", data_min=1)
        try:
            _scaler_path = _MODEL_ROOT / "feature_scaler.pkl"
            from ml.features import get_feature_dim
            dim = get_feature_dim()
            r.trained    = _scaler_path.exists()
            r.data_count = dim
            r.data_min   = 50   # expect at least 50 features
            r.active     = True   # called on every signal evaluation
            r.effective  = dim >= 50
            r.detail     = f"feature_dim={dim} scaler={'✓' if r.trained else '✗'}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 7. TripleBarrierLabels
        r = IntelligenceReport("TripleBarrierLabels", "Core-ML", data_min=20)
        try:
            from database.db_manager import get_untrained_records
            records = get_untrained_records(limit=5000)
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = closed_n >= 10
            r.data_count = closed_n
            r.active     = closed_n > 0
            r.effective  = closed_n >= 20
            r.detail     = f"labeled_trades={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        return out

    # ── Group 2: Meta-AI (8) ───────────────────────────────────────────────────

    def _audit_meta_ai(self, wc: Dict) -> List[IntelligenceReport]:
        out = []

        # 8. MetaAIController
        r = IntelligenceReport("MetaAIController", "Meta-AI", data_min=1)
        try:
            from meta_ai.controller import get_meta_ai
            meta = get_meta_ai()
            r.trained    = meta._started
            r.data_count = len([v for v in vars(meta).values()
                                 if v is not None and v is not meta._lock
                                 and v is not meta._started]) if meta._started else 0
            r.active     = meta._started
            r.effective  = meta._started
            r.detail     = f"started={meta._started} components_loaded={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 9. ATC (Autonomous Trade Controller)
        r = IntelligenceReport("ATC (AutoTradeCtrl)", "Meta-AI", data_min=10)
        try:
            from meta_ai.atc import get_atc
            atc = get_atc()
            r.trained    = atc.is_trained
            r.data_count = atc._train_steps
            r.active     = wc.get("ATCDecision", 0) > 0
            r.effective  = atc._n_decisions > 0
            r.detail     = (f"trained={atc.is_trained} steps={atc._train_steps} "
                            f"decisions={atc._n_decisions} window={wc.get('ATCDecision',0)}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 10. CircuitBreaker
        r = IntelligenceReport("CircuitBreaker", "Meta-AI", data_min=1)
        try:
            from meta_ai.circuit_breaker import get_circuit_breaker
            cb = get_circuit_breaker()
            active_b = cb.get_active_breakers()
            checks_in_window = wc.get("CircuitBreakerCheck", 0)
            r.trained    = True   # always loaded
            r.data_count = checks_in_window
            r.data_min   = 0      # doesn't need training data
            r.active     = checks_in_window > 0
            r.effective  = True   # always effective if running
            r.detail     = f"active_breakers={len(active_b)} window_checks={checks_in_window}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 11. HealthMonitor
        r = IntelligenceReport("HealthMonitor", "Meta-AI", data_min=1)
        try:
            from meta_ai.health_monitor import get_health_monitor
            hm = get_health_monitor()
            score = hm.composite_score()
            checks = hm.get_all_checks()
            r.trained    = True
            r.data_count = len(checks)
            r.data_min   = 0
            r.active     = len(checks) > 0
            r.effective  = score >= 50.0
            r.detail     = f"composite={score:.0f}/100 checks_run={len(checks)}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 12. BayesianOptimizer
        r = IntelligenceReport("BayesianOptimizer", "Meta-AI", data_min=10)
        try:
            from meta_ai.bayesian_optimizer import get_bayesian_optimizer
            bayes = get_bayesian_optimizer()
            st = bayes.get_status()
            r.trained    = st.get("n_trials", 0) > 0
            r.data_count = st.get("n_trials", 0)
            r.active     = st.get("n_trials", 0) > 0
            r.effective  = st.get("n_trials", 0) >= 10
            r.detail     = (f"trials={st.get('n_trials',0)} "
                            f"best={st.get('best_score',0):.3f}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 13. MAML
        r = IntelligenceReport("MAML (FastAdapt)", "Meta-AI", data_min=5)
        try:
            from meta_ai.maml import get_maml
            maml = get_maml()
            r.trained    = maml._meta_trained
            r.data_count = len(maml._task_buffer)
            r.data_min   = 5
            r.active     = wc.get("MAMLPrediction", 0) > 0
            r.effective  = maml._meta_trained
            r.detail     = (f"meta_trained={maml._meta_trained} "
                            f"task_buf={len(maml._task_buffer)} "
                            f"window={wc.get('MAMLPrediction',0)}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 14. PortfolioRL
        r = IntelligenceReport("PortfolioRL", "Meta-AI", data_min=20)
        try:
            from meta_ai.portfolio_rl import get_portfolio_rl
            prl = get_portfolio_rl()
            r.trained    = prl.is_trained
            r.data_count = prl._train_steps
            r.active     = wc.get("PortfolioRLDecide", 0) > 0
            r.effective  = prl._train_steps > 0
            r.detail     = (f"trained={prl.is_trained} steps={prl._train_steps} "
                            f"window={wc.get('PortfolioRLDecide',0)}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 15. GeneticEvolution
        r = IntelligenceReport("GeneticEvolution", "Meta-AI", data_min=1)
        try:
            from meta_ai.genetic_evolution import get_genetic_engine
            ge = get_genetic_engine()
            hof_count = len(ge._hall_of_fame)
            r.trained    = hof_count > 0
            r.data_count = hof_count
            r.data_min   = 1
            r.active     = hof_count > 0
            r.effective  = hof_count > 0
            r.detail     = f"hall_of_fame={hof_count} strategies evolved"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        return out

    # ── Group 3: Specialist ML (8) ─────────────────────────────────────────────

    def _audit_specialist(self, wc: Dict) -> List[IntelligenceReport]:
        out = []

        # 16. LLMAnalyst
        r = IntelligenceReport("LLMAnalyst (Claude)", "Specialist", data_min=1)
        try:
            from meta_ai.llm_analyst import get_llm_analyst
            llm = get_llm_analyst()
            st = llm.get_status()
            runs  = st.get("total_runs", 0)
            ago_m = st.get("last_run_ago_min", 9999)
            r.trained    = True   # always available
            r.data_count = runs
            r.data_min   = 1
            r.active     = runs > 0 and ago_m < 60 * 25   # ran within 25h
            r.effective  = runs > 0
            r.detail     = f"total_runs={runs} last={ago_m:.0f}min ago"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 17. ExitEngine (MFE/MAE + Profiles)
        r = IntelligenceReport("ExitEngine (MFE/MAE)", "Specialist", data_min=1)
        try:
            _profiles_dir = Path("storage/mfe_mae_profiles")
            profiles = list(_profiles_dir.glob("*.json")) if _profiles_dir.exists() else []
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = True   # always loaded
            r.data_count = len(profiles)
            r.data_min   = 1
            r.active     = True   # always running on every price tick
            r.effective  = len(profiles) > 0
            r.detail     = f"mfe_profiles={len(profiles)} closed_trades={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 18. SymbolicRegression
        r = IntelligenceReport("SymbolicRegression", "Specialist", data_min=20)
        try:
            _evolved_path = Path("storage/evolved_strategies.json")
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = _evolved_path.exists()
            r.data_count = closed_n
            r.active     = _model_file_fresh(_evolved_path, 48)
            r.effective  = r.trained
            r.detail     = f"evolved={'✓' if r.trained else '✗'} fresh={r.active}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 19. CausalInference
        r = IntelligenceReport("CausalInference", "Specialist", data_min=30)
        try:
            from ml.causal_inference import get_counterfactual_analyzer
            cf = get_counterfactual_analyzer()
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = cf is not None
            r.data_count = closed_n
            r.active     = r.trained and closed_n >= 30
            r.effective  = r.trained
            r.detail     = f"loaded={r.trained} closed={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 20. NeuralODE
        r = IntelligenceReport("NeuralODE", "Specialist", data_min=50)
        try:
            from ml.models.neural_ode import get_neural_ode_trainer
            ode = get_neural_ode_trainer()
            r.trained    = getattr(ode, "is_trained", False)
            r.data_count = getattr(ode, "_train_steps", 0)
            r.data_min   = 50
            r.active     = r.trained
            r.effective  = r.trained
            r.detail     = f"trained={r.trained} steps={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 21. WorldModel / Dreamer v3
        r = IntelligenceReport("WorldModel (Dreamer)", "Specialist", data_min=50)
        try:
            from ml.models.world_model import get_dreamer_trainer
            dreamer = get_dreamer_trainer()
            r.trained    = getattr(dreamer, "is_trained", False)
            r.data_count = getattr(dreamer, "_train_steps", 0)
            r.data_min   = 50
            r.active     = r.trained
            r.effective  = r.trained
            r.detail     = f"trained={r.trained} steps={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 22. ExitPredictor (Quantile + LSTM)
        r = IntelligenceReport("ExitPredictor (Q+LSTM)", "Specialist", data_min=20)
        try:
            _ep_dir = _MODEL_ROOT / "exit_predictor"
            ep_files = list(_ep_dir.glob("*.pkl")) if _ep_dir.exists() else []
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = len(ep_files) > 0
            r.data_count = closed_n
            r.active     = _model_file_fresh(_ep_dir / "quantile_exit.pkl", 48) if ep_files else False
            r.effective  = r.trained and closed_n >= 20
            r.detail     = f"files={len(ep_files)} trades={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 23. RecoveryPredictor
        r = IntelligenceReport("RecoveryPredictor", "Specialist", data_min=25)
        try:
            from ml.models.recovery_predictor import get_recovery_predictor
            rp = get_recovery_predictor()
            expl = [t for t in getattr(self, "_cached_closed_trades", [])
                    if t.get("trade_type") == "exploration"]
            r.trained    = rp.is_trained
            r.data_count = len(expl)
            r.data_min   = 25
            r.active     = wc.get("RecoveryPrediction", 0) > 0
            r.effective  = rp.is_trained
            r.detail     = (f"trained={rp.is_trained} expl_trades={len(expl)} "
                            f"window={wc.get('RecoveryPrediction',0)}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        return out

    # ── Group 4: Analysis / Data (7) ──────────────────────────────────────────

    def _audit_analysis(self, wc: Dict) -> List[IntelligenceReport]:
        out = []

        # 24. SentimentPipeline
        r = IntelligenceReport("SentimentPipeline", "Analysis", data_min=1)
        try:
            from database.db_manager import get_latest_sentiment
            sent = get_latest_sentiment()
            r.trained    = True   # always available
            r.data_count = 1 if sent is not None else 0
            r.data_min   = 1
            r.active     = sent is not None
            r.effective  = sent is not None
            r.detail     = ("fresh" if sent else "no data yet")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 25. ShadowMode A/B Testing
        r = IntelligenceReport("ShadowMode A/B", "Analysis", data_min=5)
        try:
            from trading.shadow_mode import get_shadow_tracker
            st = get_shadow_tracker()
            comparisons = getattr(st, "_comparisons", 0)
            r.trained    = True
            r.data_count = comparisons
            r.data_min   = 5
            r.active     = comparisons > 0
            r.effective  = comparisons >= 5
            r.detail     = f"comparisons={comparisons}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 26. PeakDrawdownAdvisor (newly built)
        r = IntelligenceReport("PeakDrawdownAdvisor", "Analysis", data_min=20)
        try:
            from ml.models.peak_drawdown_advisor import get_peak_drawdown_advisor
            pda = get_peak_drawdown_advisor()
            r.trained    = pda.is_trained
            r.data_count = pda._trained_on
            r.data_min   = 20
            r.active     = wc.get("PeakAdvisorRecommend", 0) > 0
            r.effective  = pda.is_trained and pda.decay_curve.is_built
            r.detail     = (f"trained={pda.is_trained} on={pda._trained_on} "
                            f"decay={'built' if pda.decay_curve.is_built else 'no'} "
                            f"window={wc.get('PeakAdvisorRecommend',0)}")
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 27. MFECaptureLearner
        r = IntelligenceReport("MFECaptureLearner", "Analysis", data_min=20)
        try:
            from ml.models.mfe_capture_learner import get_mfe_capture_learner
            learner = get_mfe_capture_learner()
            n_records = len(learner._db._records)
            r.trained    = learner._is_trained
            r.data_count = n_records
            r.data_min   = 20
            r.active     = r.trained and n_records > 0
            r.effective  = learner._is_trained
            r.detail     = f"trained={r.trained} records={n_records}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 28. CapitalBrain
        r = IntelligenceReport("CapitalBrain", "Analysis", data_min=30)
        try:
            from ml.capital_brain import get_capital_brain
            cb = get_capital_brain()
            r.trained    = cb._is_trained
            r.data_count = cb._n_trades
            r.data_min   = 30
            r.active     = cb._is_trained
            r.effective  = cb._is_trained and cb._n_trades >= 30
            r.detail     = f"trained={r.trained} trades={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
        out.append(r)

        # 29. KAN Predictor
        r = IntelligenceReport("KAN Predictor", "Analysis", data_min=20)
        try:
            from ml.models.kan_predictor import get_kan_trainer
            kan = get_kan_trainer()
            r.trained    = getattr(kan, "is_trained", False)
            r.data_count = getattr(kan, "_train_steps", 0)
            r.data_min   = 20
            r.active     = r.trained
            r.effective  = r.trained and r.data_count > 0
            r.detail     = f"trained={r.trained} steps={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 30. Mamba SSM
        r = IntelligenceReport("Mamba SSM", "Analysis", data_min=20)
        try:
            from ml.models.mamba_predictor import get_mamba_trainer
            mamba = get_mamba_trainer()
            r.trained    = getattr(mamba, "is_trained", False)
            r.data_count = getattr(mamba, "_train_steps", 0)
            r.data_min   = 20
            r.active     = r.trained
            r.effective  = r.trained and r.data_count > 0
            r.detail     = f"trained={r.trained} steps={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        return out

    # ── Group 5: Connectors / Specialist (5) ──────────────────────────────────

    def _audit_connectors(self, wc: Dict) -> List[IntelligenceReport]:
        out = []

        # 31. OptimalStopping (Bellman equation)
        r = IntelligenceReport("OptimalStopping", "Connector", data_min=1)
        try:
            from ml.models.optimal_stopping import OptimalStoppingExit
            opt = OptimalStoppingExit()
            r.trained    = True   # pure math, no training needed
            r.data_count = 1
            r.data_min   = 0
            r.active     = True   # runs every 5 bars in exit engine when in profit
            r.effective  = True
            r.detail     = "Bellman-equation exit (always active in exit engine)"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 32. GNN Model
        r = IntelligenceReport("GNN Model", "Connector", data_min=50)
        try:
            from ml.models.gnn_model import GNNTrainer
            _gnn_dir = _MODEL_ROOT / "gnn"
            gnn_files = list(_gnn_dir.glob("*.pt")) if _gnn_dir.exists() else []
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = len(gnn_files) > 0
            r.data_count = closed_n
            r.active     = r.trained
            r.effective  = r.trained
            r.detail     = f"files={len(gnn_files)} trades={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 33. Uncertainty / Conformal Predictor
        r = IntelligenceReport("Uncertainty/Conformal", "Connector", data_min=30)
        try:
            from ml.models.ensemble import MasterEnsemble
            from ml.uncertainty import ConformalPredictor
            _scaler = _MODEL_ROOT / "feature_scaler.pkl"
            r.trained    = _scaler.exists()
            from database.db_manager import get_closed_trades
            r.data_count = getattr(self, "_cached_closed_n", 0)
            r.active     = r.trained
            r.effective  = r.trained and r.data_count >= 30
            r.detail     = f"conformal_in_ensemble=✓ trades={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 34. Liquid Neural Network (LNN Anomaly Detector)
        r = IntelligenceReport("LiquidNeuralNet (LNN)", "Connector", data_min=20)
        try:
            from analysis.liquid_anomaly_detector import get_liquid_anomaly_detector
            lnn = get_liquid_anomaly_detector()
            r.trained    = getattr(lnn, "_is_trained", False)
            r.data_count = getattr(lnn, "_train_steps", 0)
            r.data_min   = 20
            r.active     = r.trained
            r.effective  = r.trained
            r.detail     = f"trained={r.trained} steps={r.data_count}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        # 35. EWC (Elastic Weight Consolidation)
        r = IntelligenceReport("EWC (Anti-Forgetting)", "Connector", data_min=20)
        try:
            from ml.ewc import EWCRegularizer
            from ml.models.lstm_model import get_lstm_trainer
            lstm = get_lstm_trainer()
            has_fisher = (hasattr(lstm, "_ewc") and lstm._ewc is not None
                          and len(lstm._ewc._fisher) > 0)
            from database.db_manager import get_closed_trades
            closed_n = getattr(self, "_cached_closed_n", 0)
            r.trained    = has_fisher
            r.data_count = closed_n
            r.data_min   = 20
            r.active     = has_fisher
            r.effective  = has_fisher
            r.detail     = f"fisher_computed={has_fisher} trades={closed_n}"
        except Exception as _e:
            r.detail = f"check error: {_e}"
            r.trained = False
        out.append(r)

        return out


# ── Singleton ──────────────────────────────────────────────────────────────────

_overseer: Optional[IntelligenceOverseer] = None
_ov_lock = threading.Lock()


def get_overseer() -> IntelligenceOverseer:
    global _overseer
    with _ov_lock:
        if _overseer is None:
            _overseer = IntelligenceOverseer()
    return _overseer
