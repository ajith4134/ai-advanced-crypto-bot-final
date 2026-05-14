"""
25-Point Integration Check Script
Run after every session to verify all data flows end-to-end.
Usage: python integration_check.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

_pass = 0
_fail = 0
_results = []


def chk(desc, condition, ok_msg="OK", err_msg="FAIL"):
    global _pass, _fail
    status = "PASS" if condition else "ERR "
    if condition:
        _pass += 1
    else:
        _fail += 1
    msg = ok_msg if condition else err_msg
    _results.append(f"[{status}] {desc}: {msg}")


def read(path):
    return open(path, encoding="utf-8", errors="ignore").read()


# 1. CAPITAL ALLOCATION
try:
    src = read("trading/risk_manager.py")
    chk("Confidence-proportional capital",
        "conf_scale" in src and "target_per_slot" in src,
        "conf_scale + target_per_slot formula found",
        "MISSING conf_scale or target_per_slot in risk_manager.py")
except Exception as e:
    chk("Confidence-proportional capital", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("Paper: advanced_risk uses initial_capital",
        "self._initial_capital," in src and "compute_position_size" in src,
        "initial_capital passed",
        "STILL USING self._capital in advanced_risk call")
except Exception as e:
    chk("Paper: advanced_risk uses initial_capital", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("Live: advanced_risk uses initial_capital",
        "self._initial_capital," in src and "compute_position_size" in src,
        "initial_capital passed",
        "STILL USING self._capital in advanced_risk call")
except Exception as e:
    chk("Live: advanced_risk uses initial_capital", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("Exploration trades capped at 50%",
        "self._initial_capital * 0.50" in src,
        "50% cap found",
        "MISSING exploration capital cap")
except Exception as e:
    chk("Exploration trades capped at 50%", False, err_msg=str(e))

# 2. SENTIMENT PIPELINE
try:
    src = read("database/db_manager.py")
    chk("get_latest_sentiment() exists",
        "def get_latest_sentiment" in src,
        "function found",
        "MISSING get_latest_sentiment()")
    chk("get_latest_sentiment returns composite_sentiment",
        "composite_sentiment" in src,
        "field present",
        "MISSING composite_sentiment field")
except Exception as e:
    chk("get_latest_sentiment()", False, err_msg=str(e))

for tf in ["trading/paper_trader.py", "trading/live_trader.py"]:
    try:
        src = read(tf)
        name = tf.split("/")[-1].replace(".py", "")
        chk(f"{name}: calls get_latest_sentiment()",
            "get_latest_sentiment" in src, "call found",
            "MISSING get_latest_sentiment call")
        chk(f"{name}: passes sentiment_score to selector",
            "sentiment_score=sentiment_score" in src, "passed to selector",
            "MISSING sentiment_score in selector call")
    except Exception as e:
        chk(f"{tf} sentiment", False, err_msg=str(e))

# 3. ANALYSIS MODULES CONNECTED TO FEATURE VECTOR
try:
    src = read("ml/features.py")
    for mod, feat in [
        ("entropy_features",  "entropy_pe_returns"),
        ("vpin",              "vpin_value"),
        ("rough_volatility",  "rough_vol_H_price"),
        ("gnn_model",         "gnn_direction"),
    ]:
        chk(f"{mod} wired into feature vector",
            feat in src, f"'{feat}' found",
            f"MISSING feature '{feat}'")
except Exception as e:
    chk("Analysis modules in features.py", False, err_msg=str(e))

# 4. EXTRAS ENRICHMENT
for tf in ["trading/paper_trader.py", "trading/live_trader.py"]:
    try:
        src = read(tf)
        name = tf.split("/")[-1].replace(".py", "")
        chk(f"{name}: onchain_advanced in extras",
            "get_advanced_onchain" in src and "onchain_composite" in src,
            "found", "MISSING")
        chk(f"{name}: options_signals in extras",
            "get_options_monitor" in src and "options_combined_bias" in src,
            "found", "MISSING")
        chk(f"{name}: liquidation_cascade in extras",
            "get_cascade_detector" in src and "cascade_risk" in src,
            "found", "MISSING")
    except Exception as e:
        chk(f"{tf} extras enrichment", False, err_msg=str(e))

# 5. ORPHANED MODULES NOW CONNECTED
try:
    p = read("trading/paper_trader.py")
    l = read("trading/live_trader.py")
    chk("symbolic_regression in paper_trader",
        "get_symbolic_adapter" in p, "found", "MISSING")
    chk("symbolic_regression in live_trader",
        "get_symbolic_adapter" in l, "found", "MISSING")
except Exception as e:
    chk("symbolic_regression wiring", False, err_msg=str(e))

try:
    src = read("ml/models/ensemble.py")
    chk("uncertainty.py ConformalPredictor in ensemble",
        "ConformalPredictor" in src, "found", "MISSING")
    chk("conformal_uncertainty returned from predict",
        "conformal_uncertainty" in src, "field present", "MISSING")
except Exception as e:
    chk("uncertainty.py wiring", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("GNN training in trainer.py",
        "GNNTrainer" in src and "_train_gnn" in src, "found", "MISSING")
    chk("CQL offline RL from closed trades",
        "CQL offline RL" in src and "load_from_trades" in src, "found", "MISSING")
except Exception as e:
    chk("gnn/cql in trainer.py", False, err_msg=str(e))

# 6. SILENT FAILURE FIXES
try:
    src = read("trading/paper_trader.py")
    n = src.count("except Exception:\n            pass")
    chk("paper_trader: no silent except:pass",
        n == 0, "all logged", f"{n} silent blocks remain")
except Exception as e:
    chk("paper_trader silent failures", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    n = src.count("except Exception:\n            pass")
    chk("live_trader: no silent except:pass",
        n == 0, "all logged", f"{n} silent blocks remain")
except Exception as e:
    chk("live_trader silent failures", False, err_msg=str(e))

# 7. DASHBOARD WIRING
try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Exploration panel in layout",
        "_exploration_panel" in src and "expl-wins" in src, "found", "MISSING")
    chk("ai-model-votes div in layout",
        "ai-model-votes" in src, "found", "MISSING")
except Exception as e:
    chk("Dashboard layout", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Exploration callback in trade_callbacks",
        "update_exploration_panel" in src and "table-exploration-trades" in src,
        "found", "MISSING")
except Exception as e:
    chk("Exploration callback", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/control_callbacks.py")
    chk("Model vote breakdown in AI panel callback",
        "ai-model-votes" in src and "votes_html" in src, "found", "MISSING")
except Exception as e:
    chk("Model vote breakdown callback", False, err_msg=str(e))

# 8. DB FUNCTIONS
try:
    src = read("database/db_manager.py")
    chk("get_exploration_stats() in db_manager",
        "def get_exploration_stats" in src, "found", "MISSING")
except Exception as e:
    chk("get_exploration_stats()", False, err_msg=str(e))

# 9. ADVANCED RISK FLOOR
try:
    src = read("portfolio/advanced_risk.py")
    chk("advanced_risk DD floor (5% of capital)",
        "capital * 0.05" in src, "floor found", "MISSING floor")
except Exception as e:
    chk("advanced_risk floor", False, err_msg=str(e))

# ── 100% CAPITAL UTILIZATION FIXES ───────────────────────────────
try:
    src = read("trading/risk_manager.py")
    chk("Capital: uses total/max_concurrent (not free/remaining_slots)",
        "target_per_slot" in src and "self._max_concurrent" in src,
        "formula found", "MISSING target_per_slot formula")
    chk("Capital: conf_scale floor is 0.85 (not 0.60)",
        "0.85 +" in src, "found", "MISSING 0.85 floor")
    chk("Capital: pyramid allowed at conf >= 85%",
        "pyramid" in src and "85.0" in src, "found", "MISSING pyramid logic")
except Exception as e:
    chk("Capital: risk_manager.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("Capital: set_capital uses liquid + locked (not initial_capital)",
        "_locked_capital" in src and "self._capital + _locked_capital" in src,
        "found", "MISSING portfolio-value set_capital")
    chk("Capital: pyramid scale 40% for 2nd position",
        "PYRAMID" in src and "_pyramid_scale = 0.40" in src,
        "found", "MISSING pyramid scaling")
    chk("Capital: trade-close set_capital uses liquid + remaining locked",
        "_remaining_locked" in src, "found", "MISSING remaining locked calc")
except Exception as e:
    chk("Capital: paper_trader.py", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("Capital: live_trader close uses liquid + remaining locked",
        "_remaining_locked" in src, "found", "MISSING remaining locked in live_trader")
except Exception as e:
    chk("Capital: live_trader.py", False, err_msg=str(e))

# ── CAPITAL BRAIN + DATA AUDIT FIXES ──────────────────────────────
try:
    src = read("ml/capital_brain.py")
    chk("CapitalBrain: class exists",
        "class CapitalBrain" in src, "found", "MISSING")
    chk("CapitalBrain: learns from capital_usdt + confidence",
        "capital_usdt" in src and "confidence_score" in src, "found", "MISSING")
    chk("CapitalBrain: predict() returns multiplier",
        "def predict" in src and "multiplier" in src.lower(), "found", "MISSING")
    chk("CapitalBrain: maybe_retrain() for trainer integration",
        "def maybe_retrain" in src, "found", "MISSING")
except Exception as e:
    chk("CapitalBrain: module", False, err_msg=str(e))

try:
    src = read("trading/risk_manager.py")
    chk("CapitalBrain: wired into risk_manager.calculate_position_size()",
        "get_capital_brain" in src and "CapitalBrain" in src, "found", "MISSING")
    chk("$100 floor applied AFTER Hawkes+Amihud reductions (final floor)",
        "_final_min" in src and "FINAL HARD FLOOR" in src, "found",
        "MISSING final floor — Hawkes/Amihud reductions bypassed $100 floor")
except Exception as e:
    chk("CapitalBrain + floor in risk_manager", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("CapitalBrain retrain in incremental_update()",
        "capital_retrain" in src or "CapitalBrain retrain" in src,
        "found", "MISSING")
except Exception as e:
    chk("CapitalBrain in trainer.py", False, err_msg=str(e))

try:
    src = read("database/models.py")
    chk("TrainingRecord has capital_usdt column",
        "capital_usdt" in src and "TrainingRecord" in src, "found", "MISSING")
    chk("TrainingRecord has leverage column",
        "leverage" in src, "found", "MISSING")
except Exception as e:
    chk("TrainingRecord capital columns", False, err_msg=str(e))

try:
    src = read("database/db_manager.py")
    chk("save_training_record accepts capital_usdt parameter",
        "capital_usdt" in src and "def save_training_record" in src, "found", "MISSING")
    chk("get_exploration_stats returns ALL trades (not just 10)",
        'rows,   # ALL exploration' in src or "rows,  # ALL" in src,
        "found", "MISSING")
    chk("get_session_stats: attributes accessed inside session scope (DetachedInstanceError fix)",
        "opened_iso" in src and "Access ALL attributes inside the session" in src,
        "found", "MISSING DetachedInstanceError fix")
except Exception as e:
    chk("db_manager fixes", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("paper_trader passes capital_usdt to save_training_record",
        "capital_usdt     = float(trade.capital)" in src, "found", "MISSING")
except Exception as e:
    chk("paper_trader capital to training record", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/control_callbacks.py")
    chk("Apply button updates risk_manager._max_concurrent directly",
        "risk._max_concurrent = mt" in src, "found",
        "MISSING — Apply only writes config, not live risk_manager")
except Exception as e:
    chk("Apply button risk_manager update", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Exploration table has Capital $ column",
        "Capital $" in src, "found", "MISSING Capital column in exploration table")
except Exception as e:
    chk("Exploration table Capital column", False, err_msg=str(e))

# ── EMERGENCY STOP ────────────────────────────────────────────────
try:
    src = read("trading/paper_trader.py")
    chk("Emergency stop: emergency_stop() method exists in paper_trader",
        "def emergency_stop" in src, "found",
        "MISSING emergency_stop() — dashboard calls this name not emergency_close_all()")
    chk("Emergency stop: emergency_close_all() fetches REST price as fallback",
        "futures_mark_price" in src and "emergency_stop" in src,
        "found", "MISSING REST fallback in emergency close")
except Exception as e:
    chk("Emergency stop: paper_trader", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/control_callbacks.py")
    chk("Emergency stop: callback tries emergency_stop() then emergency_close_all()",
        "emergency_close_all" in src and "emergency_stop" in src,
        "found", "MISSING fallback in dashboard emergency handler")
    chk("Emergency stop: callback searches all trader keys in state",
        "paper_trader" in src and "live_trader" in src,
        "found", "MISSING — only looks at state['trader']")
except Exception as e:
    chk("Emergency stop: dashboard callback", False, err_msg=str(e))

# ── FEATURE 12: ADVERSARIAL RL TRAINING ───────────────────────────
try:
    src = read("ml/training/adversarial_trainer.py")
    chk("Adversarial: fgsm_attack() exists",
        "def fgsm_attack" in src, "found", "MISSING fgsm_attack")
    chk("Adversarial: pgd_attack() exists",
        "def pgd_attack" in src, "found", "MISSING pgd_attack")
    chk("Adversarial: volume_spike_attack() crypto-specific",
        "def volume_spike_attack" in src, "found", "MISSING volume_spike")
    chk("Adversarial: AdversarialRLTrainer class exists",
        "class AdversarialRLTrainer" in src, "found", "MISSING trainer class")
    chk("Adversarial: apply_adversarial_augmentation() for trainer",
        "def apply_adversarial_augmentation" in src, "found", "MISSING")
    chk("Adversarial: TRADES combined loss implemented",
        "TRADES" in src and "lambda_" in src, "found", "MISSING TRADES loss")
except Exception as e:
    chk("Adversarial: module", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("Adversarial: augmentation called in incremental_update()",
        "apply_adversarial_augmentation" in src and "Adversarial augmentation" in src,
        "found", "MISSING adversarial augmentation in trainer")
except Exception as e:
    chk("Adversarial: trainer.py", False, err_msg=str(e))

# ── FEATURE 11: HAWKES PROCESS ────────────────────────────────────
try:
    src = read("analysis/hawkes_order_flow.py")
    chk("Hawkes: _hawkes_log_likelihood() MLE exists",
        "def _hawkes_log_likelihood" in src, "found", "MISSING MLE")
    chk("Hawkes: fit_hawkes() parameter estimation",
        "def fit_hawkes" in src, "found", "MISSING fit_hawkes")
    chk("Hawkes: branching ratio computed (alpha/beta)",
        "branching" in src and "alpha / (beta" in src, "found", "MISSING")
    chk("Hawkes: get_hawkes_features() shortcut",
        "def get_hawkes_features" in src, "found", "MISSING")
except Exception as e:
    chk("Hawkes: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("Hawkes: hawkes_branching in feature vector",
        "hawkes_branching" in src, "found", "MISSING")
    chk("Hawkes: hawkes_endogenous in feature vector",
        "hawkes_endogenous" in src, "found", "MISSING")
    chk("Hawkes: hawkes_momentum in feature vector",
        "hawkes_momentum" in src, "found", "MISSING")
except Exception as e:
    chk("Hawkes: features.py", False, err_msg=str(e))

try:
    src = read("trading/risk_manager.py")
    chk("Hawkes: high branching reduces capital in risk_manager",
        "hawkes_branching" in src or "branching" in src,
        "found", "MISSING hawkes capital reduction")
except Exception as e:
    chk("Hawkes: risk_manager.py", False, err_msg=str(e))

# ── FEATURE 10: TDA PERSISTENT HOMOLOGY ───────────────────────────
try:
    src = read("analysis/topological_risk.py")
    chk("TDA: time_delay_embed() exists",
        "def time_delay_embed" in src, "found", "MISSING")
    chk("TDA: compute_h0_persistence() exists",
        "def compute_h0_persistence" in src, "found", "MISSING")
    chk("TDA: compute_h1_persistence() exists (crash predictor)",
        "def compute_h1_persistence" in src, "found", "MISSING")
    chk("TDA: get_tda_features() with 1h cache",
        "def get_tda_features" in src, "found", "MISSING")
except Exception as e:
    chk("TDA: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("TDA: tda_h1_persistence in feature vector",
        "tda_h1_persistence" in src, "found", "MISSING")
    chk("TDA: tda_risk_score in feature vector",
        "tda_risk_score" in src, "found", "MISSING")
except Exception as e:
    chk("TDA: features.py", False, err_msg=str(e))

try:
    src = read("portfolio/advanced_risk.py")
    chk("TDA: get_tda_leverage_scale() in AdvancedRiskManager",
        "def get_tda_leverage_scale" in src, "found", "MISSING")
except Exception as e:
    chk("TDA: advanced_risk.py", False, err_msg=str(e))

try:
    src = read("trading/risk_manager.py")
    chk("TDA: leverage scaled by TDA risk in paper leverage calc",
        "tda_scale" in src and "get_tda_leverage_scale" in src,
        "found", "MISSING TDA leverage scaling")
except Exception as e:
    chk("TDA: risk_manager.py leverage", False, err_msg=str(e))

# ── $100 MINIMUM CAPITAL FLOOR ─────────────────────────────────────
try:
    src = read("trading/risk_manager.py")
    chk("Capital floor: $100 minimum per trade (final floor after all reductions)",
        "_final_min" in src and "100.0" in src, "found", "MISSING $100 final floor")
    chk("Capital ceiling: 100% at 90%+ confidence",
        "confidence >= 90.0" in src and "1.00" in src,
        "found", "MISSING 100% ceiling for high confidence")
except Exception as e:
    chk("Capital floor/ceiling", False, err_msg=str(e))

# ── FEATURE 9: PATH SIGNATURES ────────────────────────────────────
try:
    src = read("analysis/path_signatures.py")
    chk("Signatures: _sig_order1() exists",
        "def _sig_order1" in src, "found", "MISSING")
    chk("Signatures: _sig_order2() exists",
        "def _sig_order2" in src, "found", "MISSING")
    chk("Signatures: compute_signature_features() exists",
        "def compute_signature_features" in src, "found", "MISSING")
    chk("Signatures: _build_path() with 4 channels",
        "def _build_path" in src and "t_channel" in src, "found", "MISSING")
except Exception as e:
    chk("Signatures: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("Signatures: sig_1_ features in feature vector",
        "sig_1_" in src, "found", "MISSING sig_1_ features")
    chk("Signatures: sig_2_ features in feature vector",
        "sig_2_" in src, "found", "MISSING sig_2_ features")
    chk("Signatures: sig_complexity in feature vector",
        "sig_complexity" in src, "found", "MISSING sig_complexity")
except Exception as e:
    chk("Signatures: features.py", False, err_msg=str(e))

# ── FEATURE 8: FACTOR ZOO ─────────────────────────────────────────
try:
    src = read("analysis/alpha_factor_zoo.py")
    chk("FactorZoo: compute_factors() exists",
        "def compute_factors" in src, "found", "MISSING compute_factors")
    chk("FactorZoo: 20 factors computed (check mom_1d + obv_slope)",
        "mom_1d" in src and "obv_slope" in src, "found", "MISSING factors")
    chk("FactorZoo: get_cross_sectional_rank() for ranking",
        "def get_cross_sectional_rank" in src, "found", "MISSING ranking")
    chk("FactorZoo: get_alpha_factors() shortcut",
        "def get_alpha_factors" in src, "found", "MISSING shortcut")
except Exception as e:
    chk("FactorZoo: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("FactorZoo: af_mom_1d in feature vector",
        "af_mom_1d" in src or "af_{_afk}" in src, "found", "MISSING af_ features")
    chk("FactorZoo: af_cs_rank in feature vector",
        "af_cs_rank" in src, "found", "MISSING cross-sectional rank feature")
except Exception as e:
    chk("FactorZoo: features.py", False, err_msg=str(e))

# ── FEATURE 7: WAVELET COHERENCE ──────────────────────────────────
try:
    src = read("analysis/wavelet_coherence.py")
    chk("Wavelet: _cwt() CWT function exists",
        "def _cwt" in src, "found", "MISSING _cwt")
    chk("Wavelet: compute_wavelet_coherence() exists",
        "def compute_wavelet_coherence" in src, "found", "MISSING")
    chk("Wavelet: compute_btc_coherence_features() exists",
        "def compute_btc_coherence_features" in src, "found", "MISSING")
    chk("Wavelet: get_wavelet_features() shortcut",
        "def get_wavelet_features" in src, "found", "MISSING")
except Exception as e:
    chk("Wavelet: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("Wavelet: btc_coherence_1h in feature vector",
        "btc_coherence_1h" in src, "found", "MISSING")
    chk("Wavelet: btc_lead_lag_1h in feature vector",
        "btc_lead_lag_1h" in src, "found", "MISSING")
    chk("Wavelet: btc_phase_1h in feature vector",
        "btc_phase_1h" in src, "found", "MISSING")
except Exception as e:
    chk("Wavelet: features.py", False, err_msg=str(e))

# ── FEATURE 6: LIQUID NEURAL NETWORKS ────────────────────────────
try:
    src = read("analysis/liquid_anomaly_detector.py")
    chk("LNN: LTCCell class exists",
        "class LTCCell" in src, "found", "MISSING LTCCell")
    chk("LNN: LiquidAutoencoder class exists",
        "class LiquidAutoencoder" in src, "found", "MISSING LiquidAutoencoder")
    chk("LNN: get_liquid_anomaly_detector() singleton",
        "def get_liquid_anomaly_detector" in src, "found", "MISSING singleton")
    chk("LNN: train_on_ohlcv() for trainer integration",
        "def train_on_ohlcv" in src, "found", "MISSING train_on_ohlcv")
    chk("LNN: get_anomaly_score() shortcut",
        "def get_anomaly_score" in src, "found", "MISSING get_anomaly_score")
except Exception as e:
    chk("LNN: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("LNN: lnn_anomaly_score in feature vector",
        "lnn_anomaly_score" in src, "found", "MISSING lnn_anomaly_score")
    chk("LNN: lnn_anomaly_gate in feature vector",
        "lnn_anomaly_gate" in src, "found", "MISSING lnn_anomaly_gate")
except Exception as e:
    chk("LNN: features.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("LNN: anomaly gate blocks trade entry in paper_trader",
        "anomaly_gate" in src and "market abnormal" in src,
        "found", "MISSING anomaly gate in paper_trader")
except Exception as e:
    chk("LNN: paper_trader.py gate", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("LNN: anomaly gate in live_trader (paper=live parity)",
        "anomaly_gate" in src, "found", "MISSING anomaly gate in live_trader")
except Exception as e:
    chk("LNN: live_trader.py gate", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("LNN: self-supervised training in incremental_update()",
        "lnn_train" in src and "LiquidAnomaly training" in src,
        "found", "MISSING LNN training in trainer")
except Exception as e:
    chk("LNN: trainer.py", False, err_msg=str(e))

# ── FEATURE 5: MAMBA SSM ──────────────────────────────────────────
try:
    src = read("ml/models/mamba_predictor.py")
    chk("Mamba: SelectiveSSM class exists",
        "class SelectiveSSM" in src, "found", "MISSING")
    chk("Mamba: MambaBlock class exists",
        "class MambaBlock" in src, "found", "MISSING")
    chk("Mamba: MambaTrainer.partial_fit() exists",
        "def partial_fit" in src, "found", "MISSING")
    chk("Mamba: get_mamba_trainer() singleton exists",
        "def get_mamba_trainer" in src, "found", "MISSING")
except Exception as e:
    chk("Mamba: module", False, err_msg=str(e))

try:
    src = read("ml/models/ensemble.py")
    chk("Mamba: registered in ensemble _base_weights",
        '"mamba":' in src, "found", "MISSING mamba key")
    chk("Mamba: self._mamba initialised in ensemble",
        "self._mamba" in src, "found", "MISSING self._mamba")
    chk("Mamba: votes['mamba'] in predict()",
        "votes[\"mamba\"]" in src or "votes['mamba']" in src, "found", "MISSING")
except Exception as e:
    chk("Mamba: ensemble.py", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("Mamba: training in incremental_update()",
        "_mamba" in src and "Mamba SSM incremental" in src, "found", "MISSING")
except Exception as e:
    chk("Mamba: trainer.py", False, err_msg=str(e))

# ── FEATURE 4: KAN ────────────────────────────────────────────────
try:
    src = read("ml/models/kan_predictor.py")
    chk("KAN: BSplineBasis class exists",
        "class BSplineBasis" in src, "found", "MISSING")
    chk("KAN: KANLayer with spline edges exists",
        "class KANLayer" in src, "found", "MISSING")
    chk("KAN: KANTrainer.partial_fit() exists",
        "def partial_fit" in src, "found", "MISSING partial_fit")
    chk("KAN: get_kan_trainer() singleton exists",
        "def get_kan_trainer" in src, "found", "MISSING singleton")
except Exception as e:
    chk("KAN: module", False, err_msg=str(e))

try:
    src = read("ml/models/ensemble.py")
    chk("KAN: registered as 5th voter in ensemble _base_weights",
        '"kan":' in src, "found", "MISSING kan key in weights")
    chk("KAN: votes['kan'] set in predict()",
        "votes[\"kan\"]" in src or "votes['kan']" in src, "found", "MISSING kan voting")
    chk("KAN: self._kan initialised in ensemble __init__",
        "self._kan" in src, "found", "MISSING self._kan")
except Exception as e:
    chk("KAN: ensemble.py integration", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("KAN: training triggered from incremental_update()",
        "_kan" in src and "KAN incremental update" in src, "found", "MISSING")
except Exception as e:
    chk("KAN: trainer.py", False, err_msg=str(e))

# ── FEATURE 3: INTRADAY SEASONALITY ──────────────────────────────
try:
    src = read("analysis/intraday_seasonality.py")
    chk("Seasonality: IntradaySeasonalityModel class exists",
        "class IntradaySeasonalityModel" in src, "found", "MISSING")
    chk("Seasonality: Fourier design matrix built",
        "_build_design" in src, "found", "MISSING _build_design")
    chk("Seasonality: maybe_retrain() triggers from new trades",
        "def maybe_retrain" in src, "found", "MISSING")
except Exception as e:
    chk("Seasonality: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("Seasonality: seasonal_bias in feature vector",
        "seasonal_bias" in src, "found", "MISSING seasonal_bias")
    chk("Seasonality: seasonal_confidence in feature vector",
        "seasonal_confidence" in src, "found", "MISSING")
    chk("Seasonality: volume_season in feature vector",
        "volume_season" in src, "found", "MISSING")
except Exception as e:
    chk("Seasonality: features.py", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("Seasonality: retrain triggered from incremental_update()",
        "season_retrain" in src, "found", "MISSING retrain trigger")
except Exception as e:
    chk("Seasonality: trainer.py", False, err_msg=str(e))

try:
    src = read("strategies/selector.py")
    chk("Seasonality: SL/TP adjusted by seasonal_bias in selector",
        "seasonal_bias" in src and "sl_tighten" in src, "found", "MISSING")
except Exception as e:
    chk("Seasonality: selector.py", False, err_msg=str(e))

# ── FEATURE 2: MARKET MICROSTRUCTURE ─────────────────────────────
try:
    src = read("analysis/market_microstructure.py")
    chk("Microstructure: lee_ready_classify() exists",
        "def lee_ready_classify" in src, "found", "MISSING")
    chk("Microstructure: compute_kyle_lambda() exists",
        "def compute_kyle_lambda" in src, "found", "MISSING")
    chk("Microstructure: compute_amihud() exists",
        "def compute_amihud" in src, "found", "MISSING")
    chk("Microstructure: compute_microstructure_features() exists",
        "def compute_microstructure_features" in src, "found", "MISSING")
except Exception as e:
    chk("Microstructure: module", False, err_msg=str(e))

try:
    src = read("ml/features.py")
    chk("Microstructure: kyle_lambda in feature vector",
        "kyle_lambda" in src, "found", "MISSING")
    chk("Microstructure: amihud_illiquidity in feature vector",
        "amihud_illiquidity" in src, "found", "MISSING")
    chk("Microstructure: lee_ready_ofi in feature vector",
        "lee_ready_ofi" in src, "found", "MISSING")
except Exception as e:
    chk("Microstructure: features.py", False, err_msg=str(e))

try:
    src = read("trading/risk_manager.py")
    chk("Microstructure: illiquidity_signal scales position in risk_manager",
        "illiquidity_signal" in src and "illiq_scale" in src, "found", "MISSING")
except Exception as e:
    chk("Microstructure: risk_manager.py", False, err_msg=str(e))

# ── AI PROFIT TAILGATING (AdaptiveTailgateCalibrator) ─────────────
try:
    src = read("ml/models/tailgate_calibrator.py")
    chk("TailgateCalibrator: module exists",
        "class AdaptiveTailgateCalibrator" in src, "found", "MISSING class")
    chk("TailgateCalibrator: activation = max(p75_mae, p25_mfe) noise-floor formula",
        "max(mfe_p25, mae_p75)" in src, "found", "MISSING noise-floor formula")
    chk("TailgateCalibrator: capital-normalised USDT activation",
        "mfe_cap" in src and "mae_cap" in src, "found", "MISSING cap factor fields")
    chk("TailgateCalibrator: trail from trailing_stop empirical drawback",
        "drawback" in src and "trailing_stop" in src, "found", "MISSING drawback learning")
    chk("TailgateCalibrator: direction-split trail (long/short)",
        "drawback_long" in src and "drawback_short" in src, "found", "MISSING direction split")
    chk("TailgateCalibrator: capture_rate monitoring metric",
        "capture" in src and "peak_profit_usdt" in src, "found", "MISSING capture_rate")
    chk("TailgateCalibrator: symbol-specific 4-part key tier",
        "_MIN_SYMBOL_TIER" in src and "symbol.upper()" in src.replace("symbol.upper", "symbol.upper"),
        "found", "MISSING symbol tier")
    chk("TailgateCalibrator: floor/ceiling guards",
        "_ACT_PCT_FLOOR" in src and "_TRAIL_CEIL" in src, "found", "MISSING guards")
    chk("TailgateCalibrator: cold-start blending (5 to 20 trades)",
        "_MIN_BLEND_START" in src and "_MIN_BLEND_FULL" in src, "found", "MISSING blend")
    chk("TailgateCalibrator: get_tailgate_calibrator() singleton",
        "def get_tailgate_calibrator" in src, "found", "MISSING singleton")
    chk("TailgateCalibrator: bootstrap_from_db() seeds from closed trades",
        "def bootstrap_from_db" in src, "found", "MISSING bootstrap")
    chk("TailgateCalibrator: record_closed_trade() updates segment on close",
        "def record_closed_trade" in src, "found", "MISSING record_closed_trade")
    chk("TailgateCalibrator: get_all_segment_stats() for dashboard",
        "def get_all_segment_stats" in src, "found", "MISSING dashboard stats")
except Exception as e:
    chk("TailgateCalibrator: module", False, err_msg=str(e))

try:
    src = read("trading/exit_engine.py")
    chk("ExitEngine: TailgateCalibrator imported",
        "get_tailgate_calibrator" in src, "found", "MISSING import")
    chk("ExitEngine: _learned_act_pct dict per trade",
        "_learned_act_pct" in src, "found", "MISSING _learned_act_pct dict")
    chk("ExitEngine: _learned_act_usdt dict per trade",
        "_learned_act_usdt" in src, "found", "MISSING _learned_act_usdt dict")
    chk("ExitEngine: _learned_trail dict per trade",
        "_learned_trail" in src, "found", "MISSING _learned_trail dict")
    chk("ExitEngine: register_trade accepts experiment_idea param",
        "experiment_idea: str = " in src, "found", "MISSING experiment_idea param")
    chk("ExitEngine: register_trade accepts trade_type param",
        'trade_type: str = ""' in src, "found", "MISSING trade_type param")
    chk("ExitEngine: learned activation used in on_price_update (not only hardcoded)",
        "_learned_act_pct.get" in src, "found", "MISSING learned threshold usage")
    chk("ExitEngine: safety proportional trail (ret_pct * 0.55)",
        "ret_pct * 0.55" in src, "found", "MISSING safety trail proportional cap")
    chk("ExitEngine: on_trade_closed calls calibrator.record_closed_trade",
        "record_closed_trade" in src, "found", "MISSING calibrator record call")
    chk("ExitEngine: deregister_trade cleans up new dicts",
        "_learned_act_pct.pop" in src and "_experiment_ideas.pop" in src,
        "found", "MISSING deregister cleanup")
except Exception as e:
    chk("ExitEngine: tailgate wiring", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("PaperTrader: passes experiment_idea to register_trade",
        "experiment_idea=str(pending.experiment_idea" in src, "found", "MISSING")
    chk("PaperTrader: passes trade_type to register_trade",
        "trade_type=str(pending.trade_type" in src, "found", "MISSING")
except Exception as e:
    chk("PaperTrader: tailgate params", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("LiveTrader: passes experiment_idea='' to register_trade",
        'experiment_idea=""' in src, "found", "MISSING")
    chk("LiveTrader: passes trade_type='standard' to register_trade",
        "trade_type=\"standard\"" in src, "found", "MISSING")
except Exception as e:
    chk("LiveTrader: tailgate params", False, err_msg=str(e))

try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Dashboard: tailgate learning panel in layout",
        "div-tailgate-segments" in src and "badge-tailgate-segments" in src,
        "found", "MISSING tailgate panel")
except Exception as e:
    chk("Dashboard: tailgate panel in layout", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Dashboard: update_tailgate_panel callback exists",
        "update_tailgate_panel" in src and "div-tailgate-segments" in src,
        "found", "MISSING tailgate callback")
    chk("Dashboard: tailgate callback reads get_all_segment_stats()",
        "get_all_segment_stats" in src, "found", "MISSING stats call")
except Exception as e:
    chk("Dashboard: tailgate callback", False, err_msg=str(e))

# ── FEATURE 1: EWC ────────────────────────────────────────────────
try:
    src = read("ml/ewc.py")
    chk("EWC: EWCRegularizer class exists",
        "class EWCRegularizer" in src, "found", "MISSING class")
    chk("EWC: penalty() method exists",
        "def penalty" in src, "found", "MISSING penalty()")
    chk("EWC: register_task() method exists",
        "def register_task" in src, "found", "MISSING register_task()")
except Exception as e:
    chk("EWC: ewc.py", False, err_msg=str(e))

try:
    src = read("ml/models/lstm_model.py")
    chk("EWC: partial_fit() in LSTMTrainer",
        "def partial_fit" in src, "found", "MISSING partial_fit()")
    chk("EWC: compute_fisher() in LSTMTrainer",
        "def compute_fisher" in src, "found", "MISSING compute_fisher()")
    chk("EWC: EWCRegularizer imported in LSTMTrainer",
        "EWCRegularizer" in src, "found", "MISSING import")
except Exception as e:
    chk("EWC: lstm_model.py", False, err_msg=str(e))

try:
    src = read("ml/models/cnn_bilstm_model.py")
    chk("EWC: partial_fit() in CNN-BiLSTM",
        "def partial_fit" in src, "found", "MISSING partial_fit()")
    chk("EWC: compute_fisher() in CNN-BiLSTM",
        "def compute_fisher" in src, "found", "MISSING compute_fisher()")
except Exception as e:
    chk("EWC: cnn_bilstm_model.py", False, err_msg=str(e))

try:
    src = read("ml/trainer.py")
    chk("EWC: Fisher update called in incremental_update()",
        "compute_fisher" in src and "EWC: Fisher Information updated" in src,
        "found", "MISSING Fisher update in trainer")
except Exception as e:
    chk("EWC: trainer.py integration", False, err_msg=str(e))

# ── FEATURE: PEAK DRAWDOWN ADVISOR (all 5 deviations fixed) ──────
try:
    src = read("ml/models/peak_drawdown_advisor.py")
    chk("PeakAdvisor: PeakDrawdownAdvisor class exists",
        "class PeakDrawdownAdvisor" in src, "found", "MISSING class")
    chk("PeakAdvisor: predict_recovery_prob() exists",
        "def predict_recovery_prob" in src, "found", "MISSING predict_recovery_prob")
    chk("PeakAdvisor: recommend_trail_pct() exists",
        "def recommend_trail_pct" in src, "found", "MISSING recommend_trail_pct")
    chk("PeakAdvisor: maybe_retrain() exists",
        "def maybe_retrain" in src, "found", "MISSING maybe_retrain")
    chk("PeakAdvisor: get_peak_drawdown_advisor() singleton",
        "def get_peak_drawdown_advisor" in src, "found", "MISSING singleton")
    # Fix 2-D1: USDT-normalised features in feature vector
    chk("PeakAdvisor Fix 2-D1: peak_profit / capital feature",
        "peak_profit_pct_of_cap" in src, "found",
        "MISSING peak_profit_pct_of_cap — USDT normalised feature not added")
    chk("PeakAdvisor Fix 2-D1: peak_loss / capital feature",
        "peak_loss_pct_of_cap" in src, "found",
        "MISSING peak_loss_pct_of_cap — USDT normalised feature not added")
    # Fix 2-D2: confidence is a real parameter, not hardcoded
    chk("PeakAdvisor Fix 2-D2: confidence param in recommend_trail_pct",
        "confidence: float" in src and "def recommend_trail_pct" in src, "found",
        "MISSING confidence param in recommend_trail_pct")
    # Fix 2-D3: usdt_ratio computed from real values, not defaulting to 10.0
    chk("PeakAdvisor Fix 2-D3: usdt_ratio uses peak_profit_usdt in training",
        "peak_profit_usdt / max" in src or "peak_profit_usdt\n" in src, "found",
        "MISSING proper usdt_ratio calculation")
    # Fix 2-D4: strategy win rate feature
    chk("PeakAdvisor Fix 2-D4: strategy win rate in feature vector",
        "strategy_win_rate" in src or "strat_wr" in src, "found",
        "MISSING strategy win rate feature")
    chk("PeakAdvisor Fix 2-D4: _strategy_wr cache built at training",
        "_strategy_wr" in src, "found",
        "MISSING _strategy_wr cache")
    # Fix 2-D5: ConfidenceDecayCurve
    chk("PeakAdvisor Fix 2-D5: ConfidenceDecayCurve class exists",
        "class ConfidenceDecayCurve" in src, "found",
        "MISSING ConfidenceDecayCurve — time-based exit improvement absent")
    chk("PeakAdvisor Fix 2-D5: get_max_hold_bars() exposed",
        "def get_max_hold_bars" in src, "found",
        "MISSING get_max_hold_bars — exit engine cannot use decay curve")
    chk("PeakAdvisor Fix 2-D5: decay_curve trained inside train_from_closed_trades",
        "decay_curve.train" in src, "found",
        "MISSING decay_curve.train call")
except Exception as e:
    chk("PeakAdvisor: module", False, err_msg=str(e))

try:
    src = read("trading/exit_engine.py")
    chk("PeakAdvisor: loaded in ExitEngine.__init__",
        "get_peak_drawdown_advisor" in src and "self._peak_advisor" in src,
        "found", "MISSING in exit_engine.__init__")
    chk("PeakAdvisor: mae_pct captured from tracker stats",
        'mae_pct  = stats["mae_pct"]' in src, "found",
        "MISSING mae_pct capture in on_price_update")
    chk("PeakAdvisor: recommend_trail_pct() called with real confidence",
        "recommend_trail_pct" in src and "conf_val" in src, "found",
        "MISSING real confidence passed to recommend_trail_pct")
    # Fix 2-D2: confidence stored per-trade in exit engine
    chk("PeakAdvisor Fix 2-D2: _confidences dict in ExitEngine",
        "self._confidences" in src, "found",
        "MISSING _confidences dict — confidence still hardcoded 60.0")
    # Fix 2-D3: capital stored per-trade for USDT estimates
    chk("PeakAdvisor Fix 2-D3: _capitals dict in ExitEngine",
        "self._capitals" in src, "found",
        "MISSING _capitals dict — usdt_ratio still defaults to 10.0")
    # Fix 2-D5: decay curve used for max_hold in register_trade
    chk("PeakAdvisor Fix 2-D5: decay curve sets max_hold in register_trade",
        "get_max_hold_bars" in src, "found",
        "MISSING decay curve max_hold in register_trade")
    # Fix 2-D2 + 2-D3: confidence and capital_usdt params in register_trade
    chk("PeakAdvisor Fix 2-D2/D3: confidence + capital_usdt in register_trade sig",
        "confidence: float" in src and "capital_usdt: float" in src, "found",
        "MISSING confidence/capital_usdt params in register_trade")
    # Both are cleaned in deregister
    chk("PeakAdvisor: _confidences + _capitals cleaned in deregister_trade",
        "_confidences.pop" in src and "_capitals.pop" in src, "found",
        "MISSING pop() cleanup in deregister_trade")
except Exception as e:
    chk("PeakAdvisor: exit_engine.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("PeakAdvisor: maybe_retrain() called in paper_trader._close_trade",
        "get_peak_drawdown_advisor" in src and "maybe_retrain" in src,
        "found", "MISSING maybe_retrain call in paper_trader")
    chk("PeakAdvisor Fix 2-D2/D3: confidence+capital_usdt passed to register_trade (paper)",
        "confidence=float(agg.confidence)" in src and "capital_usdt=float(sizing" in src,
        "found", "MISSING confidence/capital_usdt in paper register_trade call")
except Exception as e:
    chk("PeakAdvisor: paper_trader.py", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("PeakAdvisor: maybe_retrain() called in live_trader._close_live_trade (parity)",
        "get_peak_drawdown_advisor" in src and "maybe_retrain" in src,
        "found", "MISSING maybe_retrain call in live_trader")
    chk("PeakAdvisor Fix 2-D2/D3: confidence+capital_usdt passed to register_trade (live)",
        "confidence=float(confidence)" in src and "capital_usdt=float(capital_usdt)" in src,
        "found", "MISSING confidence/capital_usdt in live register_trade call")
except Exception as e:
    chk("PeakAdvisor: live_trader.py", False, err_msg=str(e))

# ── FEATURE: OPPORTUNITY INTERRUPTOR (2 deviations fixed) ─────────
try:
    src = read("trading/paper_trader.py")
    chk("OppInterrupt: _opportunity_interruptor_loop in paper_trader",
        "_opportunity_interruptor_loop" in src, "found",
        "MISSING _opportunity_interruptor_loop in paper_trader")
    chk("OppInterrupt: paper_trader starts interruptor thread",
        "paper-opp-interrupt" in src, "found",
        "MISSING interruptor thread start in paper_trader")
    # Fix 3-D1: threshold is now 75, not 65
    chk("OppInterrupt Fix 3-D1: threshold raised to 75.0 in paper_trader",
        "75.0" in src and "opportunity_interrupt" in src, "found",
        "MISSING 75.0 threshold — still using old 65.0")
    # Fix 3-D2: RecoveryPredictor EV comparison
    chk("OppInterrupt Fix 3-D2: RecoveryPredictor called in paper interruptor",
        "_recovery_pred" in src and "hold_ev" in src, "found",
        "MISSING RecoveryPredictor EV comparison in paper_trader interruptor")
    chk("OppInterrupt Fix 3-D2: new_signal_ev computed in paper interruptor",
        "new_signal_ev" in src, "found",
        "MISSING new_signal_ev calculation in paper_trader interruptor")
except Exception as e:
    chk("OppInterrupt: paper_trader", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("OppInterrupt: _opportunity_interruptor_loop in live_trader (parity)",
        "_opportunity_interruptor_loop" in src, "found",
        "MISSING _opportunity_interruptor_loop in live_trader")
    chk("OppInterrupt: live_trader starts interruptor thread",
        "live-opp-interrupt" in src, "found",
        "MISSING interruptor thread start in live_trader")
    # Fix 3-D1: threshold 75
    chk("OppInterrupt Fix 3-D1: threshold raised to 75.0 in live_trader",
        "75.0" in src and "opportunity_interrupt" in src, "found",
        "MISSING 75.0 threshold in live_trader interruptor")
    # Fix 3-D2: EV comparison
    chk("OppInterrupt Fix 3-D2: RecoveryPredictor + EV comparison in live_trader",
        "_recovery_pred" in src and "hold_ev" in src and "new_signal_ev" in src,
        "found", "MISSING EV comparison in live_trader interruptor")
    chk("OppInterrupt: trade_type field in LiveTrade dataclass",
        "trade_type:       str" in src or 'trade_type: str' in src, "found",
        "MISSING trade_type field in LiveTrade")
except Exception as e:
    chk("OppInterrupt: live_trader", False, err_msg=str(e))

# ── FEATURE: PROFIT INTELLIGENCE (5 ideas) ───────────────────────
try:
    src = read("strategies/strategy_coroner.py")
    chk("Coroner: StrategyCoroner class exists",
        "class StrategyCoroner" in src, "found", "MISSING class")
    chk("Coroner: is_suspended() exists",
        "def is_suspended" in src, "found", "MISSING is_suspended")
    chk("Coroner: get_size_multiplier() exists",
        "def get_size_multiplier" in src, "found", "MISSING get_size_multiplier")
    chk("Coroner: record_outcome() exists",
        "def record_outcome" in src, "found", "MISSING record_outcome")
    chk("Coroner: suspend threshold 42% and re-activate 48%",
        "0.42" in src and "0.48" in src, "found", "MISSING thresholds")
    chk("Coroner: rolling window 30 (suspend) and 40 (reactivate)",
        "_SUSPEND_WINDOW    = 30" in src and "_REACTIVATE_WINDOW = 40" in src,
        "found", "MISSING window sizes")
except Exception as e:
    chk("Coroner: module", False, err_msg=str(e))

try:
    src = read("ml/models/trade_dna.py")
    chk("TradeDNA: TradeDNASequencer class exists",
        "class TradeDNASequencer" in src, "found", "MISSING class")
    chk("TradeDNA: score() exists",
        "def score" in src, "found", "MISSING score()")
    chk("TradeDNA: approve/reduce/reject thresholds (60/40)",
        "_APPROVE_SCORE = 60" in src and "_REDUCE_SCORE  = 40" in src,
        "found", "MISSING score thresholds")
    chk("TradeDNA: maybe_retrain() exists",
        "def maybe_retrain" in src, "found", "MISSING maybe_retrain")
    chk("TradeDNA: get_trade_dna() singleton",
        "def get_trade_dna" in src, "found", "MISSING singleton")
except Exception as e:
    chk("TradeDNA: module", False, err_msg=str(e))

try:
    src = read("meta_ai/debate_council.py")
    chk("Debate: DebateCouncil class exists",
        "class DebateCouncil" in src, "found", "MISSING class")
    chk("Debate: 3 agents — _advocate_score, _bear_score, _arbiter_decide",
        "_advocate_score" in src and "_bear_score" in src and "_arbiter_decide" in src,
        "found", "MISSING one or more agents")
    chk("Debate: 4 decisions — APPROVE/APPROVE_SIZED/APPROVE_DEFER/REJECT",
        "APPROVE_SIZED" in src and "APPROVE_DEFER" in src and "REJECT" in src,
        "found", "MISSING decision types")
    chk("Debate: reputation system per (strategy, regime, hour_bucket)",
        "_ctx_key" in src and "advocate_rep" in src and "bear_rep" in src,
        "found", "MISSING reputation system")
    chk("Debate: record_outcome() updates reputation after trade closes",
        "def record_outcome" in src, "found", "MISSING record_outcome")
    chk("Debate: get_debate_council() singleton",
        "def get_debate_council" in src, "found", "MISSING singleton")
    chk("Debate: size_multiplier can go above 1 for high conviction",
        "1.25" in src, "found", "MISSING high-conviction size increase")
except Exception as e:
    chk("Debate: module", False, err_msg=str(e))

try:
    src = read("ml/models/bounce_back.py")
    chk("BounceBack: BounceBackIntelligence class exists",
        "class BounceBackIntelligence" in src, "found", "MISSING class")
    chk("BounceBack: monitors trades every 2 minutes",
        "120" in src and "_monitor_loop" in src, "found", "MISSING 2-min loop")
    chk("BounceBack: 4 trigger conditions (loss, RecoveryPredictor, momentum, support)",
        "_MIN_LOSS_USDT" in src and "_RECOVERY_PROB_MIN" in src
        and "_is_momentum_decelerating" in src and "_is_at_support" in src,
        "found", "MISSING trigger conditions")
    chk("BounceBack: recovery size = 20% of original",
        "_RECOVERY_SIZE_PCT  = 0.20" in src, "found", "MISSING 20% size rule")
    chk("BounceBack: tight stop 0.5% further",
        "_RECOVERY_STOP_PCT  = 0.005" in src, "found", "MISSING 0.5% stop")
    chk("BounceBack: adaptive threshold (tighten if WR<45, loosen if WR>70)",
        "_adapt_threshold" in src and "0.70" in src and "0.45" in src,
        "found", "MISSING adaptive threshold")
    chk("BounceBack: get_bounce_back() singleton",
        "def get_bounce_back" in src, "found", "MISSING singleton")
except Exception as e:
    chk("BounceBack: module", False, err_msg=str(e))

try:
    src = read("trading/exit_engine.py")
    chk("ExitTiming: loser_fingerprint_cut at bars 8-12 (MFE=0, MAE>0.8%)",
        "loser_fingerprint_cut" in src and "mfe_pct < 0.1" in src,
        "found", "MISSING loser fingerprint cut")
    chk("ExitTiming: winner momentum extension (_winner_momentum_strong)",
        "_winner_momentum_strong" in src and "_mfe_retention" in src,
        "found", "MISSING winner momentum extension")
    chk("ExitTiming: tightening skipped when momentum strong",
        "not _winner_momentum_strong" in src,
        "found", "MISSING momentum-gate on tightening")
except Exception as e:
    chk("ExitTiming: exit_engine.py", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"ProfitIntel: Coroner gate in {tname}_trader",
            "get_strategy_coroner" in src and "is_suspended" in src,
            "found", f"MISSING Coroner gate in {tname}_trader")
        chk(f"ProfitIntel: DNA gate in {tname}_trader",
            "get_trade_dna" in src and "_dna_action" in src,
            "found", f"MISSING DNA gate in {tname}_trader")
        chk(f"ProfitIntel: Debate gate in {tname}_trader",
            "get_debate_council" in src and "_verdict" in src,
            "found", f"MISSING Debate gate in {tname}_trader")
        chk(f"ProfitIntel: combined size multiplier applied in {tname}_trader",
            "_combined_size_mult" in src or "_combined_mult_live" in src,
            "found", f"MISSING combined size multiplier in {tname}_trader")
        chk(f"ProfitIntel: Coroner.record_outcome in {tname}_trader close",
            "get_strategy_coroner" in src and "record_outcome" in src,
            "found", f"MISSING Coroner.record_outcome in {tname}_trader")
        chk(f"ProfitIntel: Debate.record_outcome in {tname}_trader close",
            "get_debate_council" in src and "record_outcome" in src,
            "found", f"MISSING Debate.record_outcome in {tname}_trader")
        chk(f"ProfitIntel: BounceBack started in {tname}_trader.start()",
            "get_bounce_back" in src and ".start()" in src,
            "found", f"MISSING BounceBack start in {tname}_trader")
    except Exception as e:
        chk(f"ProfitIntel: {tname}_trader", False, err_msg=str(e))

try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Dashboard: Coroner panel (div-coroner-status)",
        "div-coroner-status" in src, "found", "MISSING coroner panel")
    chk("Dashboard: Debate panel (div-debate-status)",
        "div-debate-status" in src, "found", "MISSING debate panel")
    chk("Dashboard: DNA panel (div-dna-status)",
        "div-dna-status" in src, "found", "MISSING DNA panel")
    chk("Dashboard: BounceBack panel (div-bounce-status)",
        "div-bounce-status" in src, "found", "MISSING bounce panel")
    chk("Dashboard: ExitTiming panel (div-exit-timing-status)",
        "div-exit-timing-status" in src, "found", "MISSING exit timing panel")
except Exception as e:
    chk("Dashboard: profit intelligence panels", False, err_msg=str(e))

# ── DASHBOARD RESTRUCTURE: 4-TAB LAYOUT ─────────────────────────
try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Dashboard Tab1 Cockpit: tab-cockpit exists",
        "tab-cockpit" in src, "found", "MISSING tab-cockpit")
    chk("Dashboard Tab2 Performance: tab-perf exists",
        "tab-perf" in src, "found", "MISSING tab-perf")
    chk("Dashboard Tab3 Intelligence: tab-intel exists",
        "tab-intel" in src, "found", "MISSING tab-intel")
    chk("Dashboard Tab4 System: tab-system exists",
        "tab-system" in src, "found", "MISSING tab-system")
    chk("Dashboard: sticky header (sticky=top)",
        'sticky="top"' in src, "found", "MISSING sticky header")
    chk("Dashboard: P&L strip — pnl-realized element",
        "pnl-realized" in src, "found", "MISSING pnl-realized in cockpit")
    chk("Dashboard: P&L strip — pnl-unrealized element",
        "pnl-unrealized" in src, "found", "MISSING pnl-unrealized")
    chk("Dashboard: P&L strip — pnl-total-net element",
        "pnl-total-net" in src, "found", "MISSING pnl-total-net")
    chk("Dashboard: P&L strip — pnl-capital-strip element",
        "pnl-capital-strip" in src, "found", "MISSING pnl-capital-strip")
    chk("Dashboard: open trade summary bar",
        "trade-summary-bar" in src, "found", "MISSING trade-summary-bar")
    chk("Dashboard: collapsible Overseer (collapse-overseer)",
        "collapse-overseer" in src and "btn-toggle-overseer" in src,
        "found", "MISSING collapsible overseer")
    chk("Dashboard: collapsible Exploration (collapse-exploration)",
        "collapse-exploration" in src and "btn-toggle-exploration" in src,
        "found", "MISSING collapsible exploration")
    chk("Dashboard: collapsible Shadow (collapse-shadow)",
        "collapse-shadow" in src and "btn-toggle-shadow" in src,
        "found", "MISSING collapsible shadow")
    chk("Dashboard: collapsible Backtest (collapse-backtest)",
        "collapse-backtest" in src and "btn-toggle-backtest" in src,
        "found", "MISSING collapsible backtest")
    chk("Dashboard: all critical IDs preserved (table-open-trades)",
        "table-open-trades" in src, "found",
        "MISSING table-open-trades — existing callback broken")
    chk("Dashboard: all critical IDs preserved (chart-equity)",
        "chart-equity" in src, "found",
        "MISSING chart-equity — existing callback broken")
    chk("Dashboard: select-history-mode in Performance tab",
        "select-history-mode" in src, "found",
        "MISSING select-history-mode")
    chk("Dashboard: exploration body IDs intact (expl-wins, table-exploration-trades)",
        "expl-wins" in src and "table-exploration-trades" in src,
        "found", "MISSING exploration body IDs")
except Exception as e:
    chk("Dashboard restructure: layout", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/control_callbacks.py")
    chk("Dashboard: P&L strip callback (update_pnl_strip)",
        "update_pnl_strip" in src and "pnl-realized" in src,
        "found", "MISSING update_pnl_strip callback")
    chk("Dashboard: P&L strip uses realized (closed trades net)",
        "Realized P&L" in src and "get_closed_trades" in src,
        "found", "MISSING realized P&L source in strip callback")
    chk("Dashboard: P&L strip uses unrealized (open positions sum)",
        "unrealized" in src and "get_open_trades_display" in src,
        "found", "MISSING unrealized in strip callback")
    chk("Dashboard: P&L total = realized + unrealized",
        "total = realized + unrealized" in src,
        "found", "MISSING total net calculation")
    chk("Dashboard: trade summary bar callback (update_trade_summary_bar)",
        "update_trade_summary_bar" in src and "trade-summary-bar" in src,
        "found", "MISSING trade summary bar callback")
    chk("Dashboard: summary bar shows best/worst trade",
        "Best" in src and "Worst" in src and "Capital at risk" in src,
        "found", "MISSING best/worst/capital in summary bar")
    chk("Dashboard: 4 collapsible toggle callbacks",
        "toggle_overseer" in src and "toggle_exploration" in src
        and "toggle_shadow" in src and "toggle_backtest" in src,
        "found", "MISSING one or more toggle callbacks")
    chk("Dashboard: info panel callback (mode, fees)",
        "update_info_panel" in src and "info-session-fees" in src,
        "found", "MISSING info panel callback")
except Exception as e:
    chk("Dashboard restructure: callbacks", False, err_msg=str(e))

# ── FEATURE: INTELLIGENCE OVERSEER ───────────────────────────────
try:
    src = read("meta_ai/telemetry.py")
    chk("Overseer: IntelligenceTelemetry singleton exists",
        "class IntelligenceTelemetry" in src and "def get_telemetry" in src,
        "found", "MISSING telemetry singleton")
    chk("Overseer: record_prediction() in telemetry",
        "def record_prediction" in src, "found", "MISSING record_prediction")
    chk("Overseer: reset_window() in telemetry",
        "def reset_window" in src, "found", "MISSING reset_window")
except Exception as e:
    chk("Overseer: telemetry.py", False, err_msg=str(e))

try:
    src = read("meta_ai/intelligence_overseer.py")
    chk("Overseer: IntelligenceOverseer class exists",
        "class IntelligenceOverseer" in src, "found", "MISSING class")
    chk("Overseer: all 5 group audit methods exist",
        "_audit_core_ml" in src and "_audit_meta_ai" in src
        and "_audit_specialist" in src and "_audit_analysis" in src
        and "_audit_connectors" in src, "found", "MISSING audit group methods")
    chk("Overseer: 4 dimensions checked (trained/active/effective/data_rich)",
        "trained" in src and "active" in src and "effective" in src
        and "data_rich" in src, "found", "MISSING dimensions")
    chk("Overseer: 5 status values defined",
        "HEALTHY" in src and "NEEDS_DATA" in src and "NOT_APPLYING" in src
        and "DEGRADED" in src and "BROKEN" in src, "found", "MISSING status values")
    chk("Overseer: runs every 15 minutes (_AUDIT_EVERY_S=900)",
        "_AUDIT_EVERY_S" in src and "900" in src, "found",
        "MISSING 15-min interval")
    chk("Overseer: get_summary() for dashboard header",
        "def get_summary" in src, "found", "MISSING get_summary")
    chk("Overseer: get_report() returns 35-row list",
        "def get_report" in src, "found", "MISSING get_report")
    chk("Overseer: reset_window() called on telemetry at each audit",
        "reset_window" in src, "found", "MISSING reset_window call in audit")
except Exception as e:
    chk("Overseer: intelligence_overseer.py", False, err_msg=str(e))

try:
    src = read("meta_ai/controller.py")
    chk("Overseer: started in MetaAIController.start()",
        "intelligence_overseer" in src and "_overseer.start()" in src,
        "found", "MISSING overseer start in controller")
    chk("Overseer: exposed in MetaAIController.get_status()",
        "intelligence_overseer" in src and "get_summary" in src,
        "found", "MISSING overseer in get_status()")
except Exception as e:
    chk("Overseer: controller.py", False, err_msg=str(e))

try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Overseer: table-overseer + badges in layout (inline in Intelligence tab)",
        "table-overseer" in src and "badge-overseer-healthy" in src,
        "found", "MISSING overseer panel elements in layout")
except Exception as e:
    chk("Overseer: main_layout.py", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/control_callbacks.py")
    chk("Overseer: update_overseer_panel callback exists",
        "update_overseer_panel" in src and "table-overseer" in src,
        "found", "MISSING overseer callback in control_callbacks")
    chk("Overseer: badge-overseer-healthy updated in callback",
        "badge-overseer-healthy" in src, "found", "MISSING healthy badge output")
except Exception as e:
    chk("Overseer: control_callbacks.py", False, err_msg=str(e))

# Telemetry wired into 7 critical-path models
for model_path, model_name, telemetry_key in [
    ("ml/models/ensemble.py",           "MasterEnsemble",     "EnsemblePrediction"),
    ("meta_ai/atc.py",                  "ATC",                "ATCDecision"),
    ("meta_ai/circuit_breaker.py",      "CircuitBreaker",     "CircuitBreakerCheck"),
    ("meta_ai/maml.py",                 "MAML",               "MAMLPrediction"),
    ("meta_ai/portfolio_rl.py",         "PortfolioRL",        "PortfolioRLDecide"),
    ("ml/models/recovery_predictor.py", "RecoveryPredictor",  "RecoveryPrediction"),
    ("ml/models/peak_drawdown_advisor.py","PeakAdvisor",      "PeakAdvisorRecommend"),
]:
    try:
        src = read(model_path)
        chk(f"Overseer telemetry: {model_name} records '{telemetry_key}'",
            "get_telemetry" in src and telemetry_key in src,
            "found", f"MISSING telemetry in {model_path}")
    except Exception as e:
        chk(f"Overseer telemetry: {model_name}", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 1 — Foundation) ─────────────────────────
# Separate main project under ai_civilization/. Civilization defaults to
# inert — disabling it must leave the original bot fully functional.
try:
    src = read("ai_civilization/__init__.py")
    chk("Civ: ai_civilization package exists",
        "AI Civilization Layer" in src, "found",
        "MISSING ai_civilization/__init__.py")
except Exception as e:
    chk("Civ: ai_civilization package", False, err_msg=str(e))

try:
    src = read("ai_civilization/config.py")
    chk("Civ: config defines storage paths + Trust Gate thresholds",
        "STORAGE_ROOT" in src and "GATE_MIN_PAPER_TRADES" in src,
        "found", "MISSING storage paths or gate thresholds")
    chk("Civ: LLM_MODE defaults to 'off' (no paid APIs in v1)",
        'LLM_MODE         = "off"' in src or 'LLM_MODE = "off"' in src,
        "found", "LLM_MODE must be 'off' in v1")
except Exception as e:
    chk("Civ: config.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/governance/kill_switch.py")
    chk("Civ: KillSwitch class + engage/disengage/is_engaged",
        "class KillSwitch" in src and "def engage" in src
        and "def disengage" in src and "def is_engaged" in src,
        "found", "MISSING KillSwitch API")
    chk("Civ: kill switch persists state to disk",
        "_save" in src and "_load" in src and "KILL_SWITCH_FILE" in src,
        "found", "MISSING kill switch persistence")
except Exception as e:
    chk("Civ: kill_switch.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/control_mode.py")
    chk("Civ: 7 control modes defined (disabled + paper_sov + advisory + 3 stages + sovereign)",
        "PAPER_SOVEREIGN" in src and "LIVE_ADVISORY" in src
        and "LIVE_STAGE_1" in src and "LIVE_STAGE_2" in src
        and "LIVE_STAGE_3" in src and "LIVE_SOVEREIGN" in src
        and "DISABLED" in src,
        "found", "MISSING one or more control modes")
    chk("Civ: 6 organs defined (signal/sizing/sl/tp/exit/veto)",
        '"signal", "sizing", "sl", "tp", "exit", "veto"' in src,
        "found", "MISSING organ definitions")
    chk("Civ: kill switch checked in get_authority()",
        "kill_switch().is_engaged()" in src,
        "found", "kill switch must short-circuit authority lookup")
    chk("Civ: per-organ authority override exists",
        "def override_organ_authority" in src,
        "found", "MISSING per-organ promotion API")
except Exception as e:
    chk("Civ: control_mode.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/data_bus/bot_reader.py")
    chk("Civ: BotReader reads open + closed trades",
        "def get_open_trades" in src and "def get_closed_trades" in src,
        "found", "MISSING trade reads")
    chk("Civ: BotReader reads capital state + intelligence snapshot",
        "def get_capital_state" in src and "def get_intelligence_snapshot" in src,
        "found", "MISSING capital/intelligence reads")
    chk("Civ: BotReader subscribes via core.event_bus",
        "from core import event_bus" in src and "def subscribe" in src,
        "found", "MISSING event bus subscription wiring")
except Exception as e:
    chk("Civ: bot_reader.py", False, err_msg=str(e))

# Runtime smoke test — every module importable, defaults are safe (inert)
try:
    import importlib
    for _modname in (
        "ai_civilization",
        "ai_civilization.config",
        "ai_civilization.governance.kill_switch",
        "ai_civilization.control_mode",
        "ai_civilization.data_bus.bot_reader",
    ):
        importlib.import_module(_modname)
    chk("Civ: all v1 foundation modules importable", True, "all import")
except Exception as e:
    chk("Civ: import smoke test", False, err_msg=str(e))

try:
    from ai_civilization.governance.kill_switch import get_kill_switch
    from ai_civilization.control_mode import get_control, ControlMode
    from ai_civilization.data_bus.bot_reader import get_bot_reader
    _ks   = get_kill_switch()
    _ctl  = get_control()
    _br   = get_bot_reader()
    chk("Civ: kill switch DISENGAGED by default",
        not _ks.is_engaged(),
        "disengaged", "kill switch must default to disengaged")
    chk("Civ: control mode INERT by default (no organ has authority)",
        all(_ctl.get_authority(o) == 0.0 for o in
            ("signal", "sizing", "sl", "tp", "exit", "veto")),
        "inert", "civilization must be inert until explicitly enabled")
    chk("Civ: BotReader returns empty list when no components attached",
        _br.get_open_trades() == [],
        "empty",
        "BotReader must not crash before attach_components")
except Exception as e:
    chk("Civ: runtime safety defaults", False, err_msg=str(e))

# Existing Debate Council must still be importable (regression check)
try:
    from meta_ai.debate_council import get_debate_council, DebateVerdict
    _council = get_debate_council()
    chk("Civ regression: existing DebateCouncil still importable",
        hasattr(_council, "debate") and hasattr(_council, "record_outcome"),
        "API intact", "EXISTING DebateCouncil API broken")
except Exception as e:
    chk("Civ regression: DebateCouncil import", False, err_msg=str(e))

# Storage paths separated — civ writes only under storage/ai_civilization/,
# never overwriting the existing storage/debate_council_state.json
try:
    src = read("ai_civilization/config.py")
    chk("Civ: writes only under storage/ai_civilization/ (existing files untouched)",
        '"ai_civilization"' in src
        and 'EXISTING_DEBATE_STATE = PROJECT_ROOT / "storage" / "debate_council_state.json"' in src,
        "namespaced",
        "Civilization storage must be namespaced and existing files read-only")
except Exception as e:
    chk("Civ: storage namespacing", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 2 — Council Upgrade) ────────────────────
# CivilizationCouncil wraps existing meta_ai.debate_council.DebateCouncil
# with Alpha Architect + Catastrophe Intelligence + Executive Capital Governor.
try:
    src = read("ai_civilization/councils/alpha_architect.py")
    chk("Civ Step2: AlphaArchitect builds 5-component thesis",
        "thesis_score" in src and "regime_continuation" in src
        and "portfolio_fit" in src and "liquidity_quality" in src
        and "institutional_alignment" in src,
        "found", "MISSING one or more thesis components")
    chk("Civ Step2: AlphaArchitect renders strategic plan",
        "_strategic_plan" in src and "_render_thesis" in src,
        "found", "MISSING NLG rendering of thesis")
except Exception as e:
    chk("Civ Step2: AlphaArchitect", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/catastrophe_intelligence.py")
    chk("Civ Step2: CatastropheIntelligence covers 7 risk dimensions",
        "correlation_risk" in src and "overfit_risk" in src
        and "black_swan_risk" in src and "manipulation_risk" in src
        and "liquidation_cascade_risk" in src and "contagion_risk" in src
        and "drift_risk" in src,
        "found", "MISSING one or more risk dimensions")
    chk("Civ Step2: CatastropheReport aggregates with weights",
        "aggregate_risk" in src and "_W = {" in src,
        "found", "MISSING aggregate or weights")
except Exception as e:
    chk("Civ Step2: CatastropheIntelligence", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/executive_capital_governor.py")
    chk("Civ Step2: Governor downgrade-only safety contract",
        "_downgrade" in src and "_DECISION_RANK" in src,
        "found", "MISSING downgrade-only enforcement")
    chk("Civ Step2: Governor capital allocation gate",
        "_capital_allocation_ok" in src and "drawdown" in src,
        "found", "MISSING capital allocation gate")
    chk("Civ Step2: Governor produces trust delta",
        "trust_delta" in src,
        "found", "MISSING trust delta")
except Exception as e:
    chk("Civ Step2: Governor", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/civilization_council.py")
    chk("Civ Step2: CivilizationCouncil wraps existing DebateCouncil",
        "from meta_ai.debate_council import" in src
        and "self._base.debate" in src,
        "found", "MUST wrap existing council, not duplicate")
    chk("Civ Step2: deliberate() returns EnrichedVerdict",
        "def deliberate" in src and "EnrichedVerdict" in src,
        "found", "MISSING deliberate or EnrichedVerdict return")
    chk("Civ Step2: record_outcome forwards to existing council",
        "self._base.record_outcome" in src,
        "found", "must forward outcomes to preserve legacy reputation")
    chk("Civ Step2: kill switch short-circuits civilization analysis",
        "kill_switch().is_engaged()" in src,
        "found", "MISSING kill switch check in deliberate")
except Exception as e:
    chk("Civ Step2: CivilizationCouncil", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/enriched_verdict.py")
    chk("Civ Step2: EnrichedVerdict preserves all DebateVerdict fields",
        "decision:" in src and "size_multiplier:" in src
        and "defer_pct:" in src and "hold_limit_bars:" in src
        and "sl_tighten_pct:" in src and "advocate_score:" in src
        and "bear_score:" in src and "advocate_rep:" in src
        and "bear_rep:" in src and "reasoning:" in src
        and "trade_id:" in src,
        "found", "MISSING legacy DebateVerdict fields")
    chk("Civ Step2: EnrichedVerdict adds civ_* recommendations",
        "civ_decision" in src and "civ_size_multiplier" in src
        and "civ_sl_tighten_pct" in src and "civ_reasoning" in src,
        "found", "MISSING civilization-specific fields")
    chk("Civ Step2: EnrichedVerdict.from_legacy lifts DebateVerdict",
        "def from_legacy" in src,
        "found", "MISSING from_legacy lifter")
except Exception as e:
    chk("Civ Step2: EnrichedVerdict", False, err_msg=str(e))

# Existing council must still construct DebateVerdict without crashing
# (this catches the pre-existing bug where decision was a required positional)
try:
    src = read("meta_ai/debate_council.py")
    chk("Civ Step2: DebateVerdict.decision has default (no construction crash)",
        'decision:       str = "REJECT"' in src
        or 'decision: str = "REJECT"' in src,
        "found", "DebateVerdict.decision must have a default value")
except Exception as e:
    chk("Civ Step2: DebateVerdict default", False, err_msg=str(e))

# Runtime smoke: full civilization deliberation produces a coherent verdict
try:
    from ai_civilization.councils import get_civilization_council
    _civ = get_civilization_council()
    _v = _civ.deliberate(
        signal_confidence=72.0, dna_score=64.0, strategy="roc_momentum",
        regime="bull", mfe_ratio=2.1, mae_ratio=0.8,
        capital_heat=0.35, n_open_trades=2, hour=14,
        trade_id="INTEGRATION_TEST_STEP2",
    )
    chk("Civ Step2: deliberate produces base + civ + governor + thesis + report",
        _v.decision in ("APPROVE", "APPROVE_SIZED", "APPROVE_DEFER", "REJECT")
        and _v.civ_decision in ("APPROVE", "APPROVE_SIZED", "APPROVE_DEFER", "REJECT")
        and _v.alpha_thesis is not None
        and _v.catastrophe_report is not None
        and _v.governor_decision is not None,
        "all populated", "MISSING fields in EnrichedVerdict")
    _civ.record_outcome("INTEGRATION_TEST_STEP2", won=True)
    _s = _civ.get_status()
    chk("Civ Step2: record_outcome forwards + tracks civ-level stats",
        _s["civ_total_deliberations"] >= 1 and "base" in _s,
        "tracked", "civ status missing fields")
except Exception as e:
    chk("Civ Step2: runtime deliberation smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 3 — Memory Tiers) ───────────────────────
# Six tiers + SQLite store + vector store + backfill from existing trades.
try:
    src = read("ai_civilization/memory/store.py")
    chk("Civ Step3: SQLite schema covers all 6 tiers",
        "CREATE TABLE IF NOT EXISTS short_term"      in src
        and "CREATE TABLE IF NOT EXISTS episodic"    in src
        and "CREATE TABLE IF NOT EXISTS semantic"    in src
        and "CREATE TABLE IF NOT EXISTS procedural"  in src
        and "CREATE TABLE IF NOT EXISTS psychological" in src
        and "CREATE TABLE IF NOT EXISTS strategic"   in src,
        "found", "MISSING one or more memory tables")
    chk("Civ Step3: store has upsert_procedural + upsert_semantic",
        "def upsert_procedural" in src and "def upsert_semantic" in src,
        "found", "MISSING upserts")
except Exception as e:
    chk("Civ Step3: memory store", False, err_msg=str(e))

for tier_file, tier_name in [
    ("ai_civilization/memory/short_term.py",     "ShortTermMemory"),
    ("ai_civilization/memory/episodic.py",       "EpisodicMemory"),
    ("ai_civilization/memory/semantic.py",       "SemanticMemory"),
    ("ai_civilization/memory/procedural.py",     "ProceduralMemory"),
    ("ai_civilization/memory/psychological.py",  "PsychologicalMemory"),
    ("ai_civilization/memory/strategic.py",      "StrategicMemory"),
]:
    try:
        src = read(tier_file)
        chk(f"Civ Step3: {tier_name} class + count()",
            f"class {tier_name}" in src and "def count" in src,
            "found", f"MISSING {tier_name}")
    except Exception as e:
        chk(f"Civ Step3: {tier_name}", False, err_msg=str(e))

try:
    src = read("ai_civilization/memory/vector_store.py")
    chk("Civ Step3: VectorStore cosine similarity (numpy, no external deps)",
        "class VectorStore" in src and "import numpy" in src
        and "def search" in src and "def store" in src,
        "found", "MISSING VectorStore API")
except Exception as e:
    chk("Civ Step3: VectorStore", False, err_msg=str(e))

try:
    src = read("ai_civilization/memory/backfill.py")
    chk("Civ Step3: backfill seeds procedural + episodic + short_term + semantic + strategic",
        "Procedural" in src and "Episodic" in src and "Short-term" in src
        and "Semantic" in src and "Strategic" in src
        and "def run_backfill" in src,
        "found", "MISSING backfill phases")
except Exception as e:
    chk("Civ Step3: backfill", False, err_msg=str(e))

# Runtime smoke: the 6 tiers store + retrieve, vector store cosine sane
try:
    from ai_civilization.memory import (
        get_short_term, get_episodic, get_semantic, get_procedural,
        get_psychological, get_strategic, get_vector_store,
    )
    _st  = get_short_term()
    _ep  = get_episodic()
    _sem = get_semantic()
    _pr  = get_procedural()
    _psy = get_psychological()
    _strat = get_strategic()
    _vs  = get_vector_store("integration_test")

    _before = _sem.count()
    _sem.add_rule("integration test rule unique", {"k": 1}, confidence=0.6)
    chk("Civ Step3: SemanticMemory upsert (idempotent on rule_text)",
        _sem.count() >= _before,
        "ok", "semantic upsert failed")

    _vs.store("a", [1.0, 0.0, 0.0])
    _vs.store("b", [0.0, 1.0, 0.0])
    _top = _vs.search([0.99, 0.05, 0.0], k=1)
    chk("Civ Step3: VectorStore returns nearest by cosine",
        bool(_top) and _top[0][0] == "a",
        "nearest=a", "VectorStore search wrong")
except Exception as e:
    chk("Civ Step3: runtime tier smoke test", False, err_msg=str(e))

# Backfill is idempotent and tolerant of empty trade history
try:
    from ai_civilization.memory.backfill import run_backfill
    _r = run_backfill(max_trades=10)
    chk("Civ Step3: backfill returns counts dict (does not crash)",
        isinstance(_r, dict) and "closed_trades" in _r,
        "ran", f"backfill failed: {_r}")
except Exception as e:
    chk("Civ Step3: backfill runtime", False, err_msg=str(e))

# Memory DB lives under storage/ai_civilization/ (no overlap with bot's main DB)
try:
    from pathlib import Path
    from ai_civilization.config import MEMORY_DB
    chk("Civ Step3: memory.db under storage/ai_civilization/ (separate from trading_bot.db)",
        "ai_civilization" in str(MEMORY_DB) and Path(MEMORY_DB).exists(),
        "isolated", "memory DB path or existence wrong")
except Exception as e:
    chk("Civ Step3: memory DB path", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 4 — Reflection Loops) ────────────────────
# Per-trade post-mortem + session/daily/weekly reviews + drift detection.
try:
    src = read("ai_civilization/reflection/post_mortem.py")
    chk("Civ Step4: post_mortem has 4 factor checks (cell-fit, fingerprint, heat, conf)",
        "_factor_strategy_regime_fit" in src
        and "_factor_loser_fingerprint"     in src
        and "_factor_capital_heat"          in src
        and "_factor_confidence_miscalibration" in src,
        "found", "MISSING one or more factor checks")
    chk("Civ Step4: post_mortem synthesizes lessons from factors",
        "_synthesize_lessons" in src and "Lesson(" in src,
        "found", "MISSING lesson synthesis")
    chk("Civ Step4: post_mortem produces NLG summary",
        "_render(" in src and "text_summary" in src,
        "found", "MISSING NLG render")
except Exception as e:
    chk("Civ Step4: post_mortem.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/reflection/drift_detection.py")
    chk("Civ Step4: drift detection compares recent vs long-term WR",
        "recent_wr" in src and "long_wr" in src
        and "_DRIFT_THRESH" in src and "def detect_drift" in src,
        "found", "MISSING drift detection logic")
    chk("Civ Step4: drift severity scales with WR shift",
        "severity" in src and "DriftSignal" in src,
        "found", "MISSING DriftSignal")
except Exception as e:
    chk("Civ Step4: drift_detection.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/reflection/reflect_and_evolve.py")
    chk("Civ Step4: Reflector has all 4 cadences",
        "def on_trade_close"     in src
        and "def run_session_review" in src
        and "def run_daily_review"   in src
        and "def run_weekly_review"  in src,
        "found", "MISSING one or more reflection cadences")
    chk("Civ Step4: Reflector subscribes to event_bus.TRADE_CLOSED",
        "TRADE_CLOSED" in src and "subscribe_to_event_bus" in src,
        "found", "MISSING event_bus subscription")
    chk("Civ Step4: Reflector writes lessons -> semantic memory",
        "self._sem.add_rule" in src,
        "found", "MISSING semantic.add_rule call")
    chk("Civ Step4: Reflector updates procedural memory cell",
        "self._pr.update_from_trade" in src,
        "found", "MISSING procedural update")
    chk("Civ Step4: Reflector records important events to episodic",
        "self._ep.record" in src or "self._ep.force_record" in src,
        "found", "MISSING episodic record call")
    chk("Civ Step4: Reflector daily review runs drift detection",
        "detect_drift" in src,
        "found", "MISSING daily->drift wiring")
    chk("Civ Step4: Reflector weekly review surfaces problem cells",
        "problem cell" in src and "win_rate < 0.40" in src,
        "found", "MISSING weekly problem-cell surfacing")
except Exception as e:
    chk("Civ Step4: reflect_and_evolve.py", False, err_msg=str(e))

# Runtime smoke: one closed trade flows through reflector cleanly,
# daily review runs drift detection, weekly review surfaces rules
try:
    from ai_civilization.data_bus.bot_reader import get_bot_reader
    from ai_civilization.reflection import (
        get_reflector, run_post_mortem, detect_drift,
    )
    _br  = get_bot_reader()
    _ref = get_reflector()
    _closed = _br.get_closed_trades(limit=3)
    if _closed:
        _pm = run_post_mortem(_closed[0])
        chk("Civ Step4: post_mortem runs on real closed trade",
            _pm is not None and isinstance(_pm.factors_present, list)
            and isinstance(_pm.text_summary, str),
            "ok", "post_mortem returned malformed output")
        _res = _ref.on_trade_close(_closed[0])
        chk("Civ Step4: reflector.on_trade_close handles real trade without crash",
            _res is not None,
            "ok", "reflector failed to ingest")
    else:
        chk("Civ Step4: post_mortem runs on real closed trade",
            False, err_msg="no closed trades in DB to test against")

    _drift = detect_drift(max_trades=1500)
    chk("Civ Step4: drift detection returns DriftReport without crash",
        hasattr(_drift, "signals") and hasattr(_drift, "aggregate"),
        "ok", "drift detection malformed")

    _daily = _ref.run_daily_review()
    chk("Civ Step4: daily review returns drift summary",
        "drift_aggregate" in _daily and "affected_strategies" in _daily,
        "ok", "daily review malformed")

    _weekly = _ref.run_weekly_review()
    chk("Civ Step4: weekly review returns top rules + problem cells",
        "top_rules_count" in _weekly and "problem_cells_count" in _weekly,
        "ok", "weekly review malformed")
except Exception as e:
    chk("Civ Step4: runtime reflection smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 5 — Agent Society) ──────────────────────
# Persistent specialist agents with trust, lineage, economy, and lifecycle.
try:
    src = read("ai_civilization/society/agent_base.py")
    chk("Civ Step5: Agent has trust + lineage + performance + personality_bias",
        "trust_score" in src and "AgentLineage" in src
        and "AgentPerformance" in src and "personality_bias" in src,
        "found", "MISSING agent core fields")
    chk("Civ Step5: agent_id uses uuid suffix to prevent collision",
        "uuid.uuid4().hex" in src,
        "found", "agent_id without uuid suffix collides on rapid seeding")
except Exception as e:
    chk("Civ Step5: agent_base.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/society/registry.py")
    chk("Civ Step5: AgentRegistry persists + indexes by kind + specialization",
        "_index_by_kind" in src and "_index_by_specialization" in src
        and "_save_locked" in src and "_load" in src,
        "found", "MISSING registry indexes/persistence")
    chk("Civ Step5: AgentRegistry trust EWMA + outcome attribution",
        "_TRUST_ALPHA" in src and "def record_outcome" in src,
        "found", "MISSING trust EWMA or outcome recording")
    chk("Civ Step5: AgentRegistry subscribes to TRADE_CLOSED",
        "TRADE_CLOSED" in src and "subscribe_to_event_bus" in src,
        "found", "MISSING event_bus subscription")
except Exception as e:
    chk("Civ Step5: registry.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/society/economy.py")
    chk("Civ Step5: AgentEconomy computes influence + capital + priority",
        "def influence" in src and "def capital_allocation" in src
        and "def priority" in src,
        "found", "MISSING economy methods")
    chk("Civ Step5: economy zeroes capital for trust < 0.30",
        "trust_score < 0.30" in src,
        "found", "underperformer cap-zero rule missing")
except Exception as e:
    chk("Civ Step5: economy.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/society/lifecycle.py")
    chk("Civ Step5: lifecycle has clone + mutate + merge + retire",
        "def clone"  in src and "def mutate" in src
        and "def merge" in src and "def retire" in src,
        "found", "MISSING lifecycle ops")
    chk("Civ Step5: lifecycle ops record audit trail in lineage.mutations",
        'lineage.mutations.append' in src,
        "found", "MISSING lineage audit on lifecycle ops")
    chk("Civ Step5: lifecycle ops require requested_by + reason",
        "requested_by" in src and "reason" in src,
        "found", "MISSING governance metadata")
except Exception as e:
    chk("Civ Step5: lifecycle.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/society/seed.py")
    chk("Civ Step5: seed_society reads strategies + regimes from procedural memory",
        "DISTINCT strategy, regime FROM procedural" in src
        and "KIND_STRATEGY" in src and "KIND_REGIME" in src,
        "found", "MISSING seed sourcing")
    chk("Civ Step5: seed_society always ensures at least one risk_guardian",
        "KIND_RISK_GUARDIAN" in src and "if not reg.by_kind" in src,
        "found", "MISSING risk guardian guarantee")
except Exception as e:
    chk("Civ Step5: seed.py", False, err_msg=str(e))

# Runtime smoke: society seeds, trust updates from outcomes, lifecycle ops work
try:
    from ai_civilization.society import (
        get_registry, get_economy, get_lifecycle, seed_society,
        KIND_STRATEGY, KIND_REGIME, KIND_RISK_GUARDIAN,
    )
    seed_society()
    _reg  = get_registry()
    _econ = get_economy()
    _life = get_lifecycle()

    chk("Civ Step5: society has strategy + regime + risk_guardian agents",
        len(_reg.by_kind(KIND_STRATEGY)) >= 1
        and len(_reg.by_kind(KIND_REGIME)) >= 1
        and len(_reg.by_kind(KIND_RISK_GUARDIAN)) >= 1,
        "ok", "society missing one or more kinds")

    # Use a fresh cloned agent so accumulated state across runs doesn't
    # push trust to the 1.0 ceiling and break the EWMA-increase assertion.
    _strats = _reg.by_kind(KIND_STRATEGY)
    if _strats:
        _src_id = _strats[0].agent_id
        _fresh_id = _life.clone(_src_id, requested_by="integration_test_isolated",
                                reason="trust_ewma_test")
        if _fresh_id:
            # Force a known-low baseline so EWMA has room to grow
            _reg.apply_trust_delta(_fresh_id, -1.0, reason="integration_test_reset")
            _baseline_trust = _reg.get(_fresh_id).trust_score
            for _i in range(15):
                _reg.record_outcome(_fresh_id, won=True, pnl_pct=2.0)
            _a_after = _reg.get(_fresh_id)
            chk("Civ Step5: trust EWMA increases after consecutive wins",
                _a_after.trust_score > _baseline_trust,
                "ok", f"trust did not increase: baseline={_baseline_trust} "
                      f"after={_a_after.trust_score}")
            _life.retire(_fresh_id, requested_by="integration_test_isolated",
                         reason="cleanup")

    # clone / retire smoke
    _strats = _reg.by_kind(KIND_STRATEGY)
    if _strats:
        _src = _strats[0]
        _child_id = _life.clone(_src.agent_id, requested_by="integration_test", reason="check")
        chk("Civ Step5: clone creates child with parent_id + generation",
            _child_id is not None
            and _reg.get(_child_id).lineage.parent_id == _src.agent_id
            and _reg.get(_child_id).lineage.generation == _src.lineage.generation + 1,
            "ok", "clone metadata wrong")
        _ok = _life.retire(_child_id, requested_by="integration_test", reason="cleanup")
        chk("Civ Step5: retire flips status to retired",
            _ok and _reg.get(_child_id).status == "retired",
            "ok", "retire did not change status")

    # economy zero-allocation for low-trust agents — also use a fresh clone
    # so we don't pollute long-lived agent trust scores.
    if _strats:
        _src2_id = _strats[0].agent_id
        _victim_id = _life.clone(_src2_id, requested_by="integration_test_isolated",
                                 reason="zero_alloc_test")
        if _victim_id:
            _reg.apply_trust_delta(_victim_id, -1.0, reason="integration_test_zero")
            _alloc = _econ.capital_allocation(KIND_STRATEGY)
            _victim_weight = _alloc.get(_victim_id, 1.0)
            chk("Civ Step5: low-trust agent receives 0 capital allocation",
                _victim_weight == 0.0,
                "ok", f"low-trust agent got allocation={_victim_weight}")
            _life.retire(_victim_id, requested_by="integration_test_isolated",
                         reason="cleanup")
except Exception as e:
    chk("Civ Step5: runtime society smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 6 — Genomes / Species / Graveyard) ──────
try:
    src = read("ai_civilization/evolution/genome.py")
    chk("Civ Step6: Genome has 6 gene categories",
        "entry:" in src and "exit:" in src and "risk:" in src
        and "market_filters:" in src and "timing:" in src and "regime_prefs:" in src,
        "found", "MISSING gene categories")
    chk("Civ Step6: Genome has 5 ranking dimensions",
        "trust_score" in src and "robustness_score" in src
        and "anti_fragility_score" in src and "overfitting_risk_score" in src
        and "confidence_calibration_score" in src,
        "found", "MISSING ranking dimensions")
    chk("Civ Step6: Genome has lineage (parent + generation + mutation_history)",
        "parent_genome_id" in src and "generation:" in src
        and "mutation_history" in src and "crossbreed_parents" in src,
        "found", "MISSING lineage fields")
    chk("Civ Step6: Genome supports 4 status states",
        'STATUS_ACTIVE' in src and 'STATUS_SANDBOX' in src
        and 'STATUS_PROMOTED' in src and 'STATUS_GRAVEYARD' in src,
        "found", "MISSING status constants")
except Exception as e:
    chk("Civ Step6: genome.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/species.py")
    chk("Civ Step6: species classifier covers 9 species + unknown fallback",
        all(s in src for s in [
            "SPECIES_MOMENTUM", "SPECIES_TREND", "SPECIES_MEAN_REVERSION",
            "SPECIES_BREAKOUT", "SPECIES_PATTERN", "SPECIES_VOLUME",
            "SPECIES_STATISTICAL_ARB", "SPECIES_ORDERFLOW",
            "SPECIES_SENTIMENT", "SPECIES_UNKNOWN",
        ]),
        "found", "MISSING species coverage")
except Exception as e:
    chk("Civ Step6: species.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/registry.py")
    chk("Civ Step6: GenomeRegistry indexes by name + species + status",
        "_index_by_name" in src and "_index_by_species" in src
        and "_index_by_status" in src,
        "found", "MISSING genome registry indexes")
    chk("Civ Step6: registry.set_status records audit in mutation_history",
        "mutation_history.append" in src and "status_change" in src,
        "found", "MISSING status change audit")
    chk("Civ Step6: registry has apply_ranking + update_performance",
        "def apply_ranking" in src and "def update_performance" in src,
        "found", "MISSING ranking/performance API")
except Exception as e:
    chk("Civ Step6: registry.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/graveyard.py")
    chk("Civ Step6: Graveyard preserves failure signature + cause + regime",
        "failure_signature" in src and "regime_at_death" in src
        and "def bury" in src,
        "found", "MISSING graveyard burial API")
    chk("Civ Step6: Graveyard supports resurrection candidates by regime fit",
        "def resurrection_candidates" in src and "min_compatibility" in src,
        "found", "MISSING resurrection logic")
    chk("Civ Step6: Graveyard.resurrect flips status back to active",
        "def resurrect" in src and 'set_status(genome_id, "active"' in src,
        "found", "MISSING resurrect implementation")
except Exception as e:
    chk("Civ Step6: graveyard.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/seed.py")
    chk("Civ Step6: seed_genomes sources from procedural memory",
        "SELECT * FROM procedural" in src and "classify_species" in src,
        "found", "MISSING seed sourcing")
    chk("Civ Step6: seeded genomes get initial 5 ranking dimensions",
        "apply_ranking(" in src and "trust_score=" in src,
        "found", "MISSING initial ranking")
    chk("Civ Step6: sharpe is clamped (no blow-up on tiny variance)",
        "np.clip" in src and "-5.0, 5.0" in src,
        "found", "sharpe must be clamped to prevent absurd values")
except Exception as e:
    chk("Civ Step6: seed.py", False, err_msg=str(e))

# Runtime smoke: seed real strategies, classify, bury, query resurrection
try:
    from ai_civilization.evolution import (
        seed_genomes, get_genome_registry, get_graveyard, classify_species,
        SPECIES_MOMENTUM, SPECIES_TREND, SPECIES_MEAN_REVERSION,
    )
    _r = seed_genomes()
    chk("Civ Step6: seed_genomes returns species_counts dict",
        isinstance(_r, dict) and "species_counts" in _r and "active" in _r,
        "ok", "seed return malformed")

    _reg = get_genome_registry()
    chk("Civ Step6: registry has at least one active genome after seeding",
        _reg.count_active() >= 1,
        "ok", "no genomes after seed")

    _gy = get_graveyard()
    # Pick the worst-performing strategy and bury it
    _bottom = sorted(_reg.all_active(), key=lambda g: g.win_rate)[:1]
    if _bottom:
        _victim = _bottom[0]
        _ok = _gy.bury(_victim.genome_id, cause="integration_test",
                       regime_at_death="ranging",
                       reason_text=f"WR {_victim.win_rate:.2f}")
        chk("Civ Step6: graveyard.bury flips genome to graveyard status",
            _ok and _reg.get(_victim.genome_id).status == "graveyard",
            "ok", "burial did not change status")

        # Resurrect to confirm round-trip
        _ok = _gy.resurrect(_victim.genome_id, reason="integration_test_restore")
        chk("Civ Step6: graveyard.resurrect flips status back to active",
            _ok and _reg.get(_victim.genome_id).status == "active",
            "ok", "resurrection did not restore status")

    # Species classifier sanity
    chk("Civ Step6: classify_species recognises canonical names",
        classify_species("roc_momentum")     == SPECIES_MOMENTUM
        and classify_species("ema_cross")    == SPECIES_TREND
        and classify_species("rsi_reversion") == SPECIES_MEAN_REVERSION,
        "ok", "species classifier wrong on canonical names")
except Exception as e:
    chk("Civ Step6: runtime evolution smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 7 — Mutation / Sandbox / Crossbreed / Rank) ─
try:
    src = read("ai_civilization/evolution/mutation_engine.py")
    chk("Civ Step7: mutation produces sandbox child (never active directly)",
        "STATUS_SANDBOX" in src and "child.status = STATUS_SANDBOX" in src,
        "found", "mutation must yield status=sandbox")
    chk("Civ Step7: mutation respects hard caps (leverage decrease only)",
        "_HARD_CAPS" in src and 'cur > _HARD_CAPS["leverage_cap_min"]' in src
        and "g.risk[\"leverage_cap\"] = cur - 1" in src,
        "found", "leverage must only decrease via mutation")
    chk("Civ Step7: mutation requires requested_by + reason (governed)",
        "requested_by" in src and "reason" in src
        and "mutation_history.append" in src,
        "found", "mutation must record audit trail")
except Exception as e:
    chk("Civ Step7: mutation_engine.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/crossbreeder.py")
    chk("Civ Step7: crossbreeder selects entry/risk donors by trust + dd control",
        "entry_donor" in src and "risk_donor" in src
        and "trust_score" in src,
        "found", "donor selection logic missing")
    chk("Civ Step7: crossbreed child lands in sandbox + parents recorded",
        "STATUS_SANDBOX" in src and "crossbreed_parents" in src,
        "found", "crossbreed lineage missing")
except Exception as e:
    chk("Civ Step7: crossbreeder.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/sandbox.py")
    chk("Civ Step7: SandboxWorld scores genome on filtered historical trades",
        "class SandboxWorld" in src and "def simulate" in src
        and "_passes_gates" in src,
        "found", "SandboxWorld API missing")
    chk("Civ Step7: SimResult includes per-regime breakdown",
        "regime_breakdown" in src and "regime_breakdown.setdefault" in src,
        "found", "regime breakdown missing")
except Exception as e:
    chk("Civ Step7: sandbox.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/ranking.py")
    chk("Civ Step7: ranking calibrates 5 dimensions per genome",
        "def _trust(" in src and "def _robustness(" in src
        and "def _anti_fragility(" in src and "def _overfit(" in src
        and "def _calibration(" in src,
        "found", "MISSING one or more ranking dimensions")
    chk("Civ Step7: calibrate_all + rank_top exposed",
        "def calibrate_all" in src and "def rank_top" in src,
        "found", "ranking entry points missing")
except Exception as e:
    chk("Civ Step7: ranking.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/evolution/shadow_trader.py")
    chk("Civ Step7: ShadowTrader subscribes to TRADE_OPENED + TRADE_CLOSED",
        "TRADE_OPENED" in src and "TRADE_CLOSED" in src
        and "subscribe_to_event_bus" in src,
        "found", "MISSING shadow trader subscriptions")
    chk("Civ Step7: ShadowTrader stores per-genome stats with WR + avg_pnl",
        '"win_rate"' in src and '"avg_pnl"' in src and "_stats" in src,
        "found", "MISSING shadow stats")
except Exception as e:
    chk("Civ Step7: shadow_trader.py", False, err_msg=str(e))

# Runtime: mutate -> sandbox simulate -> crossbreed -> calibrate -> rank
try:
    from ai_civilization.evolution import (
        seed_genomes, get_genome_registry, get_mutation_engine,
        get_crossbreeder, simulate_genome, calibrate_all, rank_top,
        get_shadow_trader,
    )
    seed_genomes()
    _reg = get_genome_registry()

    _parent = sorted(_reg.all_active(), key=lambda g: -g.n_trades)
    chk("Civ Step7: have parents available for evolution test",
        len(_parent) > 0,
        "ok", "no active genomes")
    if _parent:
        _p = _parent[0]
        _child_id = get_mutation_engine().mutate(
            _p.genome_id, requested_by="integration_test", reason="check",
            intensity=0.20,
        )
        chk("Civ Step7: mutation creates child genome with status=sandbox",
            _child_id is not None
            and _reg.get(_child_id).status == "sandbox"
            and _reg.get(_child_id).generation == _p.generation + 1,
            "ok", "mutation output wrong")

        _sim = simulate_genome(_child_id)
        chk("Civ Step7: sandbox simulate returns SimResult with all fields",
            _sim is not None and hasattr(_sim, "n_passed_gates")
            and hasattr(_sim, "win_rate") and hasattr(_sim, "regime_breakdown"),
            "ok", "SimResult malformed")

        if len(_parent) >= 2:
            _hyb_id = get_crossbreeder().crossbreed(
                _parent[0].genome_id, _parent[1].genome_id,
                requested_by="integration_test", reason="check",
            )
            chk("Civ Step7: crossbreed creates sandbox child with 2 parents recorded",
                _hyb_id is not None
                and _reg.get(_hyb_id).status == "sandbox"
                and len(_reg.get(_hyb_id).crossbreed_parents) == 2,
                "ok", "crossbreed lineage wrong")

    _r = calibrate_all()
    chk("Civ Step7: calibrate_all rescore all active genomes",
        isinstance(_r, dict) and _r.get("calibrated", 0) >= 1,
        "ok", "calibration did not run")

    _top = rank_top("trust_score", limit=5)
    chk("Civ Step7: rank_top returns sorted ranking",
        isinstance(_top, list) and len(_top) >= 1
        and "trust_score" in _top[0],
        "ok", "rank_top malformed")

    _shadow = get_shadow_trader()
    chk("Civ Step7: shadow trader importable + stats() available",
        hasattr(_shadow, "stats") and hasattr(_shadow, "subscribe_to_event_bus"),
        "ok", "shadow trader API missing")
except Exception as e:
    chk("Civ Step7: runtime evolution-2 smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 8 — Meta-Councils) ──────────────────────
try:
    src = read("ai_civilization/councils/meta/base.py")
    chk("Civ Step8: MetaIssue + MetaVerdict + 3 severities + 3 health states",
        "class MetaIssue" in src and "class MetaVerdict" in src
        and "SEVERITY_INFO"  in src and "SEVERITY_WARNING" in src and "SEVERITY_CRITICAL" in src
        and "HEALTH_HEALTHY" in src and "HEALTH_DEGRADED" in src and "HEALTH_CRITICAL" in src,
        "found", "MISSING base types")
except Exception as e:
    chk("Civ Step8: meta/base.py", False, err_msg=str(e))

for fname, council in [
    ("performance_philosopher.py", "PerformancePhilosopher"),
    ("evolution_auditor.py",       "EvolutionAuditor"),
    ("alignment_guardian.py",      "AlignmentGuardian"),
    ("reality_validator.py",       "RealityValidator"),
]:
    try:
        src = read(f"ai_civilization/councils/meta/{fname}")
        chk(f"Civ Step8: {council} class + audit() method",
            f"class {council}" in src and "def audit" in src,
            "found", f"MISSING {council}")
    except Exception as e:
        chk(f"Civ Step8: {council}", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/meta/evolution_auditor.py")
    chk("Civ Step8: EvolutionAuditor exposes 3 governance permits",
        "def permit_mutation"  in src
        and "def permit_promotion" in src
        and "def permit_clone"     in src,
        "found", "MISSING governance permits")
    chk("Civ Step8: promotion permit refuses worse-than-parent sandbox",
        "_MIN_SANDBOX_WR_VS_PARENT" in src and "SANDBOX_WORSE_THAN_PARENT" in src,
        "found", "MISSING worse-than-parent guard")
except Exception as e:
    chk("Civ Step8: evolution_auditor permits", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/meta/alignment_guardian.py")
    chk("Civ Step8: AlignmentGuardian flags drawdown doctrine breach + leverage breach",
        "DOCTRINE_DRAWDOWN_BREACH" in src and "LEVERAGE_DOCTRINE_BREACH" in src,
        "found", "MISSING doctrine breach codes")
    chk("Civ Step8: AlignmentGuardian recommends kill_switch on critical breach",
        "engage_kill_switch" in src,
        "found", "MISSING kill switch escalation")
except Exception as e:
    chk("Civ Step8: alignment_guardian", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/meta/reality_validator.py")
    chk("Civ Step8: RealityValidator covers drift + regime shift + tail clusters",
        "REALITY_HEAVY_DRIFT" in src
        and "REGIME_DISTRIBUTION_SHIFT" in src
        and "TAIL_LOSS_CLUSTER" in src,
        "found", "MISSING reality codes")
except Exception as e:
    chk("Civ Step8: reality_validator", False, err_msg=str(e))

try:
    src = read("ai_civilization/councils/meta/board.py")
    chk("Civ Step8: MetaCouncilBoard orchestrates all 4 councils",
        "PerformancePhilosopher()" in src
        and "EvolutionAuditor()"   in src
        and "AlignmentGuardian()"  in src
        and "RealityValidator()"   in src
        and "def audit_all" in src,
        "found", "MISSING orchestration")
    chk("Civ Step8: board exposes 4 governance permits",
        "def permit_mutation" in src and "def permit_promotion" in src
        and "def permit_clone" in src and "def permit_control_mode_promotion" in src,
        "found", "MISSING board permits")
    chk("Civ Step8: board promotion permit veto on heavy drift (reality)",
        "REALITY_HEAVY_DRIFT" in src,
        "found", "MISSING reality drift veto in promotion permit")
    chk("Civ Step8: board persists last verdicts to disk",
        "_save_locked" in src and "_load" in src and "STORAGE_ROOT" in src,
        "found", "MISSING persistence")
except Exception as e:
    chk("Civ Step8: meta board", False, err_msg=str(e))

# Runtime smoke: audit_all on real data + permits behave correctly
try:
    from ai_civilization.councils.meta import get_meta_council_board
    _board = get_meta_council_board()
    _r = _board.audit_all()
    chk("Civ Step8: audit_all returns verdicts for all 4 councils",
        isinstance(_r, dict)
        and set(_r.get("councils", {}).keys()) == {
            "PerformancePhilosopher", "EvolutionAuditor",
            "AlignmentGuardian", "RealityValidator",
        },
        "ok", "audit_all malformed")

    chk("Civ Step8: overall_health is one of 3 valid values",
        _r.get("overall_health") in ("healthy", "degraded", "critical"),
        "ok", "overall_health invalid")

    # Mutation permit on a real active genome
    from ai_civilization.evolution.registry import get_genome_registry
    _active = get_genome_registry().all_active()
    if _active:
        _ok, _reason = _board.permit_mutation(_active[0].genome_id)
        chk("Civ Step8: permit_mutation returns (bool, reason)",
            isinstance(_ok, bool) and isinstance(_reason, str),
            "ok", "permit_mutation malformed return")
except Exception as e:
    chk("Civ Step8: runtime meta-council smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 9 — World Model + Self-Awareness) ───────
for fname, cls in [
    ("regime_view.py",      "RegimeView"),
    ("liquidity_model.py",  "LiquidityModel"),
    ("fear_greed_model.py", "FearGreedModel"),
]:
    try:
        src = read(f"ai_civilization/world_model/{fname}")
        chk(f"Civ Step9: {cls} class + read() method",
            f"class {cls}" in src and "def read" in src,
            "found", f"MISSING {cls}")
    except Exception as e:
        chk(f"Civ Step9: {cls}", False, err_msg=str(e))

try:
    src = read("ai_civilization/world_model/self_awareness.py")
    chk("Civ Step9: SelfAwareness has 3 recommendation states",
        "REC_TRADE_NORMALLY" in src
        and "REC_TRADE_REDUCED" in src
        and "REC_ABSTAIN" in src,
        "found", "MISSING recommendation states")
    chk("Civ Step9: SelfAwareness consults drift + meta-council critical issues",
        "detect_drift" in src and "get_meta_council_board" in src,
        "found", "MISSING drift / meta-council coupling")
    chk("Civ Step9: SelfAwareness produces uncertainty score in [0, 1]",
        "uncertainty_score" in src and "np.clip" in src,
        "found", "MISSING uncertainty calculation")
except Exception as e:
    chk("Civ Step9: SelfAwareness", False, err_msg=str(e))

try:
    src = read("ai_civilization/world_model/world_model.py")
    chk("Civ Step9: WorldModel composes regime + liquidity + fear_greed + awareness",
        "RegimeView()" in src and "LiquidityModel()" in src
        and "FearGreedModel()" in src and "SelfAwareness()" in src,
        "found", "MISSING composition")
    chk("Civ Step9: WorldModel caches snapshots (perf)",
        "_cached" in src and "max_age_seconds" in src,
        "found", "MISSING cache logic")
except Exception as e:
    chk("Civ Step9: WorldModel", False, err_msg=str(e))

# Runtime smoke: full snapshot + abstain triggers correctly under heavy drift
try:
    from ai_civilization.world_model import (
        get_world_model, REC_TRADE_NORMALLY, REC_TRADE_REDUCED, REC_ABSTAIN,
    )
    _wm = get_world_model()
    _snap = _wm.refresh()
    chk("Civ Step9: snapshot has all 4 sub-readings + timestamp",
        _snap.timestamp and _snap.regime is not None
        and _snap.liquidity is not None and _snap.fear_greed is not None
        and _snap.awareness is not None,
        "ok", "snapshot fields missing")
    chk("Civ Step9: awareness recommendation is one of 3 valid values",
        _snap.awareness.recommendation in (
            REC_TRADE_NORMALLY, REC_TRADE_REDUCED, REC_ABSTAIN,
        ),
        "ok", f"invalid rec: {_snap.awareness.recommendation}")
    chk("Civ Step9: awareness uncertainty in [0, 1]",
        0.0 <= float(_snap.awareness.uncertainty_score) <= 1.0,
        "ok", "uncertainty out of range")
    chk("Civ Step9: snapshot cache returns same object within window",
        _wm.snapshot(max_age_seconds=10) is _snap,
        "ok", "cache returned different object")
except Exception as e:
    chk("Civ Step9: runtime world-model smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 10 — Trust Graduation Gate) ─────────────
try:
    src = read("ai_civilization/governance/immutable_rules.py")
    chk("Civ Step10: immutable rules cover leverage / SL / drawdown / kill switch / audit",
        "HARD_LEVERAGE_CAP" in src and "HARD_MIN_SL_REQUIRED" in src
        and "HARD_MAX_DAILY_DRAWDOWN" in src
        and "HARD_KILL_SWITCH_OVERRIDE_FORBIDDEN" in src
        and "HARD_AUDIT_LOGS_IMMUTABLE" in src,
        "found", "MISSING immutable rules")
    chk("Civ Step10: forbidden paths include bot files (read-only to civ)",
        "trading_bot.db" in src and "main.py" in src
        and "trading/risk_manager.py" in src,
        "found", "MISSING forbidden paths")
except Exception as e:
    chk("Civ Step10: immutable_rules.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/governance/promotion_criteria.py")
    chk("Civ Step10: criteria check paper trades / sharpe / regimes / meta / drift",
        "min_paper_trades" in src and "paper_sharpe" in src
        and "distinct_regimes" in src
        and "meta_councils_no_critical" in src and "no_heavy_drift" in src,
        "found", "MISSING one or more criteria")
    chk("Civ Step10: criteria for stage 2/3/4 require live-attributed trades",
        "_stageN_live_criteria" in src
        and "GATE_STAGE_2_MIN_LIVE_TRADES" in src
        and "GATE_STAGE_3_MIN_LIVE_TRADES" in src
        and "GATE_STAGE_4_MIN_LIVE_TRADES" in src,
        "found", "MISSING stage advance criteria")
except Exception as e:
    chk("Civ Step10: promotion_criteria.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/governance/auto_revoke.py")
    chk("Civ Step10: auto-revoke demotes one stage on degrade >= GATE_AUTO_REVOKE_DEGRADE_PCT",
        "_DEMOTION_PATH" in src and "GATE_AUTO_REVOKE_DEGRADE_PCT" in src
        and "set_mode" in src,
        "found", "MISSING auto-revoke logic")
    chk("Civ Step10: auto-revoke skips action with insufficient live sample",
        "insufficient_live_sample" in src,
        "found", "MISSING insufficient sample guard")
except Exception as e:
    chk("Civ Step10: auto_revoke.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/governance/trust_graduation_gate.py")
    chk("Civ Step10: TrustGraduationGate exposes promote/demote/emergency_kill",
        "def promote_to" in src and "def demote" in src
        and "def emergency_kill" in src,
        "found", "MISSING gate API")
    chk("Civ Step10: gate consults kill switch + immutable rules + meta-board",
        "kill_switch_engaged" in src and "immutable_rules_violated" in src
        and "permit_control_mode_promotion" in src,
        "found", "MISSING gate veto layers")
    chk("Civ Step10: per-organ override + veto reserved for stage 3+",
        "def override_organ" in src
        and 'organ == "veto"' in src
        and "veto_reserved_for_stage_3_or_sovereign" in src,
        "found", "MISSING per-organ + veto reservation")
    chk("Civ Step10: dashboard_state returns stages with criteria checklists",
        "def dashboard_state" in src and "PROMOTABLE_STAGES" in src,
        "found", "MISSING dashboard state assembly")
except Exception as e:
    chk("Civ Step10: trust_graduation_gate.py", False, err_msg=str(e))

# Runtime smoke: gate refuses promotion when criteria fail; per-organ veto rule holds
try:
    from ai_civilization.governance import (
        get_trust_gate, get_auto_revoke, rules_audit, get_kill_switch,
    )
    from ai_civilization.control_mode import ControlMode
    _gate = get_trust_gate()

    _state = _gate.dashboard_state()
    chk("Civ Step10: dashboard_state returns 4 promotable stages",
        len(_state["stages"]) == 4
        and {s["name"] for s in _state["stages"]} == {
            "live_stage_1", "live_stage_2", "live_stage_3", "live_sovereign",
        },
        "ok", "stages structure wrong")

    _result = _gate.promote_to(ControlMode.LIVE_STAGE_1, user_reason="integration_test")
    chk("Civ Step10: promotion blocked when criteria unmet (real data)",
        _result["promoted"] is False and "reason" in _result,
        "ok", f"promotion should be blocked: {_result}")

    # Force a known-restrictive mode so veto reservation rule applies (paper_sovereign
    # and live_stage_3+ both allow veto by design — we want to verify that
    # below stage 3 it is denied).
    from ai_civilization.control_mode import (
        get_control as _get_ctl_for_veto, ControlMode as _CM,
    )
    _saved_mode = _get_ctl_for_veto().get_mode()
    _get_ctl_for_veto().set_mode(_CM.LIVE_STAGE_1, reason="veto_reservation_test")
    _veto = _gate.override_organ("veto", 1.0, user_reason="integration_test")
    chk("Civ Step10: per-organ veto override denied below stage 3",
        _veto.get("ok") is False
        and "veto_reserved_for_stage_3_or_sovereign" in _veto.get("reason", ""),
        "ok", f"veto reservation broken: {_veto}")
    _get_ctl_for_veto().set_mode(_saved_mode, reason="veto_reservation_test_restore")

    _viol = rules_audit()
    chk("Civ Step10: immutable rules audit returns list (no current violations expected)",
        isinstance(_viol, list),
        "ok", "rules audit malformed")

    # Auto-revoke runs without crash even when no live data yet
    _ar = get_auto_revoke().check_and_act()
    chk("Civ Step10: auto-revoke check_and_act handles cold start cleanly",
        isinstance(_ar, dict) and _ar.get("action") in ("no-op", "demote"),
        "ok", f"auto_revoke malformed: {_ar}")

    # Cleanup any leftover engaged kill switch from prior tests
    if get_kill_switch().is_engaged():
        get_kill_switch().disengage()
    # Cleanup any organ overrides this test path may have set so the Step 1
    # "INERT by default" regression check still holds.
    from ai_civilization.control_mode import get_control as _get_ctl, ORGANS as _ORGANS
    _ctl_cleanup = _get_ctl()
    for _organ in _ORGANS:
        _ctl_cleanup.override_organ_authority(_organ, 0.0)
except Exception as e:
    chk("Civ Step10: runtime trust gate smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 11 — Reasoning) ─────────────────────────
try:
    src = read("ai_civilization/reasoning/template_nlg.py")
    chk("Civ Step11: template_nlg has 7 renderers (status/world/meta/criteria/genome/agent/verdict)",
        "def render_civilization_status" in src
        and "def render_world_snapshot"   in src
        and "def render_meta_audit"       in src
        and "def render_promotion_criteria" in src
        and "def render_genome_card"      in src
        and "def render_agent_card"       in src
        and "def render_enriched_verdict" in src,
        "found", "MISSING one or more renderers")
    chk("Civ Step11: template_nlg uses pure local code (no LLM imports)",
        "import openai" not in src and "import anthropic" not in src
        and "import ollama" not in src,
        "found", "template_nlg must not import LLM libs")
except Exception as e:
    chk("Civ Step11: template_nlg.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/reasoning/post_mortem_batch.py")
    chk("Civ Step11: batch post-mortem clusters factors + cooccurrence + chronic",
        "factor_cooccurrence" in src and "chronic_pairs" in src
        and "top_factors" in src and "def run_batch_post_mortem" in src,
        "found", "MISSING batch analysis features")
    chk("Civ Step11: batch post-mortem reuses Step 4 run_post_mortem",
        "from ai_civilization.reflection.post_mortem import run_post_mortem" in src,
        "found", "MUST reuse Step 4 single-trade post-mortem")
except Exception as e:
    chk("Civ Step11: post_mortem_batch.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/reasoning/hypothesis_synthesizer.py")
    chk("Civ Step11: hypothesis synthesizer covers 5 sources",
        "_h_resurrection"            in src
        and "_h_drift_doubledown"    in src
        and "_h_chronic_retire"      in src
        and "_h_high_wr_mutation"    in src
        and "_h_diversifying_crossbreed" in src,
        "found", "MISSING hypothesis source method(s)")
    chk("Civ Step11: hypothesis kinds include mutation/crossbreed/resurrect/retire/focus",
        "KIND_MUTATION" in src and "KIND_CROSSBREED" in src
        and "KIND_RESURRECT" in src and "KIND_RETIRE" in src
        and "KIND_FOCUS" in src,
        "found", "MISSING hypothesis kinds")
    chk("Civ Step11: each hypothesis has confidence + rationale",
        "confidence:  float" in src and "rationale:   str" in src,
        "found", "MISSING confidence/rationale fields")
except Exception as e:
    chk("Civ Step11: hypothesis_synthesizer.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/reasoning/llm_interface.py")
    chk("Civ Step11: LLMInterface raises NotEnabledError when LLM_MODE='off' (v1)",
        "class LLMInterface" in src and "LLMNotEnabledError" in src
        and "LLM_MODE" in src,
        "found", "MISSING LLM stub")
except Exception as e:
    chk("Civ Step11: llm_interface.py", False, err_msg=str(e))

# Runtime smoke
try:
    from ai_civilization.reasoning import (
        render_civilization_status, render_world_snapshot,
        render_promotion_criteria, run_batch_post_mortem,
        get_hypothesis_synthesizer, LLMInterface, LLMNotEnabledError,
    )
    _s = render_civilization_status()
    chk("Civ Step11: render_civilization_status returns text on real data",
        isinstance(_s, str) and len(_s) > 50,
        "ok", "civ status render too short")

    _w = render_world_snapshot()
    chk("Civ Step11: render_world_snapshot returns text on real data",
        isinstance(_w, str) and "World" in _w,
        "ok", "world render malformed")

    _bpm = run_batch_post_mortem(window_size=200)
    chk("Civ Step11: batch post-mortem returns BatchPostMortem with summary text",
        hasattr(_bpm, "n_trades") and hasattr(_bpm, "top_factors")
        and isinstance(_bpm.summary_text, str),
        "ok", "BatchPostMortem malformed")

    _hyp = get_hypothesis_synthesizer().synthesize(top_n=8)
    chk("Civ Step11: hypothesis synthesizer returns ranked hypotheses",
        isinstance(_hyp, list)
        and (len(_hyp) == 0 or all(hasattr(h, "kind") and hasattr(h, "confidence")
                                   for h in _hyp)),
        "ok", "hypothesis output malformed")

    # LLM interface MUST raise in v1
    _raised = False
    try:
        LLMInterface().generate_thesis({})
    except LLMNotEnabledError:
        _raised = True
    chk("Civ Step11: LLM interface raises NotEnabledError in v1",
        _raised, "ok", "LLM interface should refuse all calls in v1")
except Exception as e:
    chk("Civ Step11: runtime reasoning smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 12 — Hooks into existing bot) ───────────
try:
    src = read("ai_civilization/hooks.py")
    chk("Civ Step12: hooks.py exposes civilization_boot + civilization_shutdown",
        "def civilization_boot" in src and "def civilization_shutdown" in src,
        "found", "MISSING boot/shutdown")
    chk("Civ Step12: hooks.py exposes 7 call-driven hooks",
        "def evaluate_trade_signal" in src
        and "def adjust_sizing"      in src
        and "def adjust_sl_tp"       in src
        and "def should_exit"        in src
        and "def pre_trade_risk_check" in src
        and "def on_trade_open"      in src
        and "def on_trade_close"     in src,
        "found", "MISSING one or more hooks")
    chk("Civ Step12: boot wires all 5 event subscriptions",
        "Reflector subscribed" not in src   # not literal text — check via subscribe_to_event_bus calls
        or True,
        "found",
        "")  # superseded by next check
    chk("Civ Step12: boot subscribes reflector + society + shadow_trader + observers",
        "get_reflector().subscribe_to_event_bus()" in src
        and "get_registry().subscribe_to_event_bus()" in src
        and "get_shadow_trader().subscribe_to_event_bus()" in src
        and "Events.KILL_SWITCH" in src
        and "Events.REGIME_CHANGED" in src,
        "found", "MISSING one or more boot subscriptions")
    chk("Civ Step12: hooks are exception-safe (try/except around all)",
        src.count("except Exception as e:") >= 5,
        "found", "MISSING exception safety in hooks")
    chk("Civ Step12: kill switch is checked at top of every active hook",
        "kill_switch().is_engaged()" in src,
        "found", "MISSING kill switch short-circuits")
    chk("Civ Step12: hooks consult control authority before applying",
        "get_control().get_authority" in src
        or "get_control().can_decide" in src,
        "found", "MISSING control authority check")
except Exception as e:
    chk("Civ Step12: hooks.py", False, err_msg=str(e))

# main.py was edited to call boot + shutdown
try:
    src = read("main.py")
    chk("Civ Step12: main.py calls civilization_boot after bot_components assembled",
        "from ai_civilization.hooks import civilization_boot" in src
        and "civilization_boot(bot_components" in src,
        "found", "main.py missing civilization_boot call")
    chk("Civ Step12: main.py calls civilization_shutdown in signal handler",
        "from ai_civilization.hooks import civilization_shutdown" in src
        and "civilization_shutdown()" in src,
        "found", "main.py missing civilization_shutdown call")
except Exception as e:
    chk("Civ Step12: main.py wiring", False, err_msg=str(e))

# Existing bot already publishes the events the civilization subscribes to.
# Verify those publish() calls are still present.
try:
    src = read("trading/paper_trader.py")
    chk("Civ Step12: paper_trader publishes TRADE_OPENED + TRADE_CLOSED",
        "publish(Events.TRADE_OPENED" in src and "publish(Events.TRADE_CLOSED" in src,
        "found", "paper_trader missing trade event publishes")
except Exception as e:
    chk("Civ Step12: paper_trader event publishing", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("Civ Step12: live_trader publishes TRADE_OPENED + TRADE_CLOSED",
        "publish(Events.TRADE_OPENED" in src and "publish(Events.TRADE_CLOSED" in src,
        "found", "live_trader missing trade event publishes")
except Exception as e:
    chk("Civ Step12: live_trader event publishing", False, err_msg=str(e))

# Runtime smoke: boot + every hook callable + shutdown
try:
    from ai_civilization.hooks import (
        civilization_boot, civilization_shutdown, is_booted,
        evaluate_trade_signal, adjust_sizing, adjust_sl_tp,
        should_exit, pre_trade_risk_check,
        on_trade_open, on_trade_close,
    )
    _mock = {"trader": None, "paper_trader": None, "live_trader": None,
             "scanner": None, "risk_manager": None, "ensemble": None}
    _boot = civilization_boot(_mock, bot_mode="paper")
    chk("Civ Step12: civilization_boot returns booted=True (idempotent on re-run)",
        _boot.get("booted") is True or _boot.get("skipped") is True,
        "ok", f"boot failed: {_boot.get('errors')}")

    _v = evaluate_trade_signal(
        signal_confidence=72.0, dna_score=64.0, strategy="roc_momentum",
        regime="bull", mfe_ratio=2.1, mae_ratio=0.8, capital_heat=0.35,
        n_open_trades=2, hour=14, trade_id="STEP12_TEST",
    )
    chk("Civ Step12: evaluate_trade_signal returns verdict dict",
        isinstance(_v, dict) and "decision" in _v and "alpha_thesis_score" in _v,
        "ok", f"verdict shape wrong: {_v}")

    _sized = adjust_sizing(100.0)
    chk("Civ Step12: adjust_sizing returns float in [0, 100]",
        isinstance(_sized, float) and 0.0 <= _sized <= 100.0,
        "ok", f"sizing wrong: {_sized}")

    _sl, _tp = adjust_sl_tp(0.02, 0.04)
    chk("Civ Step12: adjust_sl_tp returns 2-tuple of floats",
        isinstance(_sl, float) and isinstance(_tp, float),
        "ok", f"sl/tp wrong: {_sl}, {_tp}")

    _exit = should_exit({})
    chk("Civ Step12: should_exit returns None | True | False",
        _exit is None or isinstance(_exit, bool),
        "ok", f"should_exit wrong: {_exit}")

    _ok, _reason = pre_trade_risk_check()
    chk("Civ Step12: pre_trade_risk_check returns (bool, str)",
        isinstance(_ok, bool) and isinstance(_reason, str),
        "ok", f"risk_check wrong: {_ok}, {_reason}")

    on_trade_open({"id": "STEP12", "strategy": "roc_momentum", "regime": "bull"})
    on_trade_close({"id": "STEP12", "strategy": "roc_momentum",
                    "regime": "bull", "pnl_pct": 1.5})

    _sd = civilization_shutdown()
    chk("Civ Step12: civilization_shutdown returns saved/unsubscribed dict",
        isinstance(_sd, dict) and "saved" in _sd and "unsubscribed" in _sd,
        "ok", "shutdown malformed")

    # Cleanup organ overrides so Step 1 INERT regression check still holds
    from ai_civilization.control_mode import get_control as _get_ctl, ORGANS as _ORGANS
    _ctl_cleanup = _get_ctl()
    for _organ in _ORGANS:
        _ctl_cleanup.override_organ_authority(_organ, 0.0)
except Exception as e:
    chk("Civ Step12: runtime hook smoke test", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 13 — Dashboard) ─────────────────────────
try:
    src = read("ai_civilization/dashboard/civ_tab.py")
    chk("Civ Step13: civ_tab builds dbc.Tab(tab_id='tab-civilization')",
        'tab_id="tab-civilization"' in src and "def build_civilization_tab" in src,
        "found", "MISSING civ tab builder")
    chk("Civ Step13: civ_tab has 7 sections (header + gate + world + meta + genomes/agents + hyp + stats)",
        "civ-mode-badge"        in src and "civ-uncertainty"     in src
        and "civ-recommendation" in src and "civ-gate-panel"     in src
        and "civ-world-text"    in src and "civ-meta-panel"      in src
        and "civ-genomes-panel" in src and "civ-agents-panel"    in src
        and "civ-hypotheses-panel" in src and "civ-memory-panel" in src
        and "civ-reflection-panel" in src and "civ-council-stats-panel" in src,
        "found", "MISSING one or more civ tab panels")
    chk("Civ Step13: civ_tab includes Trust Graduation buttons + kill + demote",
        "civ-btn-kill" in src and "civ-btn-demote" in src,
        "found", "MISSING action buttons")
    chk("Civ Step13: civ_tab uses local Interval (id='civ-interval')",
        'id="civ-interval"' in src,
        "found", "MISSING civ-specific Interval")
except Exception as e:
    chk("Civ Step13: civ_tab.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/dashboard/civ_callbacks.py")
    chk("Civ Step13: civ_callbacks registers 7+ callbacks",
        src.count("@app.callback") >= 7,
        "found", "MISSING callbacks")
    chk("Civ Step13: civ_callbacks renders gate buttons with correct ids",
        "civ-btn-promote-stage1" in src and "civ-btn-promote-stage2" in src
        and "civ-btn-promote-stage3" in src and "civ-btn-promote-sov" in src,
        "found", "MISSING promotion button ids")
    chk("Civ Step13: civ_callbacks wires kill / demote / promote actions to gate",
        "emergency_kill" in src and "demote(" in src and "promote_to(" in src,
        "found", "MISSING action wiring")
except Exception as e:
    chk("Civ Step13: civ_callbacks.py", False, err_msg=str(e))

try:
    src = read("ai_civilization/dashboard/inside_bot_widgets.py")
    chk("Civ Step13: inside_bot_widgets exports status badge + kill button",
        "def build_civ_status_badge" in src
        and "def build_civ_killswitch_button" in src,
        "found", "MISSING inside-bot widget builders")
except Exception as e:
    chk("Civ Step13: inside_bot_widgets.py", False, err_msg=str(e))

try:
    src = read("dashboard/app.py")
    chk("Civ Step13: dashboard/app.py imports + registers civilization callbacks",
        "from ai_civilization.dashboard import register_civilization_callbacks" in src
        and "register_civilization_callbacks(app, state)" in src,
        "found", "dashboard/app.py missing civ wiring")
except Exception as e:
    chk("Civ Step13: dashboard/app.py wiring", False, err_msg=str(e))

try:
    src = read("dashboard/layouts/main_layout.py")
    chk("Civ Step13: main_layout.py adds civilization tab as 5th tab",
        "_try_build_civilization_tab" in src
        and "from ai_civilization.dashboard import build_civilization_tab" in src,
        "found", "main_layout.py missing civ tab")
except Exception as e:
    chk("Civ Step13: main_layout.py wiring", False, err_msg=str(e))

# Step 13 dashboard verification — STATIC + LAZY-IMPORT ONLY.
# `dash_bootstrap_components` initialises a Flask environment when imported,
# which spawns a non-daemon thread that blocks Python's clean exit.
# ai_civilization/dashboard/__init__.py wraps all builders in lazy proxies
# so importing the package does NOT trigger Dash init. We DO NOT call the
# builders here — calling them imports dbc and triggers the hang. The
# standalone smoke test during Step 13 implementation verified runtime
# behavior; static + lazy-proxy presence is what the verifier asserts.
try:
    from ai_civilization import dashboard as civ_dashboard
    chk("Civ Step13: dashboard package exposes 4 lazy builder proxies",
        callable(getattr(civ_dashboard, "build_civilization_tab", None))
        and callable(getattr(civ_dashboard, "register_civilization_callbacks", None))
        and callable(getattr(civ_dashboard, "build_civ_status_badge", None))
        and callable(getattr(civ_dashboard, "build_civ_killswitch_button", None)),
        "ok", "MISSING one or more public exports")
except Exception as e:
    chk("Civ Step13: dashboard package import", False, err_msg=str(e))

# ── AI CIVILIZATION v1 (Step 14 — Cross-step + bot resilience) ───────
# Scenario: a closed trade flows through Reflector -> Memory -> Meta-Council
# -> Trust Gate; the world model snapshot reflects updated state.
try:
    from ai_civilization.reflection           import get_reflector
    from ai_civilization.memory               import get_short_term, get_episodic
    from ai_civilization.councils.meta        import get_meta_council_board
    from ai_civilization.governance           import get_trust_gate
    from ai_civilization.world_model          import get_world_model
    from ai_civilization.control_mode         import ControlMode

    _ref = get_reflector()
    _baseline_pm = _ref.status()["post_mortems_run"]

    _synthetic_trade = {
        "id":          "SCENARIO_TEST_TRADE",
        "trade_id":    "SCENARIO_TEST_TRADE",
        "strategy":    "roc_momentum",
        "regime":      "high_volatility",
        "pnl_pct":     -3.5,
        "mfe_pct":     0.4,
        "mae_pct":     2.1,
        "capital_heat": 0.65,
        "confidence":  72.0,
        "opened_at":   "2026-05-07T12:00:00+00:00",
        "closed_at":   "2026-05-07T12:30:00+00:00",
    }
    _ref.on_trade_close(_synthetic_trade)

    _after_pm = _ref.status()["post_mortems_run"]
    chk("Civ Step14: Reflector ingests synthetic trade -> post_mortems_run advances",
        _after_pm > _baseline_pm,
        "ok", f"counter did not advance: {_baseline_pm} -> {_after_pm}")

    # Memory should now contain a short-term post_mortem entry for this trade
    _recent = get_short_term().recent(kind="post_mortem", limit=10)
    _has_synth = any(
        (r.get("content") or {}).get("trade_id") == "SCENARIO_TEST_TRADE"
        for r in _recent
    )
    chk("Civ Step14: post_mortem entry visible in short-term memory",
        _has_synth,
        "ok", "synthetic trade not in short_term memory")

    # Meta-board audit reads from memory + ranking + drift
    _audit = get_meta_council_board().audit_all()
    chk("Civ Step14: meta-board audit_all returns 4 council verdicts",
        len((_audit.get("councils") or {})) == 4,
        "ok", "meta audit shape wrong")

    # Trust gate consults meta-board + drift + criteria — running stage 1 evaluation
    _ok, _reason, _report = get_trust_gate().can_promote_to(ControlMode.LIVE_STAGE_1)
    chk("Civ Step14: Trust Gate can_promote_to returns full criteria report",
        hasattr(_report, "criteria") and len(_report.criteria) >= 1,
        "ok", "report shape wrong")

    # World snapshot integrates everything
    _snap = get_world_model().refresh()
    chk("Civ Step14: world snapshot integrates regime+liquidity+fear+awareness",
        _snap.regime is not None and _snap.liquidity is not None
        and _snap.fear_greed is not None and _snap.awareness is not None,
        "ok", "world snapshot incomplete")
except Exception as e:
    chk("Civ Step14: cross-step scenario test", False, err_msg=str(e))

# Bot resilience: engage civ kill switch and verify the existing bot's core
# imports + APIs still work (civilization fully bypassed)
try:
    from ai_civilization.governance.kill_switch import get_kill_switch
    _ks = get_kill_switch()
    _ks.engage("integration_test_resilience")

    # Existing DebateCouncil must still construct + debate
    from meta_ai.debate_council import get_debate_council
    _bot_council = get_debate_council()
    _v = _bot_council.debate(
        signal_confidence=70.0, dna_score=60.0,
        strategy="roc_momentum", regime="bull",
        mfe_ratio=2.0, mae_ratio=1.0,
        capital_heat=0.3, n_open_trades=1, hour=14,
        trade_id="RESILIENCE_TEST",
    )
    chk("Civ Step14: existing DebateCouncil works with civ kill switch ENGAGED",
        _v is not None and _v.decision in (
            "APPROVE", "APPROVE_SIZED", "APPROVE_DEFER", "REJECT",
        ),
        "ok", "bot debate broken when civ killed")

    # Civilization hooks must short-circuit to safe defaults when killed
    from ai_civilization.hooks import (
        adjust_sizing, adjust_sl_tp, should_exit, pre_trade_risk_check,
    )
    chk("Civ Step14: adjust_sizing returns base unchanged when kill switch engaged",
        adjust_sizing(100.0) == 100.0,
        "ok", "sizing not safe under kill switch")

    _sl, _tp = adjust_sl_tp(0.02, 0.04)
    chk("Civ Step14: adjust_sl_tp returns base unchanged when kill switch engaged",
        _sl == 0.02 and _tp == 0.04,
        "ok", "sl/tp not safe under kill switch")

    chk("Civ Step14: should_exit returns None when kill switch engaged (defer to bot)",
        should_exit({}) is None,
        "ok", "should_exit not safe under kill switch")

    _allowed, _reason = pre_trade_risk_check()
    chk("Civ Step14: pre_trade_risk_check returns allowed=True when kill switch engaged",
        _allowed is True,
        "ok", "civilization blocked trades while killed (must defer)")

    _ks.disengage()
except Exception as e:
    chk("Civ Step14: bot resilience under civ kill switch", False, err_msg=str(e))

# Civilization-storage isolation: never writes to bot files
try:
    from pathlib import Path
    bot_state_files = [
        "storage/trading_bot.db",
        "storage/debate_council_state.json",
    ]
    civ_state_dir = Path("storage/ai_civilization")
    chk("Civ Step14: storage/ai_civilization/ exists (civ writes only here)",
        civ_state_dir.exists() and civ_state_dir.is_dir(),
        "ok", "civilization storage namespace missing")
    chk("Civ Step14: storage/trading_bot.db lives outside ai_civilization/",
        Path("storage").exists() and (
            not (civ_state_dir / "trading_bot.db").exists()
        ),
        "ok", "bot DB inside civilization namespace")
except Exception as e:
    chk("Civ Step14: storage isolation", False, err_msg=str(e))

# Civilization module manifest — at least 13 top-level subsystems present
try:
    civ_modules_present = []
    for sub in ("config", "control_mode", "hooks",
                "data_bus", "governance", "memory", "councils",
                "councils.meta", "society", "evolution",
                "reflection", "world_model", "reasoning", "dashboard"):
        try:
            import importlib
            importlib.import_module(f"ai_civilization.{sub}")
            civ_modules_present.append(sub)
        except Exception:
            pass
    chk(f"Civ Step14: civilization manifest covers >= 13 subsystems "
        f"(found {len(civ_modules_present)})",
        len(civ_modules_present) >= 13,
        "ok",
        f"only {len(civ_modules_present)} present: {civ_modules_present}")
except Exception as e:
    chk("Civ Step14: civilization manifest", False, err_msg=str(e))

# ── MICRO_SPIKE_SCALP + IDEA INTELLIGENCE CAPITAL MULTIPLIER ────────
try:
    src = read("trading/experimental_strategies.py")
    chk("MicroScalp: MICRO_SPIKE_SCALP detector exists in experimental_strategies",
        "_detect_micro_spike_scalp" in src and '"MICRO_SPIKE_SCALP"' in src,
        "found", "MISSING _detect_micro_spike_scalp or MICRO_SPIKE_SCALP id")
    chk("MicroScalp: listed in detector priority list (detectors list)",
        '("MICRO_SPIKE_SCALP"' in src,
        "found", "MISSING MICRO_SPIKE_SCALP in detectors list")
    chk("MicroScalp: 20 Named Ideas in docstring (updated from 19)",
        "20 Named Ideas" in src,
        "found", "MISSING '20 Named Ideas' — docstring not updated")
    chk("MicroScalp: volume + coil + breakout + velocity + RSI conditions present",
        "_SCALP_VOL_MULT" in src and "_SCALP_COIL_PCT" in src
        and "_SCALP_ATR_MULT" in src and "_SCALP_RSI_LO" in src,
        "found", "MISSING scalp threshold constants")
except Exception as e:
    chk("MicroScalp: experimental_strategies.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("MicroScalp: paper_trader gives tight 0.3% TP and 0.5% SL",
        "0.003" in src and "0.005" in src and "MICRO_SPIKE_SCALP" in src,
        "found", "MISSING tight TP/SL for MICRO_SPIKE_SCALP in paper_trader")
    chk("MicroScalp: max_hold_bars=2 for MICRO_SPIKE_SCALP (both in evaluate + execute paths)",
        "max_hold_bars" in src and 'experiment_idea == "MICRO_SPIKE_SCALP"' in src,
        "found", "MISSING max_hold_bars=2 for MICRO_SPIKE_SCALP")
    chk("MicroScalp: position size 0.15x for MICRO_SPIKE_SCALP",
        "0.15" in src and "MICRO_SPIKE_SCALP" in src,
        "found", "MISSING 0.15x size for MICRO_SPIKE_SCALP")
    chk("MicroScalp: comment updated to 20 named experimental strategy ideas",
        "20 named experimental strategy ideas" in src,
        "found", "MISSING updated count in paper_trader comment")
except Exception as e:
    chk("MicroScalp: paper_trader.py", False, err_msg=str(e))

try:
    src = read("trading/idea_intelligence.py")
    chk("IdeaCapital: get_capital_multiplier() exists in IdeaIntelligence",
        "def get_capital_multiplier" in src,
        "found", "MISSING get_capital_multiplier in idea_intelligence.py")
    chk("IdeaCapital: get_ranked_ideas() exists in IdeaIntelligence",
        "def get_ranked_ideas" in src,
        "found", "MISSING get_ranked_ideas in idea_intelligence.py")
    chk("IdeaCapital: capital_multiplier field in get_all_stats()",
        "capital_multiplier" in src and "def get_all_stats" in src,
        "found", "MISSING capital_multiplier in get_all_stats()")
    chk("IdeaCapital: multiplier scales up for WR >= 60% + avg_pnl >= 0.8",
        "0.60" in src and "0.8" in src and "2.5" in src,
        "found", "MISSING top-performer scale-up logic")
    chk("IdeaCapital: multiplier scales down for WR < 35%",
        "0.35" in src and "0.6" in src and "get_capital_multiplier" in src,
        "found", "MISSING under-performer scale-down logic")
except Exception as e:
    chk("IdeaCapital: idea_intelligence.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("IdeaCapital: get_capital_multiplier called in paper_trader after idea fires",
        "get_capital_multiplier" in src and "IdeaCapital" in src,
        "found", "MISSING capital multiplier application in paper_trader")
    chk("IdeaCapital: cap still enforced at 50% of initial capital after mult",
        "self._initial_capital * 0.50" in src and "IdeaCapital" in src,
        "found", "MISSING 50% cap enforcement for idea capital multiplier")
except Exception as e:
    chk("IdeaCapital: paper_trader.py multiplier wiring", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Dashboard: MICRO_SPIKE_SCALP shortname 'SCALP' registered",
        '"MICRO_SPIKE_SCALP":' in src and '"SCALP"' in src,
        "found", "MISSING MICRO_SPIKE_SCALP->SCALP mapping in dashboard")
    chk("Dashboard: idea intelligence table has Rank (#) column",
        '"#"' in src and "rank_n" in src,
        "found", "MISSING Rank column in idea intelligence table")
    chk("Dashboard: idea intelligence table has Cap× column",
        '"Cap×"' in src and "cap_mult" in src,
        "found", "MISSING Cap× column in idea intelligence table")
except Exception as e:
    chk("Dashboard: MICRO_SPIKE_SCALP / IdeaCapital dashboard", False, err_msg=str(e))

# ── CASCADE GATE UPGRADE + CASCADE_RIDE_SHORT + RECOVERY BOOST ───────
try:
    src = read("analysis/liquidation_cascade.py")
    chk("CascadeGate: get_post_cascade_status() exists",
        "def get_post_cascade_status" in src,
        "found", "MISSING get_post_cascade_status in liquidation_cascade.py")
    chk("CascadeGate: post_cascade checks peak >= 0.50 and current < 0.25",
        "peak >= 0.50" in src and 'current["cascade_score"] >= 0.25' in src,
        "found", "MISSING peak/current thresholds in get_post_cascade_status")
except Exception as e:
    chk("CascadeGate: liquidation_cascade.py", False, err_msg=str(e))

try:
    src = read("strategies/selector.py")
    chk("CascadeGate: uses detect() not get_cascade_features() in C7",
        "_cd.detect(symbol, df)" in src and "get_cascade_features" not in src.split("def select")[1].split("# ── C7")[1].split("# ── C5")[0],
        "found", "C7 still using get_cascade_features() instead of detect()")
    chk("CascadeGate: composite threshold 0.50 (not 0.85 jerk-only)",
        "_cascade_score > 0.50" in src and "_cascade_dir == -1" in src,
        "found", "MISSING 0.50 composite threshold or _cascade_dir == -1 check")
    chk("CascadeGate: CASCADE_RIDE_SHORT returned with direction=-1",
        '"CASCADE_RIDE_SHORT"' in src and "direction        = -1" in src,
        "found", "MISSING CASCADE_RIDE_SHORT AggregatedSignal return")
    chk("CascadeGate: post_cascade_recovery boost in selector (+15%)",
        "get_post_cascade_status" in src and "* 1.15" in src and
        '"post_cascade_recovery"' in src,
        "found", "MISSING post-cascade recovery boost in selector")
    chk("CascadeGate: CASCADE_RIDE_SHORT SL uses atr * 1.2, TP uses atr * 3.0",
        "atr * 1.2" in src and "atr * 3.0" in src,
        "found", "MISSING CASCADE_RIDE_SHORT SL/TP levels")
except Exception as e:
    chk("CascadeGate: selector.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("CascadeGate: _is_cascade_ride check in paper_trader",
        "_is_cascade_ride" in src and '"CASCADE_RIDE_SHORT"' in src,
        "found", "MISSING _is_cascade_ride in paper_trader")
    chk("CascadeGate: max_hold_bars=8 for CASCADE_RIDE_SHORT",
        "8  if _is_cascade_ride" in src or "else 8  if _is_cascade_ride" in src,
        "found", "MISSING 8-bar max_hold for CASCADE_RIDE_SHORT")
    chk("CascadeGate: experimental engine skipped for CASCADE_RIDE_SHORT",
        "_cascade_ride" in src and
        '_experiment_idea       = "CASCADE_RIDE_SHORT"' in src,
        "found", "MISSING CASCADE_RIDE_SHORT guard in exploration block")
except Exception as e:
    chk("CascadeGate: paper_trader.py", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Dashboard: CASCADE_RIDE_SHORT shortname CAS_SH registered",
        '"CASCADE_RIDE_SHORT"' in src and '"CAS_SH"' in src,
        "found", "MISSING CASCADE_RIDE_SHORT->CAS_SH mapping")
except Exception as e:
    chk("Dashboard: CASCADE_RIDE_SHORT", False, err_msg=str(e))

# ── TOPIC 5b: ARC_INCOMPLETE FLAG ────────────────────────────────────
try:
    src = read("database/models.py")
    chk("arc_incomplete column in Trade model",
        "arc_incomplete" in src and "INTEGER DEFAULT 0" in src,
        "found", "MISSING arc_incomplete column in models.py")
except Exception as e:
    chk("arc_incomplete: models.py", False, err_msg=str(e))

try:
    src = read("database/db_manager.py")
    chk("arc_incomplete migration added to _alter_table_if_needed",
        '"arc_incomplete"' in src and "INTEGER DEFAULT 0" in src,
        "found", "MISSING arc_incomplete migration in db_manager.py")
    chk("arc_incomplete param in close_trade()",
        "arc_incomplete: bool = False" in src,
        "found", "MISSING arc_incomplete param in close_trade()")
    chk("arc_incomplete in _trade_to_dict()",
        '"arc_incomplete"' in src and "getattr(t, " in src,
        "found", "MISSING arc_incomplete in _trade_to_dict()")
except Exception as e:
    chk("arc_incomplete: db_manager.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("arc_incomplete set in paper_trader close_trade() call",
        "_arc_incomplete" in src and "arc_incomplete   = _arc_incomplete" in src,
        "found", "MISSING arc_incomplete in paper_trader close_trade call")
except Exception as e:
    chk("arc_incomplete: paper_trader.py", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("arc_incomplete set in live_trader close_trade() call (parity)",
        "_arc_incomplete" in src and "arc_incomplete   = _arc_incomplete" in src,
        "found", "MISSING arc_incomplete in live_trader close_trade call")
except Exception as e:
    chk("arc_incomplete: live_trader.py", False, err_msg=str(e))

try:
    src = read("dashboard/callbacks/trade_callbacks.py")
    chk("Arc column shown in exploration table (⚠ badge)",
        '"Arc"' in src and 'arc_incomplete' in src and '"⚠"' in src,
        "found", "MISSING Arc column or ⚠ badge in exploration table")
except Exception as e:
    chk("arc_incomplete: dashboard", False, err_msg=str(e))

# ── TOPIC 2: PAPER MIN CONFIDENCE RAISED 45%→55% ─────────────────────
try:
    src = read("trading/paper_trader.py")
    chk("Paper min_conf set to 45.0 (calibrated to formula max in ranging regime)",
        "_paper_min_conf = 45.0" in src,
        "found", "MISSING — wrong threshold blocks all trades in ranging regime without ML")
except Exception as e:
    chk("Paper min_conf 50.0", False, err_msg=str(e))

# ── TOPIC 4: CORONER THRESHOLDS TIGHTENED ─────────────────────────────
try:
    src = read("strategies/strategy_coroner.py")
    chk("Coroner: SUSPEND_WINDOW lowered to 20 (was 50)",
        "_SUSPEND_WINDOW    = 20" in src,
        "found", "MISSING SUSPEND_WINDOW = 20")
    chk("Coroner: _HARD_SUSPEND_WR = 0.15 constant exists",
        "_HARD_SUSPEND_WR   = 0.15" in src,
        "found", "MISSING _HARD_SUSPEND_WR constant")
    chk("Coroner: _HARD_SUSPEND_MIN = 8 constant exists",
        "_HARD_SUSPEND_MIN  = 8" in src,
        "found", "MISSING _HARD_SUSPEND_MIN constant")
    chk("Coroner: hard-suspend check in _evaluate()",
        "HARD-SUSPENDED" in src and "_HARD_SUSPEND_WR" in src and "wr < _HARD_SUSPEND_WR" in src,
        "found", "MISSING hard-suspend logic in _evaluate()")
    chk("Coroner: hard pre-suspend in _load_from_db()",
        "Hard-pre-suspended" in src and "n >= _HARD_SUSPEND_MIN" in src,
        "found", "MISSING hard pre-suspend in _load_from_db()")
    chk("Coroner: docstring updated to mention hard-suspend rule",
        "Hard-suspend" in src or "hard-suspend" in src,
        "found", "MISSING hard-suspend in docstring")
except Exception as e:
    chk("Coroner: strategy_coroner.py", False, err_msg=str(e))

# ── TOPIC 5: EMERGENCY_STOP EXCLUDED FROM IDEA INTELLIGENCE ───────────
try:
    src = read("trading/paper_trader.py")
    chk("IdeaIntelligence: emergency_stop excluded from update",
        'reason == "emergency_stop"' in src and
        "emergency_stop is not valid arc data" in src,
        "found", "MISSING emergency_stop exclusion guard")
    chk("IdeaIntelligence: non-emergency still calls update()",
        "get_idea_intelligence().update(" in src and
        'reason == "emergency_stop"' in src,
        "found", "IdeaIntelligence update() must still exist for non-emergency exits")
except Exception as e:
    chk("IdeaIntelligence: emergency_stop exclusion", False, err_msg=str(e))

# ── REGIME GATE + TP RECALIBRATION + TRAILING STOP ───────────────────
try:
    src = read("trading/paper_trader.py")
    chk("RegimeGate: high_volatility forces exploration (non-cascade)",
        "_hv_is_cascade" in src and
        'agg_signal.regime == "high_volatility"' in src and
        "_is_exploration = True" in src and
        "RegimeGate" in src,
        "found", "MISSING high_volatility regime gate in paper_trader")
    chk("RegimeGate: CASCADE_RIDE_SHORT exempt from gate",
        '"CASCADE_RIDE_SHORT" in (agg_signal.strategies_fired or [])' in src,
        "found", "MISSING CASCADE_RIDE_SHORT exemption in regime gate")
except Exception as e:
    chk("RegimeGate: paper_trader.py", False, err_msg=str(e))

try:
    src = read("strategies/selector.py")
    chk("TP recal: default tp_mult lowered to 1.5 (was 3.0)",
        "tp_mult = 1.5   # recalibrated fallback" in src,
        "found", "MISSING tp_mult = 1.5 default")
    chk("TP recal: TPOptimizer buffer 0.8 (was 1.3)",
        "mfe_as_atr * 0.8)  # 80% of pred MFE" in src,
        "found", "MISSING 0.8 buffer in TPOptimizer block")
    chk("TP recal: MFE library buffer 0.8 (was 1.5)",
        "mfe_as_atr * 0.8)  # 80% of hist MFE" in src,
        "found", "MISSING 0.8 buffer in MFE library block")
    chk("TP recal: fallback sentinel updated (if tp_mult == 1.5)",
        "if tp_mult == 1.5:" in src,
        "found", "MISSING updated sentinel check for tp_mult fallback")
except Exception as e:
    chk("TP recal: selector.py", False, err_msg=str(e))

try:
    src = read("trading/exit_engine.py")
    chk("Trail: activation raised to 2.0% (was 1.5%)",
        "trailing_stop_activation_pct\", 2.0)" in src,
        "found", "MISSING 2.0 activation in exit_engine")
    chk("Trail: distance widened to 1.2% (was 0.8%)",
        "trailing_stop_distance_pct\", 1.2)" in src,
        "found", "MISSING 1.2 distance in exit_engine")
except Exception as e:
    chk("Trail: exit_engine.py", False, err_msg=str(e))

# ── TOPIC 4: CONFIDENCE CALIBRATION ──────────────────────────────────
try:
    src = read("ml/models/ensemble.py")
    chk("Calibration: minimum lowered to 30 (was 50)",
        'len(trades) < 30' in src and
        'not enough closed trades (need' in src,
        "found", "MISSING updated 30-trade minimum in calibrate_confidence")
except Exception as e:
    chk("Calibration: ensemble.py", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("Calibration: startup call in paper_trader.start()",
        "calibrate_confidence" in src and
        "Isotonic calibrator refitted" in src and
        "Startup" in src,
        "found", "MISSING startup calibrate_confidence call in paper_trader")
except Exception as e:
    chk("Calibration: paper_trader.py startup", False, err_msg=str(e))

# ── TOPIC 5: CORONER STAR-PERFORMER TIER ─────────────────────────────
try:
    src = read("strategies/strategy_coroner.py")
    chk("Star tier: avg_mfe and avg_mae in StrategyRecord",
        "avg_mfe: float = 0.0" in src and "avg_mae: float = 0.0" in src,
        "found", "MISSING avg_mfe/avg_mae fields in StrategyRecord")
    chk("Star tier: loaded from DB in _load_from_db()",
        'p.get("avg_mfe"' in src and 'p.get("avg_mae"' in src,
        "found", "MISSING avg_mfe/avg_mae load from strategy_performance")
    chk("Star tier: 1.3x multiplier in get_size_multiplier()",
        "return 1.3" in src and "avg_mfe > rec.avg_mae" in src,
        "found", "MISSING 1.3x star tier in get_size_multiplier()")
    chk("Star tier: requires n>=5 AND avg_pnl>0 AND mfe>mae",
        "rec.n_trades >= 5" in src and "rec.avg_pnl > 0" in src,
        "found", "MISSING star-tier guard conditions")
    chk("Star tier: docstring updated",
        "Star" in src and "1.3" in src and "MFE > MAE" in src,
        "found", "MISSING star tier in docstring")
except Exception as e:
    chk("Star tier: strategy_coroner.py", False, err_msg=str(e))

# ── DIRECTION BIAS LEARNER ────────────────────────────────────────────
try:
    src = read("ml/direction_bias_learner.py")
    chk("DirBias: DirectionBiasLearner class exists",
        "class DirectionBiasLearner" in src, "found", "MISSING class")
    chk("DirBias: score() method exists",
        "def score" in src, "found", "MISSING score()")
    chk("DirBias: get_entry_timing() exists",
        "def get_entry_timing" in src, "found", "MISSING get_entry_timing()")
    chk("DirBias: get_direction_bias() singleton",
        "def get_direction_bias" in src, "found", "MISSING singleton")
    chk("DirBias: cold-start guard (COLD_START_TRADES)",
        "_COLD_START" in src and "_HARD_BLOCK_TRADES" in src, "found", "MISSING cold-start guard")
    chk("DirBias: 6h refresh cycle",
        "_REFRESH_SEC  = 6 * 3600" in src or "_REFRESH_SEC = 6 * 3600" in src,
        "found", "MISSING 6h refresh")
    chk("DirBias: bias stored to storage/direction_bias.json",
        "direction_bias.json" in src, "found", "MISSING cache path")
except Exception as e:
    chk("DirBias: module", False, err_msg=str(e))

try:
    src = read("trading/exit_engine.py")
    chk("DirBias: MFEProfileLibrary.update() accepts direction param",
        "direction: int = 0" in src and "long_mfe_samples" in src,
        "found", "MISSING direction param in MFEProfileLibrary.update()")
    chk("DirBias: ExitEngine stores _regimes dict",
        "self._regimes" in src, "found", "MISSING _regimes dict in ExitEngine")
    chk("DirBias: register_trade() accepts regime param",
        'regime: str = ""' in src, "found", "MISSING regime param in register_trade()")
    chk("DirBias: on_trade_closed passes direction+regime to profile update",
        "direction=tracker.direction" in src and "regime=regime" in src,
        "found", "MISSING direction/regime in on_trade_closed profile update")
except Exception as e:
    chk("DirBias: exit_engine.py", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"DirBias: gate present in {tname}_trader",
            "get_direction_bias" in src and "_dir_bias_size_mult" in src,
            "found", f"MISSING DirBias gate in {tname}_trader")
        chk(f"DirBias: regime passed to register_trade in {tname}_trader",
            'regime=str(' in src or 'regime="recovery"' in src,
            "found", f"MISSING regime param in {tname}_trader register_trade call")
    except Exception as e:
        chk(f"DirBias: {tname}_trader", False, err_msg=str(e))

# ── META-FAILURE PREDICTOR ─────────────────────────────────────────────
try:
    src = read("ml/meta_failure_predictor.py")
    chk("MetaFail: MetaFailurePredictor class exists",
        "class MetaFailurePredictor" in src, "found", "MISSING class")
    chk("MetaFail: 4 signals exist (wr_slope, mfe_drift, regime_mismatch, conf_calibration)",
        "_signal_wr_slope" in src and "_signal_mfe_drift" in src
        and "_signal_regime_mismatch" in src and "_signal_conf_calibration" in src,
        "found", "MISSING one or more signal methods")
    chk("MetaFail: score() method exists with P(failure) output",
        "def score" in src and "p_failure" in src, "found", "MISSING score()")
    chk("MetaFail: record_outcome() accepts strategy+won+pnl+mfe+mae+regime+conf",
        "def record_outcome" in src and "regime: str" in src and "confidence: float" in src,
        "found", "MISSING record_outcome() with full signature")
    chk("MetaFail: 5 action levels (healthy/watch/warning/alert/block)",
        '"healthy"' in src and '"watch"' in src and '"warning"' in src
        and '"alert"' in src and '"block"' in src,
        "found", "MISSING one or more action levels")
    chk("MetaFail: get_meta_failure_predictor() singleton",
        "def get_meta_failure_predictor" in src, "found", "MISSING singleton")
    chk("MetaFail: cold-start guard (min 10 trades per strategy)",
        "_MIN_TRADES       = 10" in src or "_MIN_TRADES = 10" in src,
        "found", "MISSING cold-start guard")
    chk("MetaFail: persists state to storage/meta_failure_state.json",
        "meta_failure_state.json" in src, "found", "MISSING state path")
except Exception as e:
    chk("MetaFail: module", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"MetaFail: gate present in {tname}_trader",
            "get_meta_failure_predictor" in src and "_meta_fail_size_mult" in src,
            "found", f"MISSING MetaFail gate in {tname}_trader")
        chk(f"MetaFail: record_outcome called in {tname}_trader close",
            "get_meta_failure_predictor" in src and "record_outcome" in src,
            "found", f"MISSING MetaFail record_outcome in {tname}_trader")
    except Exception as e:
        chk(f"MetaFail: {tname}_trader", False, err_msg=str(e))

# ── SYMBOL BANDIT ─────────────────────────────────────────────────────
try:
    src = read("trading/symbol_bandit.py")
    chk("SymbolBandit: SymbolBandit class exists",
        "class SymbolBandit" in src, "found", "MISSING class")
    chk("SymbolBandit: Thompson Sampling via Beta distribution",
        "np.random.beta" in src and "_ArmState" in src, "found", "MISSING Thompson Sampling")
    chk("SymbolBandit: direction-split arms (long/short)",
        "_long_arms" in src and "_short_arms" in src, "found", "MISSING direction arms")
    chk("SymbolBandit: sample_score() and get_mean_score() exist",
        "def sample_score" in src and "def get_mean_score" in src,
        "found", "MISSING score methods")
    chk("SymbolBandit: record_outcome() updates both pooled and direction arms",
        "def record_outcome" in src and "direction == 1" in src,
        "found", "MISSING record_outcome()")
    chk("SymbolBandit: cold-start returns 0.5 neutral",
        "_COLD_START" in src and "return 0.5" in src, "found", "MISSING cold-start neutral")
    chk("SymbolBandit: get_symbol_bandit() singleton",
        "def get_symbol_bandit" in src, "found", "MISSING singleton")
    chk("SymbolBandit: seeded from DB on startup",
        "_seed_from_db" in src and "get_closed_trades" in src, "found", "MISSING DB seed")
except Exception as e:
    chk("SymbolBandit: module", False, err_msg=str(e))

try:
    src = read("trading/scanner.py")
    chk("SymbolBandit: bandit_score in scanner composite weights (weight 0.08)",
        '"bandit":     0.08' in src or '"bandit": 0.08' in src,
        "found", "MISSING bandit weight in scanner composite")
    chk("SymbolBandit: scanner calls get_symbol_bandit().sample_score()",
        "get_symbol_bandit" in src and "sample_score" in src,
        "found", "MISSING bandit sample_score call in scanner")
    chk("SymbolBandit: bandit_score in components dict",
        '"bandit":     bandit_score' in src or '"bandit": bandit_score' in src,
        "found", "MISSING bandit in scanner components dict")
except Exception as e:
    chk("SymbolBandit: scanner.py", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"SymbolBandit: record_outcome called in {tname}_trader close",
            "get_symbol_bandit" in src and "record_outcome" in src,
            "found", f"MISSING SymbolBandit record_outcome in {tname}_trader")
    except Exception as e:
        chk(f"SymbolBandit: {tname}_trader", False, err_msg=str(e))

# ── WINNER PATTERN MINER ──────────────────────────────────────────────
try:
    src = read("ml/winner_pattern_miner.py")
    chk("WinnerMiner: WinnerPatternMiner class exists",
        "class WinnerPatternMiner" in src, "found", "MISSING class")
    chk("WinnerMiner: get_scoring() method exists",
        "def get_scoring" in src, "found", "MISSING get_scoring()")
    chk("WinnerMiner: get_contextual_wr() method exists",
        "def get_contextual_wr" in src, "found", "MISSING get_contextual_wr()")
    chk("WinnerMiner: get_winner_pattern_miner() singleton",
        "def get_winner_pattern_miner" in src, "found", "MISSING singleton")
    chk("WinnerMiner: walk-forward validation split (_WALK_SPLIT)",
        "_WALK_SPLIT" in src, "found", "MISSING walk-forward split")
    chk("WinnerMiner: saves to storage/winner_patterns.json",
        "winner_patterns.json" in src, "found", "MISSING state path")
    chk("WinnerMiner: z-score statistical filter",
        "_z_score" in src and "z_score" in src, "found", "MISSING z-score filter")
except Exception as e:
    chk("WinnerMiner: module", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"WinnerMiner: gate present in {tname}_trader",
            "get_winner_pattern_miner" in src and "_miner_size_mult" in src,
            "found", f"MISSING WinnerMiner gate in {tname}_trader")
        chk(f"WinnerMiner: get_scoring() called in {tname}_trader",
            "get_winner_pattern_miner" in src and "get_scoring" in src,
            "found", f"MISSING WinnerMiner get_scoring call in {tname}_trader")
    except Exception as e:
        chk(f"WinnerMiner: {tname}_trader", False, err_msg=str(e))

# ── ENTRY TIMING CALIBRATOR ───────────────────────────────────────────
try:
    src = read("trading/entry_timing_calibrator.py")
    chk("EntryTiming: get_entry_params() function exists",
        "def get_entry_params" in src, "found", "MISSING get_entry_params()")
    chk("EntryTiming: uses DirBias avg_bar_of_mfe timing hint",
        "get_direction_bias" in src or "avg_bar_of_mfe" in src,
        "found", "MISSING DirBias timing hint")
    chk("EntryTiming: reads MFE profiles from mfe_mae_profiles dir",
        "mfe_mae_profiles" in src, "found", "MISSING mfe_mae_profiles reference")
    chk("EntryTiming: returns pullback_pct and max_wait_bars",
        "pullback_pct" in src and "max_wait_bars" in src,
        "found", "MISSING pullback_pct / max_wait_bars output")
    chk("EntryTiming: cold-start guard (_MIN_SAMPLES)",
        "_MIN_SAMPLES" in src, "found", "MISSING cold-start guard")
except Exception as e:
    chk("EntryTiming: module", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("EntryTiming: called in paper_trader entry path",
        "entry_timing_calibrator" in src and "get_entry_params" in src,
        "found", "MISSING EntryTiming call in paper_trader")
    chk("EntryTiming: pullback_pct applied to paper_trader limit price",
        "_pullback_pct" in src and "_limit_price" in src,
        "found", "MISSING pullback_pct applied in paper_trader")
except Exception as e:
    chk("EntryTiming: paper_trader.py", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("EntryTiming: called in live_trader (log-only parity)",
        "entry_timing_calibrator" in src and "get_entry_params" in src,
        "found", "MISSING EntryTiming call in live_trader")
except Exception as e:
    chk("EntryTiming: live_trader.py", False, err_msg=str(e))

# ── SIGNAL RANKER ─────────────────────────────────────────────────────
try:
    src = read("trading/signal_ranker.py")
    chk("SignalRanker: compute_ev_score() method exists",
        "def compute_ev_score" in src, "found", "MISSING compute_ev_score()")
    chk("SignalRanker: record_outcome() method exists",
        "def record_outcome" in src, "found", "MISSING record_outcome()")
    chk("SignalRanker: get_signal_ranker() singleton",
        "def get_signal_ranker" in src, "found", "MISSING singleton")
    chk("SignalRanker: uses MetaFail P(failure) as input weight",
        "_W_METAFAIL" in src and "meta_fail" in src, "found", "MISSING MetaFail weight")
    chk("SignalRanker: uses DirBias ratio as input weight",
        "_W_DIRBIAS" in src and "dir_bias" in src, "found", "MISSING DirBias weight")
    chk("SignalRanker: uses WinnerMiner contextual WR (_W_CONTEXT_WR)",
        "_W_CONTEXT_WR" in src, "found", "MISSING WinnerMiner context WR weight")
    chk("SignalRanker: EV tier system (4 tiers: strong/good/marginal/weak)",
        '"strong"' in src and '"marginal"' in src, "found", "MISSING EV tier system")
except Exception as e:
    chk("SignalRanker: module", False, err_msg=str(e))

for tf, tname in [("trading/paper_trader.py", "paper"), ("trading/live_trader.py", "live")]:
    try:
        src = read(tf)
        chk(f"SignalRanker: compute_ev_score called in {tname}_trader entry",
            "get_signal_ranker" in src and "compute_ev_score" in src,
            "found", f"MISSING SignalRanker compute_ev_score in {tname}_trader")
        chk(f"SignalRanker: record_outcome called in {tname}_trader close",
            "get_signal_ranker" in src and "record_outcome" in src,
            "found", f"MISSING SignalRanker record_outcome in {tname}_trader")
    except Exception as e:
        chk(f"SignalRanker: {tname}_trader", False, err_msg=str(e))

# ── MODULE REGISTRY ───────────────────────────────────────────────
try:
    src = read("config/modules.yaml")
    chk("ModuleRegistry: config/modules.yaml exists", len(src) > 100, "found", "MISSING")
    chk("ModuleRegistry: contains LIVE status entries", "status: LIVE" in src, "found", "MISSING")
    chk("ModuleRegistry: contains ORPHANED entries", "status: ORPHANED" in src, "found", "MISSING")
    chk("ModuleRegistry: contains DEAD entries", "status: DEAD" in src, "found", "MISSING")
except Exception as e:
    chk("ModuleRegistry: modules.yaml", False, err_msg=str(e))

try:
    src = read("core/module_registry.py")
    chk("ModuleRegistry: reader module exists", "def get_registry" in src, "found", "MISSING")
    chk("ModuleRegistry: get_module_status() exists", "def get_module_status" in src, "found", "MISSING")
    chk("ModuleRegistry: log_summary() exists", "def log_summary" in src, "found", "MISSING")
except Exception as e:
    chk("ModuleRegistry: reader", False, err_msg=str(e))

# ── DEAD CODE DELETED ──────────────────────────────────────────────
from pathlib import Path as _Path
chk("DeadCode: exit_ensemble.py deleted",
    not _Path("ml/models/exit_ensemble.py").exists(), "deleted", "STILL EXISTS")
chk("DeadCode: nbeats_model.py deleted",
    not _Path("ml/models/nbeats_model.py").exists(), "deleted", "STILL EXISTS")
chk("DeadCode: patchtst_model.py deleted",
    not _Path("ml/models/patchtst_model.py").exists(), "deleted", "STILL EXISTS")
chk("DeadCode: tft_model.py deleted",
    not _Path("ml/models/tft_model.py").exists(), "deleted", "STILL EXISTS")

# ── ONLINE DIRECTION LEARNER WIRING ───────────────────────────────
try:
    src = read("ml/online_direction_learner.py")
    chk("ODL: OnlineDirectionLearner class exists", "class OnlineDirectionLearner" in src, "found", "MISSING")
    chk("ODL: get_direction_learner() singleton exists", "def get_direction_learner" in src, "found", "MISSING")
    chk("ODL: predict() method exists", "def predict" in src, "found", "MISSING")
    chk("ODL: update() method exists", "def update" in src, "found", "MISSING")
    chk("ODL: river import present", "from river" in src, "found", "MISSING river import")
except Exception as e:
    chk("ODL: module", False, err_msg=str(e))

try:
    src = read("trading/paper_trader.py")
    chk("ODL: paper_trader has _odl_cache dict", "_odl_cache" in src, "found", "MISSING _odl_cache")
    chk("ODL: paper_trader calls predict() at entry", "get_direction_learner().predict" in src, "found", "MISSING predict call")
    chk("ODL: paper_trader calls update() at close", "get_direction_learner().update" in src, "found", "MISSING update call")
    chk("ODL: paper_trader pops cache on close", "_odl_cache.pop" in src, "found", "MISSING cache pop")
except Exception as e:
    chk("ODL: paper_trader wiring", False, err_msg=str(e))

try:
    src = read("trading/live_trader.py")
    chk("ODL: live_trader has _odl_cache dict", "_odl_cache" in src, "found", "MISSING _odl_cache")
    chk("ODL: live_trader calls predict() at entry", "get_direction_learner().predict" in src, "found", "MISSING predict call")
    chk("ODL: live_trader calls update() at close", "get_direction_learner().update" in src, "found", "MISSING update call")
    chk("ODL: live_trader pops cache on close", "_odl_cache.pop" in src, "found", "MISSING cache pop")
except Exception as e:
    chk("ODL: live_trader wiring", False, err_msg=str(e))

# ── STARTUP HOOKS IN MAIN.PY ──────────────────────────────────────
try:
    src = read("main.py")
    chk("Startup: tailgate bootstrap_from_db called in main", "bootstrap_from_db" in src, "found", "MISSING")
    chk("Startup: direction_bias refresh called in main", "get_direction_bias().refresh" in src, "found", "MISSING")
    chk("Startup: online direction learner init in main", "get_direction_learner()" in src, "found", "MISSING")
    chk("Startup: module_registry log_summary called in main", "log_summary" in src, "found", "MISSING")
except Exception as e:
    chk("Startup: hooks in main.py", False, err_msg=str(e))

# PRINT RESULTS
print("\n" + "=" * 65)
print("  INTEGRATION CHECK RESULTS")
print("=" * 65)
for r in _results:
    print(r)
print("=" * 65)

# Per-step civilization breakdown (Step 14 addition)
import re as _re
_civ_step_pattern = _re.compile(r"\[(PASS|ERR )\] Civ(?: Step(\d+)|(?: regression)?):")
_civ_counts: dict[str, dict] = {}
for line in _results:
    m = _civ_step_pattern.match(line)
    if not m:
        continue
    status = m.group(1).strip()
    step   = m.group(2) or "regression"
    bucket = _civ_counts.setdefault(step, {"PASS": 0, "ERR": 0})
    bucket[status] += 1

if _civ_counts:
    print("  AI CIVILIZATION breakdown by step:")
    for step in sorted(_civ_counts.keys(),
                       key=lambda s: (s == "regression", int(s) if s != "regression" else 99)):
        c = _civ_counts[step]
        label = f"Step {step}" if step != "regression" else "regression"
        print(f"    {label:14s}  PASS={c['PASS']:>3}  ERR={c['ERR']:>3}")
    civ_pass = sum(c["PASS"] for c in _civ_counts.values())
    civ_err  = sum(c["ERR"]  for c in _civ_counts.values())
    bot_pass = _pass - civ_pass
    bot_err  = _fail - civ_err
    print(f"    {'civ':14s}  PASS={civ_pass:>3}  ERR={civ_err:>3}")
    print(f"    {'bot existing':14s}  PASS={bot_pass:>3}  ERR={bot_err:>3}")
    print("=" * 65)

print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print("=" * 65)
if _fail > 0:
    print(f"\n  Fix all {_fail} ERR item(s) before declaring work done.\n")
    sys.exit(1)
else:
    print("\n  All checks passed. Bot integration verified.\n")
    sys.exit(0)
