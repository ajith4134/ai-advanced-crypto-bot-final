"""Quick targeted check for the 3 new intelligence modules."""
import sys
_pass = 0; _fail = 0

def chk(desc, condition):
    global _pass, _fail
    status = "PASS" if condition else "ERR "
    if condition: _pass += 1
    else: _fail += 1
    print(f"[{status}] {desc}")

def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()

# ── DIRECTION BIAS LEARNER ─────────────────────────────────────────────
src = read("ml/direction_bias_learner.py")
chk("DirBias: class exists",           "class DirectionBiasLearner" in src)
chk("DirBias: score()",                "def score" in src)
chk("DirBias: get_entry_timing()",     "def get_entry_timing" in src)
chk("DirBias: singleton",              "def get_direction_bias" in src)
chk("DirBias: cold-start guard",       "_COLD_START" in src and "_HARD_BLOCK_TRADES" in src)
chk("DirBias: 6h refresh",            "_REFRESH_SEC" in src and "3600" in src)
chk("DirBias: cache path",             "direction_bias.json" in src)

src = read("trading/exit_engine.py")
chk("DirBias exit_engine: direction param in update()",    "direction: int = 0" in src and "long_mfe_samples" in src)
chk("DirBias exit_engine: _regimes dict",                  "self._regimes" in src)
chk("DirBias exit_engine: regime param in register_trade()","regime: str" in src)
chk("DirBias exit_engine: direction+regime in on_trade_closed","direction=tracker.direction" in src and "regime=regime" in src)

src = read("trading/paper_trader.py")
chk("DirBias paper_trader: gate + size mult",  "get_direction_bias" in src and "_dir_bias_size_mult" in src)
chk("DirBias paper_trader: regime in register_trade", "regime=str(" in src or 'regime="recovery"' in src)
chk("DirBias paper_trader: in combined mult",  "_dir_bias_size_mult" in src and "_combined_size_mult" in src)

src = read("trading/live_trader.py")
chk("DirBias live_trader: gate + size mult",      "get_direction_bias" in src and "_dir_bias_size_mult" in src)
chk("DirBias live_trader: regime in register_trade","regime=str(regime" in src)
chk("DirBias live_trader: in combined mult",       "_dir_bias_size_mult" in src and "_combined_mult_live" in src)

# ── META-FAILURE PREDICTOR ─────────────────────────────────────────────
src = read("ml/meta_failure_predictor.py")
chk("MetaFail: class",                "class MetaFailurePredictor" in src)
chk("MetaFail: 4 signals",            "_signal_wr_slope" in src and "_signal_mfe_drift" in src
                                       and "_signal_regime_mismatch" in src and "_signal_conf_calibration" in src)
chk("MetaFail: score() + p_failure",  "def score" in src and "p_failure" in src)
chk("MetaFail: record_outcome sig",   "def record_outcome" in src and "regime: str" in src and "confidence: float" in src)
chk("MetaFail: 5 action levels",      '"healthy"' in src and '"watch"' in src and '"warning"' in src
                                       and '"alert"' in src and '"block"' in src)
chk("MetaFail: singleton",            "def get_meta_failure_predictor" in src)
chk("MetaFail: cold-start guard",     "_MIN_TRADES" in src)
chk("MetaFail: state path",           "meta_failure_state.json" in src)

src = read("trading/paper_trader.py")
chk("MetaFail paper_trader: gate",           "get_meta_failure_predictor" in src and "_meta_fail_size_mult" in src)
chk("MetaFail paper_trader: record_outcome", "get_meta_failure_predictor" in src and "record_outcome" in src)
chk("MetaFail paper_trader: in combined mult","_meta_fail_size_mult" in src and "_combined_size_mult" in src)

src = read("trading/live_trader.py")
chk("MetaFail live_trader: gate",            "get_meta_failure_predictor" in src and "_meta_fail_size_mult" in src)
chk("MetaFail live_trader: record_outcome",  "get_meta_failure_predictor" in src and "record_outcome" in src)
chk("MetaFail live_trader: in combined mult","_meta_fail_size_mult" in src and "_combined_mult_live" in src)

# ── SYMBOL BANDIT ─────────────────────────────────────────────────────
src = read("trading/symbol_bandit.py")
chk("SymbolBandit: class",            "class SymbolBandit" in src)
chk("SymbolBandit: Thompson Beta",    "np.random.beta" in src and "_ArmState" in src)
chk("SymbolBandit: direction arms",   "_long_arms" in src and "_short_arms" in src)
chk("SymbolBandit: score methods",    "def sample_score" in src and "def get_mean_score" in src)
chk("SymbolBandit: record_outcome",   "def record_outcome" in src and "direction == 1" in src)
chk("SymbolBandit: cold-start 0.5",   "_COLD_START" in src and "return 0.5" in src)
chk("SymbolBandit: singleton",        "def get_symbol_bandit" in src)
chk("SymbolBandit: DB seed",          "_seed_from_db" in src and "get_closed_trades" in src)
chk("SymbolBandit: decay factor",     "_DECAY_FACTOR" in src)

src = read("trading/scanner.py")
chk('SymbolBandit scanner: weight 0.08',      '"bandit":     0.08' in src)
chk("SymbolBandit scanner: sample_score call","get_symbol_bandit" in src and "sample_score" in src)
chk('SymbolBandit scanner: in components',   '"bandit":     bandit_score' in src)
chk("SymbolBandit scanner: bandit in composite","bandit_score" in src and "weights" in src)

src = read("trading/paper_trader.py")
chk("SymbolBandit paper_trader: record_outcome","get_symbol_bandit" in src and "record_outcome" in src)

src = read("trading/live_trader.py")
chk("SymbolBandit live_trader: record_outcome", "get_symbol_bandit" in src and "record_outcome" in src)

# ── SUMMARY ───────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*55}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s) before declaring done.\n")
    sys.exit(1)
else:
    print("\n  All new module checks passed.\n")
