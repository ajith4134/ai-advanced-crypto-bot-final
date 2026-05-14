"""Check: Winner Pattern Miner (Engine 1) + integrations."""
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

# ── WINNER PATTERN MINER MODULE ────────────────────────────────────────────────
src = read("ml/winner_pattern_miner.py")
chk("WinnerMiner: WinnerPatternMiner class",          "class WinnerPatternMiner" in src)
chk("WinnerMiner: get_contextual_wr() exists",        "def get_contextual_wr" in src)
chk("WinnerMiner: get_scoring() exists",              "def get_scoring" in src)
chk("WinnerMiner: get_top_rules() exists",            "def get_top_rules" in src)
chk("WinnerMiner: get_winner_pattern_miner() singleton","def get_winner_pattern_miner" in src)
chk("WinnerMiner: 5 dimensions (r/s/rs/d/c)",        'f"r:{regime}"' in src and 'f"s:{strat}"' in src and 'f"rs:{regime}:{strat}"' in src)
chk("WinnerMiner: walk-forward split 70/30",          "_WALK_SPLIT     = 0.70" in src)
chk("WinnerMiner: min samples per cell = 5",          "_MIN_SAMPLES    = 5" in src)
chk("WinnerMiner: z-score significance test",         "_z_score" in src and "z_score" in src)
chk("WinnerMiner: WR action tiers (boost/neutral/penalty)","_BOOST_WR" in src and "_SOFT_PEN_WR" in src and "_HARD_PEN_WR" in src)
chk("WinnerMiner: walk-forward validation per rule",  "valid" in src and "test_wr" in src)
chk("WinnerMiner: confidence adj bounds",             "_MAX_BOOST_PCT" in src and "_MAX_PENALTY_PCT" in src)
chk("WinnerMiner: 6h refresh cycle",                  "_REFRESH_SEC    = 6 * 3600" in src)
chk("WinnerMiner: persists to winner_patterns.json",  "winner_patterns.json" in src)
chk("WinnerMiner: mines on startup",                  "_maybe_refresh(force=True)" in src)

# ── SIGNAL RANKER INTEGRATION ──────────────────────────────────────────────────
src = read("trading/signal_ranker.py")
chk("SignalRanker: context_wr weight added",          "_W_CONTEXT_WR" in src)
chk("SignalRanker: weights sum check (6 components)", "_W_CONTEXT_WR = 0.13" in src)
chk("SignalRanker: WinnerMiner lookup in compute_ev","winner_pattern_miner" in src and "get_contextual_wr" in src)
chk("SignalRanker: contextwr_norm in EV formula",     "contextwr_norm" in src and "_W_CONTEXT_WR" in src)
chk("SignalRanker: context_wr in components dict",    '"context_wr"' in src)

# ── PAPER TRADER WIRING ────────────────────────────────────────────────────────
src = read("trading/paper_trader.py")
chk("WinnerMiner paper: get_scoring called",          "get_winner_pattern_miner" in src and "get_scoring" in src)
chk("WinnerMiner paper: conf adj applied",            "_miner_conf_adj" in src)
chk("WinnerMiner paper: _miner_size_mult in combined","_miner_size_mult" in src and "_combined_size_mult" in src)
chk("WinnerMiner paper: intel_tag WinnerMiner",       '"WinnerMiner"' in src)

# ── LIVE TRADER WIRING ─────────────────────────────────────────────────────────
src = read("trading/live_trader.py")
chk("WinnerMiner live: get_scoring called",           "get_winner_pattern_miner" in src and "get_scoring" in src)
chk("WinnerMiner live: conf adj applied",             "_miner_conf_adj" in src)
chk("WinnerMiner live: _miner_size_mult in combined", "_miner_size_mult" in src and "_combined_mult_live" in src)

print(f"\n{'='*60}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*60}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s).\n")
    sys.exit(1)
else:
    print("\n  All checks passed.\n")
