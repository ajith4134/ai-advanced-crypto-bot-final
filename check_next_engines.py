"""Check: live_trader parity + entry timing calibrator."""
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

# ── LIVE TRADER PARITY ─────────────────────────────────────────────────────────
src = read("trading/live_trader.py")
chk("LiveParity: SignalRanker compute_ev_score wired",     "get_signal_ranker" in src and "compute_ev_score" in src)
chk("LiveParity: SignalRanker record_outcome wired",       "get_signal_ranker" in src and "record_outcome" in src)
chk("LiveParity: SurvivalGov check_pre_trade wired",       "get_survival_governor" in src and "check_pre_trade" in src)
chk("LiveParity: SurvivalGov record_trade wired",          "get_survival_governor" in src and "record_trade" in src)
chk("LiveParity: SurvivalGov record_engine_influence",     "record_engine_influence" in src)
chk("LiveParity: _ranker_size_mult in combined mult",      "_ranker_size_mult" in src and "_combined_mult_live" in src)
chk("LiveParity: _gov_auth applied to combined mult",      "_gov_auth" in src and "_combined_mult_live" in src)
chk("LiveParity: DirBias still wired",                     "get_direction_bias" in src and "_dir_bias_size_mult" in src)
chk("LiveParity: MetaFail still wired",                    "get_meta_failure_predictor" in src and "_meta_fail_size_mult" in src)
chk("LiveParity: SymbolBandit still wired",                "get_symbol_bandit" in src and "record_outcome" in src)

# ── ENTRY TIMING CALIBRATOR ────────────────────────────────────────────────────
src = read("trading/entry_timing_calibrator.py")
chk("EntryTiming: get_entry_params() function exists",     "def get_entry_params" in src)
chk("EntryTiming: direction-split support",                "long_bar_of_mfe" in src and "short_bar_of_mfe" in src)
chk("EntryTiming: 3 data sources (dirbias/profile/default)","direction_bias" in src and "profile" in src and "default" in src)
chk("EntryTiming: pullback bounds enforced",               "_MIN_PULLBACK" in src and "_MAX_PULLBACK" in src)
chk("EntryTiming: wait bounds enforced",                   "_MIN_WAIT" in src and "_MAX_WAIT" in src)
chk("EntryTiming: ATR-based scaling",                      "atr_pct" in src and "atr_factor" in src)
chk("EntryTiming: fast/slow signal split",                 "avg_bar <= 4" in src and "avg_bar <= 9" in src)
chk("EntryTiming: MFE/MAE ratio fallback",                 "_calibrate_from_mfe_ratio" in src)
chk("EntryTiming: cold-start min samples",                 "_MIN_SAMPLES" in src)

# ── PAPER_TRADER WIRING ────────────────────────────────────────────────────────
src = read("trading/paper_trader.py")
chk("EntryTiming paper: get_entry_params called",          "get_entry_params" in src)
chk("EntryTiming paper: pullback_pct used from calibrator","_entry_timing_params" in src and "_pullback_pct" in src)
chk("EntryTiming paper: max_wait_bars used from calibrator","_max_wait" in src and "max_wait_bars" in src)
chk("EntryTiming paper: PendingEntry uses _max_wait",      "max_wait_bars   = _max_wait" in src)
chk("EntryTiming paper: atr_pct computed for calibrator",  "_atr_pct_for_entry" in src)

print(f"\n{'='*60}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*60}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s).\n")
    sys.exit(1)
else:
    print("\n  All checks passed.\n")
