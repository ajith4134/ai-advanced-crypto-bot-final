"""Targeted check for exploration trade profit tailgating fix."""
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

src = read("trading/exit_engine.py")

# ── Exploration tracking infrastructure ───────────────────────────────────────
chk("ExitEngine: _is_exploration dict added",          "self._is_exploration: Dict[str, bool]" in src)
chk("ExitEngine: _profitable_bars dict added",         "self._profitable_bars:Dict[str, int]" in src)
chk("ExitEngine: expl activation pct = 0.5%",         "self._expl_activation_pct  = 0.50" in src)
chk("ExitEngine: expl activation usdt = $1",          "self._expl_activation_usdt = 1.00" in src)
chk("ExitEngine: break-even lock bars = 20",          "self._expl_be_lock_bars    = 20" in src)

# ── register_trade signature ──────────────────────────────────────────────────
chk("ExitEngine: is_exploration param in register_trade", "is_exploration: bool = False" in src)
chk("ExitEngine: is_exploration stored on register",      "self._is_exploration[trade_id] = is_exploration" in src)
chk("ExitEngine: profitable_bars reset on register",      "self._profitable_bars[trade_id]= 0" in src)

# ── deregister cleanup ────────────────────────────────────────────────────────
chk("ExitEngine: is_exploration cleaned in deregister",   "self._is_exploration.pop(trade_id, None)" in src)
chk("ExitEngine: profitable_bars cleaned in deregister",  "self._profitable_bars.pop(trade_id, None)" in src)

# ── on_price_update: exploration detection ────────────────────────────────────
chk("ExitEngine: uses _is_expl (not old heuristic)",      "_is_expl = self._is_exploration.get(trade_id, False)" in src)
chk("ExitEngine: old heuristic REMOVED",
    "hard_sl < entry * 0.5 or hard_sl > entry * 2.0" not in src)

# ── profitable bars tracking ──────────────────────────────────────────────────
chk("ExitEngine: profitable_bars incremented per bar",    "_profitable_bars_new = _profitable_bars_cur + 1" in src)
chk("ExitEngine: profitable_bars reset on loss bar",     "_profitable_bars_new = 0" in src)
chk("ExitEngine: profitable_bars written to dict",       "self._profitable_bars[trade_id] = _profitable_bars_new" in src)

# ── break-even lock ───────────────────────────────────────────────────────────
chk("ExitEngine: break-even lock logic present",          "_profitable_bars_new >= self._expl_be_lock_bars" in src)
chk("ExitEngine: break-even locks LONG at entry",         "direction == 1 and entry > current_trail" in src)
chk("ExitEngine: break-even locks SHORT at entry",        "direction == -1 and entry < current_trail" in src)
chk("ExitEngine: break-even log message",                 "exploration break-even locked" in src)

# ── lower activation thresholds for exploration ───────────────────────────────
chk("ExitEngine: exploration uses expl_activation_pct",   "ret_pct >= self._expl_activation_pct" in src)
chk("ExitEngine: exploration uses expl_activation_usdt",  "unrealized_pnl_usdt >= self._expl_activation_usdt" in src)
chk("ExitEngine: standard still uses original thresholds","ret_pct >= self._trailing_activation_pct" in src)

# ── adaptive trail distance for exploration ───────────────────────────────────
chk("ExitEngine: adaptive trail for low-pct exploration", "_is_expl and ret_pct < self._trailing_activation_pct" in src)
chk("ExitEngine: adaptive trail formula (0.55x)",         "ret_pct * 0.55" in src)
chk("ExitEngine: advisor gated for standard only",        "not _is_expl or ret_pct >= self._trailing_activation_pct" in src)

# ── winner momentum uses _is_expl not old flag ────────────────────────────────
chk("ExitEngine: winner momentum uses _is_expl",          "and not _is_expl" in src)

# ── paper_trader wiring ───────────────────────────────────────────────────────
src_pt = read("trading/paper_trader.py")
chk("PaperTrader: is_exploration passed to register_trade","is_exploration=bool(pending.is_exploration)" in src_pt)

# ── live_trader wiring ────────────────────────────────────────────────────────
src_lt = read("trading/live_trader.py")
chk("LiveTrader: is_exploration=False passed",             "is_exploration=False," in src_lt)

print(f"\n{'='*60}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*60}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s).\n")
    sys.exit(1)
else:
    print("\n  All exploration tailgate checks passed.\n")
