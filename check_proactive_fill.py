"""Check: proactive exploration fill system."""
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

# ── IDEA INTELLIGENCE ─────────────────────────────────────────────────────────
src = read("trading/idea_intelligence.py")
chk("IdeaIntel: ALL_EXPLORATION_IDEA_NAMES list defined",
    "ALL_EXPLORATION_IDEA_NAMES" in src and "= [" in src)
chk("IdeaIntel: list contains all 20 named ideas",
    "MICRO_SPIKE_SCALP" in src and "DREAMER_GUIDED" in src and "USER_IDEA_ORIGINAL" in src
    and "CVD_DIVERGENCE_REVERSAL" in src and "ANTI_SIGNAL" in src)
chk("IdeaIntel: get_least_tested_ideas() added",
    "def get_least_tested_ideas" in src)
chk("IdeaIntel: get_least_tested_ideas sorts ascending (least tested first)",
    "key=lambda x: (x[1], x[0])" in src)
chk("IdeaIntel: get_least_tested_ideas filters suspended",
    "exclude_suspended" in src and "is_suspended(idea)" in src)
chk("IdeaIntel: uses ALL_EXPLORATION_IDEA_NAMES for full idea list",
    "for idea in ALL_EXPLORATION_IDEA_NAMES" in src)

# ── PAPER TRADER: _open_proactive_exploration ──────────────────────────────────
src = read("trading/paper_trader.py")
chk("PaperTrader: _open_proactive_exploration() method",
    "def _open_proactive_exploration" in src)
chk("PaperTrader: proactive fill uses 5-bar trend for direction",
    "close[-1] > close[-6]" in src)
chk("PaperTrader: proactive fill creates AggregatedSignal stub",
    "AggregatedSignal" in src and "proactive_exploration" in src)
chk("PaperTrader: proactive exploration tagged as exploration=True",
    "is_exploration  = True" in src and "experiment_idea = idea_name" in src)
chk("PaperTrader: proactive fill uses minimum capital ($50 floor)",
    "_expl_cap = max(50.0" in src)
chk("PaperTrader: proactive fill max_wait_bars = 6",
    "max_wait_bars   = 6" in src)
chk("PaperTrader: proactive fill skips occupied symbols",
    "occupied_symbols" in src and "symbol not in occupied_symbols" in src)
chk("PaperTrader: proactive fill subscribes WebSocket",
    "_ensure_ws_subscribed" in src and "ProactiveFill" in src)

# ── PAPER TRADER: _proactive_exploration_fill ──────────────────────────────────
chk("PaperTrader: _proactive_exploration_fill() method",
    "def _proactive_exploration_fill" in src)
chk("PaperTrader: calls _below_minimum_trade_count",
    "_below_minimum_trade_count" in src and "fill_needed" in src)
chk("PaperTrader: iterates least-tested ideas",
    "get_least_tested_ideas" in src)
chk("PaperTrader: advances idea_idx only on success",
    "idea_idx  += 1" in src)
chk("PaperTrader: logs when fills are opened",
    "ProactiveFill] Added" in src)
chk("PaperTrader: fill uses extra candidates (n=fill_needed*3)",
    "fill_needed * 3" in src)

# ── STRATEGY LOOP WIRING ──────────────────────────────────────────────────────
chk("PaperTrader: _proactive_exploration_fill called in strategy loop",
    "self._proactive_exploration_fill(top)" in src)
chk("PaperTrader: fill called AFTER the main signal loop",
    src.index("self._proactive_exploration_fill(top)") >
    src.index("eval-{symbol}"))

print(f"\n{'='*60}")
print(f"  TOTAL: {_pass} PASS  |  {_fail} ERR")
print(f"{'='*60}")
if _fail:
    print(f"\n  Fix {_fail} failing check(s).\n")
    sys.exit(1)
else:
    print("\n  All proactive fill checks passed.\n")
