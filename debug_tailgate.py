from database.db_manager import get_closed_trades
trades = get_closed_trades(limit=500)

# Find trades where peak_profit_usdt > 50
big_peak = [t for t in trades if float(t.get('peak_profit_usdt') or 0) > 50]
print(f"Trades with peak_profit > $50: {len(big_peak)}")
print()

for t in sorted(big_peak, key=lambda x: float(x.get('peak_profit_usdt') or 0), reverse=True):
    peak   = float(t.get('peak_profit_usdt') or 0)
    final  = float(t.get('pnl_usdt') or 0)
    mfe    = float(t.get('mfe_ratio') or 0)
    mae    = float(t.get('mae_ratio') or 0)
    dur    = float(t.get('duration_minutes') or 0)
    ttype  = t.get('trade_type', '?')
    exit_r = t.get('exit_reason', '?')
    cap    = float(t.get('capital_usdt') or 0)
    lev    = int(t.get('leverage') or 1)
    sym    = t.get('symbol', '?')
    captured = final / peak if peak > 0 else 0
    print(f"  {sym:<15} {ttype:<12} cap={cap:.0f} lev={lev}x  "
          f"peak=${peak:.1f}  final=${final:.2f}  captured={captured*100:.0f}%  "
          f"mfe={mfe:.2f}%  mae={mae:.2f}%  dur={dur:.0f}m  exit={exit_r}")

print()
# All exploration trades: compare peak vs final
exp = [t for t in trades if t.get('trade_type') == 'exploration']
print(f"Exploration trades summary ({len(exp)} total):")
recaptured = []
for t in exp:
    peak  = float(t.get('peak_profit_usdt') or 0)
    final = float(t.get('pnl_usdt') or 0)
    if peak > 0:
        recaptured.append(final / peak)

if recaptured:
    import statistics
    print(f"  Of {len([r for r in recaptured if True])} exploration trades with positive peak:")
    print(f"  Avg profit captured from peak: {statistics.mean(recaptured)*100:.1f}%")
    print(f"  Median captured: {statistics.median(recaptured)*100:.1f}%")
    lost_all = sum(1 for r in recaptured if r <= 0)
    print(f"  Gave back ALL peak profit: {lost_all} trades")
