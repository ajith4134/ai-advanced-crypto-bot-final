import sys
sys.path.insert(0, '.')
from sqlalchemy import create_engine, text
from pathlib import Path

db_path = Path('storage/trading_bot.db')
engine = create_engine(f'sqlite:///{db_path}')

with engine.connect() as conn:

    # ── Closed trades ─────────────────────────────────────────────
    result = conn.execute(text("""
        SELECT symbol, direction, entry_price, exit_price, pnl_usdt, pnl_pct,
               max_favorable_excursion, max_adverse_excursion, exit_reason,
               stop_loss, take_profit, strategy, opened_at, closed_at
        FROM trades WHERE status='closed'
        ORDER BY closed_at DESC LIMIT 10
    """))
    rows = result.fetchall()
    cols = [c for c in result.keys()]
    print(f"=== CLOSED TRADES ({len(rows)}) ===")
    for r in rows:
        d = dict(zip(cols, r))
        print(f"  Symbol: {d['symbol']}  Dir:{d['direction']}  Entry:{d['entry_price']}  Exit:{d['exit_price']}")
        print(f"  PnL: ${d['pnl_usdt']}  ({d['pnl_pct']}%)  Reason: {d['exit_reason']}")
        print(f"  MFE: {d['max_favorable_excursion']}  MAE: {d['max_adverse_excursion']}")
        print(f"  SL: {d['stop_loss']}  TP: {d['take_profit']}  Strategy: {d['strategy']}")
        print()

    # ── Real closed trades (not session_restart) ──────────────────
    result2 = conn.execute(text("""
        SELECT COUNT(*), SUM(pnl_usdt) FROM trades
        WHERE status='closed' AND exit_reason != 'session_restart'
    """))
    count, total_pnl = result2.fetchone()
    print(f"=== REAL CLOSED TRADES ===")
    print(f"  Count: {count}  Total PnL: ${total_pnl}")

    # ── Training records ──────────────────────────────────────────
    result3 = conn.execute(text("SELECT COUNT(*) FROM training_records WHERE used_in_training=0"))
    tr_count = result3.fetchone()[0]
    print(f"\n=== TRAINING RECORDS ===")
    print(f"  Untrained records available: {tr_count}")

    result4 = conn.execute(text("""
        SELECT symbol, strategy, pnl_pct, mfe_ratio, mae_ratio, confidence_score, mode, created_at
        FROM training_records ORDER BY created_at DESC LIMIT 10
    """))
    print("  Latest training records:")
    for r in result4:
        print(f"    {r[0]} | strat={r[1]} | pnl={r[2]}% | MFE={r[3]} | MAE={r[4]} | conf={r[5]} | mode={r[6]}")

    # ── Open trades ───────────────────────────────────────────────
    result5 = conn.execute(text("""
        SELECT symbol, direction, entry_price, capital_usdt, stop_loss, take_profit, strategy
        FROM trades WHERE status='open'
    """))
    open_rows = result5.fetchall()
    print(f"\n=== OPEN TRADES IN DB ({len(open_rows)}) ===")
    for r in open_rows:
        print(f"  {r[0]} {r[1]} entry={r[2]} cap=${r[3]} SL={r[4]} TP={r[5]} strat={r[6]}")
