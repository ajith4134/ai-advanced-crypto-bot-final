import sys
sys.path.insert(0, '.')
from sqlalchemy import create_engine, text
from pathlib import Path
import json

db_path = Path('storage/trading_bot.db')
engine = create_engine(f'sqlite:///{db_path}')

with engine.connect() as conn:

    # ── 1. Closed trades ──────────────────────────────────────────────
    r = conn.execute(text("""
        SELECT trade_id, symbol, direction, entry_price, exit_price,
               pnl_usdt, pnl_pct, max_favorable_excursion, max_adverse_excursion,
               exit_reason, stop_loss, take_profit, strategy, opened_at, closed_at
        FROM trades WHERE status='closed' AND exit_reason != 'session_restart'
        ORDER BY closed_at DESC LIMIT 10
    """))
    rows = r.fetchall()
    cols = list(r.keys())
    print(f"=== REAL CLOSED TRADES: {len(rows)} ===")
    for row in rows:
        d = dict(zip(cols, row))
        print(f"  {d['symbol']} {d['direction']} entry={d['entry_price']:.6f} exit={d['exit_price']:.6f}")
        print(f"  PnL=${d['pnl_usdt']} ({d['pnl_pct']}%) reason={d['exit_reason']}")
        print(f"  MFE={d['max_favorable_excursion']} MAE={d['max_adverse_excursion']}")
        print(f"  SL={d['stop_loss']} TP={d['take_profit']} strategy={d['strategy']}")
        print(f"  opened={d['opened_at']} closed={d['closed_at']}")
        print()

    # ── 2. Training records ───────────────────────────────────────────
    r2 = conn.execute(text("SELECT COUNT(*) FROM training_records WHERE used_in_training=0"))
    print(f"=== TRAINING RECORDS (untrained): {r2.fetchone()[0]} ===")
    r3 = conn.execute(text("""
        SELECT symbol, strategy, pnl_pct, mfe_ratio, mae_ratio,
               confidence_score, mode, created_at
        FROM training_records ORDER BY created_at DESC LIMIT 10
    """))
    for row in r3:
        print(f"  {row[0]} strat={row[1]} pnl={row[2]}% MFE={row[3]} MAE={row[4]} conf={row[5]}")

    # ── 3. MFE capture database ───────────────────────────────────────
    mfe_path = Path('storage/mfe_capture_db.json')
    print(f"\n=== MFE CAPTURE DB ===")
    if mfe_path.exists():
        with open(mfe_path) as f:
            mfe_records = json.load(f)
        print(f"  Records: {len(mfe_records)}")
        for r in mfe_records[-3:]:
            print(f"  {r.get('symbol')} MFE={r.get('mfe_pct')}% exit={r.get('exit_pnl_pct')}% capture={r.get('capture_ratio'):.2f}")
    else:
        print("  File not found — no trades recorded yet in MFE capture DB")

    # ── 4. Strategy performance ───────────────────────────────────────
    r4 = conn.execute(text("SELECT strategy_name, total_trades, wins, win_rate, avg_pnl FROM strategy_performance ORDER BY total_trades DESC LIMIT 10"))
    rows4 = r4.fetchall()
    print(f"\n=== STRATEGY PERFORMANCE: {len(rows4)} strategies ===")
    for row in rows4:
        print(f"  {row[0]}: trades={row[1]} wins={row[2]} wr={row[3]:.2f} avg_pnl={row[4]:.2f}%")

    # ── 5. ALL open trades in DB ──────────────────────────────────────
    r5 = conn.execute(text("SELECT COUNT(*) FROM trades WHERE status='open'"))
    r6 = conn.execute(text("SELECT COUNT(*) FROM trades WHERE status='closed'"))
    print(f"\n=== DB SUMMARY ===")
    print(f"  Open trades in DB:   {r5.fetchone()[0]}")
    print(f"  Closed trades in DB: {r6.fetchone()[0]}")

    # ── 6. Check if _close_trade actually runs ────────────────────────
    r7 = conn.execute(text("""
        SELECT exit_reason, COUNT(*) as cnt FROM trades
        WHERE status='closed' GROUP BY exit_reason ORDER BY cnt DESC
    """))
    print(f"\n=== CLOSE REASONS ===")
    for row in r7:
        print(f"  {row[0]}: {row[1]}")
