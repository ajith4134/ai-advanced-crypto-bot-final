import sys
sys.path.insert(0, '.')
from sqlalchemy import create_engine, text
from pathlib import Path

db_path = Path('storage/trading_bot.db')
engine = create_engine(f'sqlite:///{db_path}')

with engine.connect() as conn:

    # Check ALL status values
    r = conn.execute(text("SELECT status, COUNT(*) FROM trades GROUP BY status"))
    print("=== STATUS BREAKDOWN ===")
    for row in r:
        print(f"  status='{row[0]}': {row[1]} trades")

    # Sample open trades — check if trade_id is properly stored
    r2 = conn.execute(text("""
        SELECT id, trade_id, symbol, status, entry_price, capital_usdt,
               exit_price, pnl_usdt, exit_reason
        FROM trades ORDER BY id DESC LIMIT 10
    """))
    rows = r2.fetchall()
    print(f"\n=== LAST 10 TRADES (any status) ===")
    for row in rows:
        print(f"  id={row[0]} trade_id={str(row[1])[:20]}... symbol={row[2]}")
        print(f"  status={row[3]} entry={row[4]} cap={row[5]}")
        print(f"  exit={row[6]} pnl={row[7]} reason={row[8]}")
        print()

    # Check if close_trade SQL actually works
    print("=== TESTING close_trade DIRECTLY ===")
    r3 = conn.execute(text("SELECT trade_id FROM trades WHERE status='open' LIMIT 1"))
    row = r3.fetchone()
    if row:
        test_id = row[0]
        print(f"  Testing with trade_id={str(test_id)[:30]}...")
        # Try the exact query close_trade uses
        r4 = conn.execute(text(f"SELECT id, trade_id, status FROM trades WHERE trade_id='{test_id}'"))
        found = r4.fetchone()
        if found:
            print(f"  Found by trade_id: id={found[0]} status={found[2]}")
        else:
            print(f"  NOT FOUND by trade_id — this is the bug!")
    else:
        print("  No open trades to test with")

    # Check the MFE capture JSON
    import json
    for p in ['storage/mfe_capture_db.json', 'storage/mfe_mae_profiles']:
        path = Path(p)
        if path.exists() and path.is_file():
            with open(path) as f:
                data = json.load(f)
            print(f"\n=== {p}: {len(data)} records ===")
        elif path.exists() and path.is_dir():
            files = list(path.glob('*.json'))
            print(f"\n=== {p}/: {len(files)} profile files ===")
            for f in files[:3]:
                print(f"  {f.name}")
        else:
            print(f"\n=== {p}: NOT FOUND ===")
