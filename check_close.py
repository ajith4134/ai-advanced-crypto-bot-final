import sys
sys.path.insert(0, '.')
from sqlalchemy import create_engine, text
from pathlib import Path

db_path = Path('storage/trading_bot.db')
engine = create_engine(f'sqlite:///{db_path}')

# Try to manually close one trade using the same logic as close_trade()
with engine.connect() as conn:
    r = conn.execute(text("SELECT trade_id, symbol FROM trades WHERE status='open' LIMIT 1"))
    row = r.fetchone()
    if not row:
        print("No open trades to test with")
    else:
        tid = row[0]
        sym = row[1]
        print(f"Testing manual close on: {sym} trade_id={tid}")

        # Try exact same query as close_trade
        try:
            from database.db_manager import close_trade, get_open_trades
            trades = get_open_trades(mode='paper')
            print(f"get_open_trades() returned: {len(trades)} trades")
            if trades:
                t = trades[0]
                print(f"First trade: {t['symbol']} trade_id={t['trade_id']}")
                print(f"Attempting close_trade()...")
                close_trade(
                    trade_id    = str(t['trade_id']),
                    exit_price  = float(t.get('entry_price', 0)),
                    exit_reason = "test_close",
                    pnl_usdt    = 5.0,
                    pnl_pct     = 0.5,
                    mode        = "paper",
                )
                print("close_trade() completed without exception")
                # Verify it worked
                r2 = conn.execute(text(f"SELECT status, exit_reason FROM trades WHERE trade_id='{t['trade_id']}'"))
                result = r2.fetchone()
                if result:
                    print(f"Status in DB after close: status={result[0]} reason={result[1]}")
                else:
                    print("WARNING: trade not found in DB after close!")
        except Exception as e:
            import traceback
            print(f"ERROR in close_trade: {e}")
            traceback.print_exc()

# Also check what the paper_trader's _close_trade does
print("\n=== CHECKING paper_trader._close_trade CALL CHAIN ===")
try:
    import inspect
    from trading.paper_trader import PaperTrader
    source = inspect.getsource(PaperTrader._close_trade)
    # Find the close_trade call
    lines = source.split('\n')
    for i, line in enumerate(lines):
        if 'close_trade' in line or 'close trade' in line.lower() or 'pnl' in line.lower():
            print(f"  Line {i}: {line}")
except Exception as e:
    print(f"Could not inspect: {e}")
