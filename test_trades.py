"""Quick diagnostic: why are trades not firing?"""
import sys
sys.path.insert(0, '.')

print("=== Testing trade pipeline ===")

# 1. Test data fetch
try:
    from data.market_data import get_ohlcv
    from analysis.indicators import compute_all
    from analysis.signal_processor import enrich_dataframe
    df = get_ohlcv("BTCUSDT", "15m", limit=200, futures=True)
    df = compute_all(df)
    df = enrich_dataframe(df)
    print(f"1. Data: {len(df)} rows, {len(df.columns)} cols - OK")
except Exception as e:
    print(f"1. Data ERROR: {e}")
    sys.exit(1)

# 2. Test strategy selector
try:
    from strategies.selector import StrategySelector
    sel = StrategySelector()
    print(f"2. Selector: {len(sel._strategies)} strategies - OK")
except Exception as e:
    print(f"2. Selector ERROR: {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)

# 3. Test get_signal
try:
    sig = sel.get_signal("BTCUSDT", df, mtf_data=None, extras=None,
                          ml_prediction=None, rl_prediction=None, sym_score=None)
    print(f"3. Signal: dir={sig.direction} conf={sig.confidence:.1f}% valid={sig.is_valid}")
    print(f"   Strategies fired: {sig.strategies_fired}")
    print(f"   Entry={sig.entry_price:.4f} SL={sig.stop_loss:.4f} TP={sig.take_profit:.4f}")
except Exception as e:
    print(f"3. Signal ERROR: {e}")
    import traceback; traceback.print_exc()

# 4. Test risk manager
try:
    from trading.risk_manager import RiskManager
    rm = RiskManager()
    rm.set_capital(1000.0)
    allowed, reason = rm.can_open_trade("BTCUSDT", 1, 65.0)
    print(f"4. Risk: allowed={allowed} reason={reason}")
    sizing = rm.calculate_position_size("BTCUSDT", 80000, 78000, 65.0, 1600)
    print(f"   Sizing: cap=${sizing['capital_usdt']:.2f} qty={sizing['quantity']} lev={sizing['leverage']}")
except Exception as e:
    print(f"4. Risk ERROR: {e}")
    import traceback; traceback.print_exc()

# 5. Check paper trader evaluate_symbol
try:
    from trading.paper_trader import PaperTrader
    import inspect
    src = inspect.getsource(PaperTrader._evaluate_symbol)
    lines = src.split('\n')
    # Find the get_signal call
    for i, line in enumerate(lines):
        if 'get_signal' in line or 'is_valid' in line or 'min_confidence' in line:
            print(f"5. PaperTrader line {i}: {line.strip()}")
except Exception as e:
    print(f"5. PaperTrader inspect ERROR: {e}")

print("\n=== Diagnosis complete ===")
