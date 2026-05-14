import sys, traceback
sys.path.insert(0, '.')

print("=== Testing scanner pipeline ===")
try:
    from data.market_data import get_ohlcv, get_futures_extras, get_ticker_stats
    from analysis.indicators import compute_all
    from analysis.signal_processor import enrich_dataframe

    df = get_ohlcv('BTCUSDT', '15m', limit=200, futures=True)
    print(f"OHLCV rows: {len(df)}")

    df2 = compute_all(df)
    print(f"After compute_all: {len(df2)} rows, {len(df2.columns)} cols")

    df3 = enrich_dataframe(df2)
    print(f"After enrich: {len(df3)} rows")

    last = df3.iloc[-1]
    print(f"adx={last.get('adx', 'MISSING')}, rsi_14={last.get('rsi_14', 'MISSING')}, close={last.get('close', 'MISSING')}")

    ticker = get_ticker_stats('BTCUSDT', futures=True)
    print(f"Ticker quote_volume_24h: {ticker.get('quote_volume_24h', 'MISSING')}")

    print("=== Pipeline OK ===")
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
