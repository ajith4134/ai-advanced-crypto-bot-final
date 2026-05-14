import sys
sys.path.insert(0, '.')

from data.market_data import get_ohlcv
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe
from strategies.selector import StrategySelector

df = get_ohlcv("SPACEUSDT", "15m", limit=200, futures=True)
df = compute_all(df)
df = enrich_dataframe(df)

sel = StrategySelector()

try:
    sig = sel.get_signal("SPACEUSDT", df, mtf_data=None,
                          sentiment_score=0.0, fg_score=None,
                          onchain=None, ml_signal=None)
    print(f"Signal: dir={sig.direction} conf={sig.confidence:.1f}% valid={sig.is_valid}")
    print(f"Strategies fired: {sig.strategies_fired}")
    print(f"Entry={sig.entry_price} SL={sig.stop_loss} TP={sig.take_profit}")
except Exception as e:
    import traceback
    print("ERROR in get_signal:")
    traceback.print_exc()
