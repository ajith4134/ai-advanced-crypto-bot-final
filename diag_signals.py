"""Trace confidence from strategy votes through entropy gate to final value."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

from data.market_data import get_ohlcv, get_multi_timeframe, get_futures_extras
from analysis.indicators import compute_all
from analysis.signal_processor import enrich_dataframe, get_hmm
from strategies.selector import StrategySelector
from core import config_manager as cfg

print("Fetching BTCUSDT...")
df = get_ohlcv("BTCUSDT", "15m", limit=200, futures=True)
df_e = compute_all(df)
df_e = enrich_dataframe(df_e)

symbol = "BTCUSDT"
regime = "unknown"
close  = float(df_e["close"].iloc[-1])
atr    = float(df_e["atr_14"].iloc[-1]) if "atr_14" in df_e.columns else close * 0.01

sel = StrategySelector()

# Run strategies manually
long_votes, short_votes = {}, {}
fired = []
for key, (strat, cat) in sel._strategies.items():
    try:
        sig = strat(df_e, symbol, regime)
        if sig and sig.is_valid:
            weight = sel._get_strategy_weight(key, strat, cat)
            ws = sig.strength * weight
            fired.append(strat.name)
            if sig.direction == 1:
                long_votes[key] = ws
            else:
                short_votes[key] = ws
    except Exception as e:
        pass

print(f"\nStrategies fired: {len(fired)} — {fired}")
print(f"Long votes : {sum(long_votes.values()):.3f}  ({len(long_votes)} strategies)")
print(f"Short votes: {sum(short_votes.values()):.3f}  ({len(short_votes)} strategies)")

total_votes  = len(long_votes) + len(short_votes)
if total_votes > 0:
    lw = sum(long_votes.values())
    sw = sum(short_votes.values())
    direction = 1 if lw >= sw else -1
    raw_str   = lw if direction == 1 else sw
    opp_str   = sw if direction == 1 else lw
    agree     = (len(long_votes)/total_votes) if direction==1 else (len(short_votes)/total_votes)
    str_ratio = raw_str / (raw_str + opp_str + 1e-10)

    # HMM regime
    hmm = get_hmm()
    regime_conf = 0.0
    if hmm.is_trained:
        _, regime_conf = hmm.predict(df_e)

    confidence_before_entropy = float(str_ratio * 40 + agree * 35 + min(regime_conf*5, 5))
    print(f"\nConfidence calculation:")
    print(f"  strength_ratio  = {str_ratio:.3f}  × 40 = {str_ratio*40:.1f}")
    print(f"  agreement_ratio = {agree:.3f}  × 35 = {agree*35:.1f}")
    print(f"  regime_conf     = {regime_conf:.3f}  × 5  = {min(regime_conf*5,5):.1f}")
    print(f"  BEFORE entropy  = {confidence_before_entropy:.1f}%")

    # Entropy gate
    try:
        from analysis.entropy_features import get_entropy_signal_gen
        eg = get_entropy_signal_gen()
        entropy_mult = eg.get_signal_multiplier(df_e)
        print(f"\nEntropy gate:")
        print(f"  multiplier      = {entropy_mult:.4f}")
        print(f"  AFTER entropy   = {confidence_before_entropy * entropy_mult:.1f}%")
        try:
            details = eg.compute(df_e)
            print(f"  sample_entropy  = {details.get('sample_entropy', 'N/A')}")
            print(f"  regime          = {details.get('regime', 'N/A')}")
        except Exception:
            pass
    except Exception as ex:
        print(f"\nEntropy gate error: {ex}")

    min_conf = cfg.get("trading.min_confidence_to_trade", 60.0)
    print(f"\nMin confidence threshold: {min_conf}%")
    final = confidence_before_entropy
    try:
        from analysis.entropy_features import get_entropy_signal_gen
        final = min(100.0, confidence_before_entropy * get_entropy_signal_gen().get_signal_multiplier(df_e))
    except Exception:
        pass
    print(f"Final confidence  = {final:.1f}%")
    print(f"Trade would open? = {final >= min_conf}")
else:
    print("\nNo votes at all — no strategy fired!")
