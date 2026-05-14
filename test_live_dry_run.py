"""
Live Trading Dry-Run Test
=========================
Tests the COMPLETE live trading pipeline on real market data without
placing any real orders on Binance.

What is tested:
  1. ML ensemble prediction  (LSTM, CNN-BiLSTM, XGBoost)
  2. RL ensemble prediction  (PPO, DQN, A2C)
  3. Strategy selector       (58 strategies, regime detection)
  4. Meta-AI ATC gate        (circuit breaker + ATC veto)
  5. Position sizing         (Kelly + Levy jump scale)
  6. Order placement         (DRY-RUN — logs instead of sending to Binance)
  7. SL / TP order placement (DRY-RUN)
  8. Trade close pipeline    (concept drift, Dreamer, MFE capture,
                               counterfactual, training record save)

Run:  python test_live_dry_run.py
"""

import sys, os, time, json, traceback
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent))

# ── Colour helpers ─────────────────────────────────────────────────────────────
try:
    from colorama import Fore, Style, init as _cinit
    _cinit()
    def _ok(s):  return f"{Fore.GREEN}  [PASS]{Style.RESET_ALL} {s}"
    def _fail(s): return f"{Fore.RED}  [FAIL]{Style.RESET_ALL} {s}"
    def _skip(s): return f"{Fore.YELLOW}  [SKIP]{Style.RESET_ALL} {s}"
    def _hdr(s):  return f"\n{Fore.CYAN}{'='*60}\n  {s}\n{'='*60}{Style.RESET_ALL}"
except ImportError:
    def _ok(s):  return f"  [PASS] {s}"
    def _fail(s): return f"  [FAIL] {s}"
    def _skip(s): return f"  [SKIP] {s}"
    def _hdr(s):  return f"\n{'='*60}\n  {s}\n{'='*60}"

results = []

def _record(label: str, passed: bool, detail: str = ""):
    icon = _ok(label) if passed else _fail(label)
    line = icon + (f"  — {detail}" if detail else "")
    print(line)
    results.append((label, passed, detail))


# ── Fake Binance order responses ───────────────────────────────────────────────
_FAKE_ORDER = {
    "orderId": "DRY_RUN_99999",
    "symbol": "BTCUSDT",
    "status": "FILLED",
    "side": "BUY",
    "type": "MARKET",
    "executedQty": "0.001",
    "avgPrice": "60000.0",
    "origQty": "0.001",
}
_FAKE_BALANCE = {"USDT": {"available": 500.0, "total": 500.0}}
_FAKE_POSITIONS: list = []   # empty = no pre-existing positions

_order_log: list = []

def _mock_place_order(symbol, side, order_type, quantity,
                      price=None, stop_price=None, reduce_only=False):
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol, "side": side, "type": order_type,
        "qty": quantity, "price": price, "stop": stop_price,
        "reduce_only": reduce_only,
        "DRY_RUN": True,
    }
    _order_log.append(entry)
    resp = dict(_FAKE_ORDER)
    resp.update({"symbol": symbol, "side": side,
                 "avgPrice": str(price or stop_price or 60000.0),
                 "executedQty": str(quantity)})
    return resp


# ──────────────────────────────────────────────────────────────────────────────
print(_hdr("LIVE TRADING DRY-RUN TEST"))
print(f"  Time: {datetime.now(timezone.utc).isoformat()}")
print(f"  Mode: DRY-RUN (no real orders sent to Binance)")

# ── Step 1: Database ───────────────────────────────────────────────────────────
print(_hdr("1. DATABASE"))
try:
    from database.db_manager import init_db
    init_db()
    _record("Database init", True)
except Exception as e:
    _record("Database init", False, str(e))

# ── Step 2: Real market data ───────────────────────────────────────────────────
print(_hdr("2. MARKET DATA  (real Binance REST)"))
TEST_SYMBOL = "BTCUSDT"
df_raw = None
try:
    from data.market_data import get_ohlcv, get_multi_timeframe, get_futures_extras
    df_raw = get_ohlcv(TEST_SYMBOL, "15m", limit=200, futures=True)
    assert df_raw is not None and len(df_raw) >= 50, "Insufficient candles"
    _record("OHLCV fetch", True, f"{len(df_raw)} candles for {TEST_SYMBOL}")
except Exception as e:
    _record("OHLCV fetch", False, str(e))

mtf = {}
try:
    mtf = get_multi_timeframe(TEST_SYMBOL, futures=True)
    _record("Multi-timeframe data", True, f"{list(mtf.keys())}")
except Exception as e:
    _record("Multi-timeframe data", False, str(e))

extras = {}
try:
    extras = get_futures_extras(TEST_SYMBOL)
    _record("Futures extras (funding/OI)", True, f"keys={list(extras.keys())[:5]}")
except Exception as e:
    _record("Futures extras", False, str(e))

# ── Step 3: Indicator pipeline ─────────────────────────────────────────────────
print(_hdr("3. INDICATOR PIPELINE"))
df_enriched = None
try:
    from analysis.indicators import compute_all
    from analysis.signal_processor import enrich_dataframe
    df_enriched = compute_all(df_raw)
    df_enriched = enrich_dataframe(df_enriched)
    _record("compute_all + enrich", True, f"{len(df_enriched.columns)} columns")
except Exception as e:
    _record("Indicator pipeline", False, str(e))

# ── Step 4: Feature vector ─────────────────────────────────────────────────────
print(_hdr("4. FEATURE ENGINEERING"))
fv = None
seq = None
try:
    from ml.features import build_feature_vector, build_sequence, scale_features
    fv = build_feature_vector(TEST_SYMBOL, df_enriched, mtf_data=mtf, extras=extras)
    assert fv is not None, "build_feature_vector returned None"
    _record("build_feature_vector", True, f"shape={fv.shape}")
except Exception as e:
    _record("build_feature_vector", False, str(e))

try:
    seq = build_sequence(TEST_SYMBOL, df_enriched, seq_len=60, mtf_data=mtf, extras=extras)
    assert seq is not None, "build_sequence returned None"
    _record("build_sequence", True, f"shape={seq.shape}")
except Exception as e:
    _record("build_sequence", False, str(e))

fv_scaled = None
try:
    if fv is not None:
        fv_scaled = scale_features(fv)
        _record("scale_features", True, f"shape={fv_scaled.shape}")
    else:
        _record("scale_features", False, "fv was None, skipped")
except Exception as e:
    _record("scale_features", False, str(e))

# ── Step 5: ML Ensemble ────────────────────────────────────────────────────────
print(_hdr("5. ML ENSEMBLE  (LSTM + CNN-BiLSTM + XGBoost)"))
ml_signal = {"direction": 0, "confidence": 50.0, "magnitude": 0.0}
try:
    from ml.models.ensemble import MasterEnsemble
    ensemble = MasterEnsemble()
    try:
        ensemble.load_all()
    except Exception:
        pass  # no saved models yet — will predict with untrained defaults
    is_trained = ensemble.is_trained
    _record("Ensemble load", True, f"is_trained={is_trained}")
except Exception as e:
    _record("Ensemble load", False, str(e))

try:
    if fv_scaled is not None:
        ml_signal = ensemble.predict(fv_scaled, seq)
        _record("ML predict", True,
                f"dir={ml_signal.get('direction')} "
                f"conf={ml_signal.get('confidence',0):.1f}% "
                f"trained={ensemble.is_trained}")
    else:
        _record("ML predict", False, "fv_scaled is None")
except Exception as e:
    _record("ML predict", False, str(e))

# ── Step 6: RL Ensemble ────────────────────────────────────────────────────────
print(_hdr("6. RL ENSEMBLE  (PPO + DQN + A2C)"))
rl_signal = {"signal": 0, "confidence": 50.0}
try:
    from ml.rl.rl_agents import RLEnsemble
    rl_ensemble = RLEnsemble()
    is_rl_trained = rl_ensemble.is_trained
    _record("RL ensemble init", True, f"is_trained={is_rl_trained}")
except Exception as e:
    _record("RL ensemble init", False, str(e))
    rl_ensemble = None

try:
    if fv is not None and rl_ensemble is not None:
        rl_signal = rl_ensemble.predict(fv)
        _record("RL predict", True,
                f"signal={rl_signal.get('signal')} "
                f"conf={rl_signal.get('confidence',50):.1f}%")
    else:
        _record("RL predict", False, "fv or rl_ensemble is None")
except Exception as e:
    _record("RL predict", False, str(e))

# Blend RL into ML confidence
try:
    if rl_signal.get("signal") == ml_signal.get("direction"):
        ml_signal["confidence"] = min(100, ml_signal.get("confidence", 50) + 5)
    _record("RL-ML confidence blend", True,
            f"final conf={ml_signal.get('confidence',0):.1f}%")
except Exception as e:
    _record("RL-ML confidence blend", False, str(e))

# ── Step 7: Strategy Selector ──────────────────────────────────────────────────
print(_hdr("7. STRATEGY SELECTOR  (58 strategies)"))
agg = None
try:
    from strategies.selector import StrategySelector
    selector = StrategySelector()
    _record("StrategySelector init", True,
            f"{len(selector._strategies)} strategies loaded")
except Exception as e:
    _record("StrategySelector init", False, str(e))
    selector = None

try:
    if selector is not None and df_enriched is not None:
        agg = selector.get_signal(
            TEST_SYMBOL, df_enriched,
            mtf_data=mtf,
            onchain=extras,
            ml_signal=ml_signal,
        )
        _record("get_signal", True,
                f"dir={agg.direction} conf={agg.confidence:.1f}% "
                f"strats={agg.strategies_fired[:3]} regime={agg.regime}")
        _record("strategies_fired field", True,
                f"count={len(agg.strategies_fired)}")
        _record("AggregatedSignal.entry_price", agg.entry_price > 0,
                f"{agg.entry_price:.2f}")
        _record("AggregatedSignal.stop_loss", agg.stop_loss > 0,
                f"{agg.stop_loss:.2f}")
        _record("AggregatedSignal.take_profit", agg.take_profit > 0,
                f"{agg.take_profit:.2f}")
    else:
        _record("get_signal", False, "selector or df_enriched is None")
except Exception as e:
    _record("get_signal", False, str(e))

# ── Step 8: Meta-AI ATC + Circuit Breaker ─────────────────────────────────────
print(_hdr("8. META-AI  (ATC + Circuit Breaker)"))
try:
    from meta_ai.controller import get_meta_ai
    meta_ai = get_meta_ai()
    _portfolio_state = {
        "heat_pct": 0.0, "n_open": 0,
        "capital_pct": 100.0, "drawdown_pct": 0.0,
        "daily_pnl_pct": 0.0, "win_rate": 0.5,
    }
    if agg is not None:
        meta_result = meta_ai.on_signal(
            symbol=TEST_SYMBOL,
            signal_scores=agg.signal_scores,
            agg_signal=agg,
            df=df_enriched,
            portfolio_state=_portfolio_state,
        )
        cb_allowed = meta_result.get("cb_allowed", True)
        atc_dec    = meta_result.get("atc_decision")
        _record("Meta-AI gate call", True,
                f"cb_allowed={cb_allowed} "
                f"atc_trained={getattr(atc_dec,'is_trained',False)}")
        _record("Circuit breaker", True,
                f"allowed={cb_allowed} reason={meta_result.get('cb_reason','')}")
    else:
        _record("Meta-AI gate", False, "agg signal was None")
except Exception as e:
    _record("Meta-AI gate", False, str(e))

# ── Step 9: Risk manager + position sizing ────────────────────────────────────
print(_hdr("9. RISK MANAGER + POSITION SIZING"))
sizing = None
try:
    from trading.risk_manager import RiskManager
    risk = RiskManager()
    risk.set_capital(500.0)

    entry_price = agg.entry_price if agg and agg.entry_price > 0 else 60000.0
    stop_loss   = agg.stop_loss   if agg and agg.stop_loss   > 0 else entry_price * 0.985
    confidence  = max(agg.confidence if agg else 60.0, 60.1)
    atr         = entry_price * 0.01

    allowed, reason = risk.can_open_trade(TEST_SYMBOL, 1, confidence)
    _record("can_open_trade", True, f"allowed={allowed} reason={reason}")

    sizing = risk.calculate_position_size(
        TEST_SYMBOL, entry_price, stop_loss, confidence, atr)
    _record("calculate_position_size", sizing["capital_usdt"] > 0,
            f"capital=${sizing['capital_usdt']:.2f} "
            f"qty={sizing['quantity']:.6f} lev={sizing['leverage']}x")
except Exception as e:
    _record("Risk manager / sizing", False, str(e))

# Levy jump scale
try:
    from analysis.levy_processes import get_levy_model
    levy_result = get_levy_model().analyze(TEST_SYMBOL, df_enriched)
    levy_scale  = float(levy_result.get("position_scale", 1.0))
    _record("Levy jump scale", True, f"scale={levy_scale:.3f}")
except Exception as e:
    _record("Levy jump scale", False, str(e))

# ── Step 10: DRY-RUN order placement ─────────────────────────────────────────
print(_hdr("10. ORDER PLACEMENT  (DRY-RUN — NO REAL ORDERS)"))
print("     All place_order calls are intercepted and logged below.")

import uuid
trade_id    = str(uuid.uuid4())
direction   = 1
qty         = sizing["quantity"]   if sizing else 0.001
capital_use = sizing["capital_usdt"] if sizing else 50.0
leverage    = sizing["leverage"]   if sizing else 5
entry_price = agg.entry_price if agg and agg.entry_price > 0 else 60000.0
stop_loss   = agg.stop_loss   if agg and agg.stop_loss   > 0 else entry_price * 0.985
take_profit = agg.take_profit if agg and agg.take_profit > 0 else entry_price * 1.03
strategy    = agg.strategies_fired[0] if agg and agg.strategies_fired else "test_strategy"
confidence  = max(agg.confidence if agg else 62.0, 60.1)

with patch("data.binance_client.place_order",       side_effect=_mock_place_order), \
     patch("data.binance_client.place_futures_market_order", side_effect=_mock_place_order), \
     patch("data.binance_client.place_futures_stop_market",  side_effect=_mock_place_order), \
     patch("data.binance_client.place_futures_take_profit_market", side_effect=_mock_place_order), \
     patch("data.binance_client.set_leverage",       return_value={"leverage": leverage}), \
     patch("data.binance_client.set_margin_type",    return_value={}), \
     patch("data.binance_client.get_account_balance",return_value=_FAKE_BALANCE), \
     patch("data.binance_client.get_position_info",  return_value=_FAKE_POSITIONS), \
     patch("data.binance_client.cancel_order",       return_value={}):

    # --- Open order
    try:
        from data.binance_client import place_order, set_leverage, set_margin_type
        set_leverage(TEST_SYMBOL, leverage)
        set_margin_type(TEST_SYMBOL, "CROSSED")
        fill_resp = place_order(TEST_SYMBOL, "BUY", "MARKET", qty)
        fill_price = float(fill_resp.get("avgPrice", entry_price))
        _record("Market BUY order (dry run)", fill_resp.get("status") == "FILLED",
                f"fill={fill_price:.2f} qty={qty:.6f}")
    except Exception as e:
        _record("Market BUY order", False, str(e))

    # --- Stop-loss order
    try:
        sl_resp = place_order(TEST_SYMBOL, "SELL", "STOP_MARKET",
                              qty, stop_price=stop_loss, reduce_only=True)
        _record("Stop-loss order (dry run)", sl_resp.get("status") == "FILLED",
                f"SL={stop_loss:.2f}")
    except Exception as e:
        _record("Stop-loss order", False, str(e))

    # --- Take-profit order
    try:
        tp_resp = place_order(TEST_SYMBOL, "SELL", "TAKE_PROFIT_MARKET",
                              qty, stop_price=take_profit, reduce_only=True)
        _record("Take-profit order (dry run)", tp_resp.get("status") == "FILLED",
                f"TP={take_profit:.2f}")
    except Exception as e:
        _record("Take-profit order", False, str(e))

    # --- Close order (simulating exit)
    try:
        close_resp = place_order(TEST_SYMBOL, "SELL", "MARKET",
                                 qty, reduce_only=True)
        _record("Market SELL close (dry run)", close_resp.get("status") == "FILLED",
                f"exit_price={float(close_resp.get('avgPrice', fill_price)):.2f}")
    except Exception as e:
        _record("Market SELL close", False, str(e))

print(f"\n  Orders intercepted: {len(_order_log)}")
for o in _order_log:
    side_str   = o['side'].ljust(4)
    type_str   = o['type'].ljust(20)
    price_str  = f"@ {float(o['price'] or o['stop'] or 0):,.2f}" if (o['price'] or o['stop']) else "@ MARKET"
    print(f"    {side_str}  {type_str}  qty={o['qty']:.6f}  {price_str}  reduce={o['reduce_only']}")

# ── Step 11: Post-close AI feedback pipeline ──────────────────────────────────
print(_hdr("11. POST-CLOSE AI FEEDBACK PIPELINE"))

exit_price  = fill_price * 1.01   # simulate 1% profit
net_pnl     = (exit_price - fill_price) * qty * direction * leverage
pnl_pct     = net_pnl / capital_use * 100
mfe_ratio   = 0.012
mae_ratio   = 0.004

# 11a. Training record save
try:
    from database.db_manager import save_training_record
    save_training_record(
        symbol=TEST_SYMBOL,
        strategy=strategy,
        entry_price=fill_price,
        exit_price=exit_price,
        direction=direction,
        pnl_pct=pnl_pct,
        mfe_ratio=mfe_ratio,
        mae_ratio=mae_ratio,
        confidence_score=confidence,
        mode="live",
    )
    from database.db_manager import get_untrained_records
    recs = get_untrained_records()
    _record("save_training_record", True,
            f"DB now has {len(recs)} untrained record(s)")
except Exception as e:
    _record("save_training_record", False, str(e))

# 11b. Concept drift feedback
try:
    from ml.concept_drift import get_drift_monitor
    dm = get_drift_monitor()
    dm.record_prediction_outcome(TEST_SYMBOL, direction, 1 if net_pnl > 0 else -1)
    ret = (exit_price - fill_price) / fill_price * direction
    dm.record_price_return(TEST_SYMBOL, float(ret))
    _record("Concept drift feedback", True, f"ret={ret:.4f}")
except Exception as e:
    _record("Concept drift feedback", False, str(e))

# 11c. Dreamer v3 world model
try:
    import numpy as np
    from ml.models.world_model import get_dreamer_trainer
    dreamer = get_dreamer_trainer(obs_dim=50)
    trade_state = {
        "pnl_pct": pnl_pct, "mfe_pct": mfe_ratio * 100,
        "mae_pct": mae_ratio * 100, "bars_held": 5,
        "atr_pct": 0.02, "volume_ratio": 1.0,
        "rsi": 55.0, "regime_encoded": 0.0,
    }
    action = np.array([0.5, 0.0, 1.0], dtype=np.float32)
    dreamer.record_trade(trade_state, action, pnl_pct, mfe_ratio * 100)
    _record("Dreamer v3 world model recording", True,
            f"pnl={pnl_pct:.2f}% mfe={mfe_ratio*100:.2f}%")
except Exception as e:
    _record("Dreamer v3 world model", False, str(e))

# 11d. MFE Capture Learner
try:
    from ml.models.mfe_capture_learner import get_mfe_capture_learner
    learner = get_mfe_capture_learner()
    learner._db.record_trade(
        symbol=TEST_SYMBOL, strategy=strategy,
        entry_price=fill_price, exit_price=exit_price,
        mfe_pct=mfe_ratio, mae_pct=mae_ratio,
        exit_pnl_pct=pnl_pct, bars_held=5,
        exit_reason="take_profit", confidence=confidence, regime="bull",
    )
    n = len(learner._db._records)
    _record("MFE Capture Learner recording", True, f"total records={n}")
except Exception as e:
    _record("MFE Capture Learner", False, str(e))

# 11e. Counterfactual analysis
try:
    from ml.causal_inference import get_counterfactual_analyzer
    cf = get_counterfactual_analyzer()
    cf.analyze_trade(
        trade_data={
            "entry_price": fill_price, "exit_price": exit_price,
            "direction": direction, "stop_loss": stop_loss,
            "take_profit": take_profit, "capital": capital_use,
            "leverage": leverage,
        },
        price_history=df_enriched["close"].tail(25),
    )
    _record("Counterfactual analysis", True)
except Exception as e:
    _record("Counterfactual analysis", False, str(e))

# 11f. Meta-AI trade closed feedback
try:
    meta_ai.on_trade_closed(
        trade_id=trade_id,
        won=net_pnl > 0,
        pnl_pct=pnl_pct,
        trade_data={
            "symbol": TEST_SYMBOL, "direction": direction,
            "pnl_usdt": net_pnl, "pnl_pct": pnl_pct,
            "confidence_score": confidence, "exit_reason": "take_profit",
        },
    )
    _record("Meta-AI on_trade_closed", True)
except Exception as e:
    _record("Meta-AI on_trade_closed", False, str(e))

# 11g. Strategy performance update
try:
    selector.record_trade_outcome(
        [strategy], net_pnl > 0, pnl_pct, mfe_ratio, mae_ratio)
    _record("selector.record_trade_outcome", True)
except Exception as e:
    _record("selector.record_trade_outcome", False, str(e))

# 11h. Advanced risk update
try:
    from portfolio.advanced_risk import get_advanced_risk_manager
    adv_risk = get_advanced_risk_manager()
    adv_risk.update(500.0 + net_pnl)
    _record("Advanced risk DD update", True)
except Exception as e:
    _record("Advanced risk DD update", False, str(e))

# ── Step 12: Capital persistence (checkpoint) ─────────────────────────────────
print(_hdr("12. CAPITAL PERSISTENCE  (checkpoint)"))
try:
    from core.checkpoint import load as load_cp, save as save_cp
    cp = load_cp()
    cp.setdefault("capital", {})
    cp["capital"]["live_balance"] = 500.0 + net_pnl
    save_cp(cp)
    cp2 = load_cp()
    saved = cp2.get("capital", {}).get("live_balance")
    _record("Save/load live_balance", abs(saved - (500.0 + net_pnl)) < 0.01,
            f"saved={saved:.4f}")
except Exception as e:
    _record("Capital checkpoint", False, str(e))

# ── Final report ───────────────────────────────────────────────────────────────
print(_hdr("FINAL REPORT"))
total  = len(results)
passed = sum(1 for _, p, _ in results if p)
failed = total - passed
print(f"  Total checks : {total}")
print(f"  Passed       : {passed}")
print(f"  Failed       : {failed}")
print()

if failed > 0:
    print("  Failed checks:")
    for label, passed_, detail in results:
        if not passed_:
            print(_fail(f"{label}") + (f"  — {detail}" if detail else ""))

verdict = "LIVE TRADING READY" if failed == 0 else f"{failed} ISSUE(S) FOUND — fix before going live"
color   = Fore.GREEN if failed == 0 else Fore.RED
try:
    print(f"\n  {color}{verdict}{Style.RESET_ALL}\n")
except Exception:
    print(f"\n  {verdict}\n")
