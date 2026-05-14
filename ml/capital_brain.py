"""
CapitalBrain — Self-Learning Capital Allocation Intelligence
=============================================================
Invented to fill the gap identified in the 509-trade data audit:

PROBLEM:
All 509 closed trades have capital_usdt stored in the database, but
ZERO intelligence systems use it for capital allocation decisions.
The risk_manager allocates capital purely by formula (confidence_score),
not by learning from what actually worked in the past.

WHAT CAPITALBRAINS LEARNS FROM YOUR 509 TRADES:
1. Confidence → Return relationship (does 80% conf really outperform 60%?)
2. Capital size → Return relationship (do larger positions perform better or worse?)
3. Strategy → Optimal capital % (momentum strategies may need bigger positions, mean reversion smaller)
4. Regime → Capital efficiency (how much capital per unit of market risk pays off best)
5. Leverage → P&L impact (which leverage tiers actually generated profit vs losses)
6. Duration → Capital efficiency (short vs long hold time per dollar invested)

OUTPUT — Capital Multiplier:
For each new trade signal, CapitalBrain outputs a multiplier [0.5, 2.0]:
  0.5 → reduce capital by 50% (historically bad conditions)
  1.0 → use the base risk_manager allocation (neutral)
  2.0 → double the capital (historically excellent conditions)

This is ADDED ON TOP of the confidence-proportional formula, not replacing it.
The risk_manager formula provides the baseline; CapitalBrain adjusts it based
on what actually worked across the 509 historical trades.

TRAINING:
- Reads all closed trades with capital_usdt, confidence_score, pnl_pct, strategy, regime, leverage
- Groups trades into bins by confidence (10pp bands), strategy, regime, leverage tier
- Computes Sharpe ratio per bin (P&L / std(P&L)) — bins with high Sharpe get multiplier > 1.0
- Uses Gradient Boosting regression for smooth generalisation across bins
- Retrains every 50 new closed trades
- Persists model to disk (survives restarts)

DATA FLOW:
Source  : database.db_manager.get_closed_trades() — all 509 trades
          database.db_manager.get_untrained_records() — capital_usdt now stored
Output  : multiplier [0.5, 2.0] → trading/risk_manager.calculate_position_size()
Retrain : ml/trainer.py incremental_update() calls maybe_retrain() every cycle
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from pathlib import Path
import threading
import time

from core.logger import get_logger

log = get_logger("capital_brain")

_SAVE_PATH = Path("storage/models/capital_brain.pkl")
_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── CapitalBrain ──────────────────────────────────────────────────────────────

class CapitalBrain:
    """
    Learns optimal capital allocation multipliers from historical trade outcomes.

    self.predict(confidence, strategy, regime, leverage) → multiplier [0.5, 2.0]
    """

    def __init__(self):
        self._model         = None     # sklearn GradientBoostingRegressor
        self._is_trained    = False
        self._n_trades      = 0        # trades used in last training
        self._last_train_ts = 0.0
        self._lock          = threading.Lock()

        # Fallback table: bin-based lookup when model not trained
        self._bin_multipliers: Dict[str, float] = {}

        # Try loading from disk
        self.load()

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, trades: list) -> bool:
        """
        Train on list of closed trade dicts.
        Each dict must have: capital_usdt, confidence_score, pnl_pct,
                             strategy, regime, leverage, duration_minutes.

        Returns True if training succeeded.
        """
        if len(trades) < 30:
            log.info(f"CapitalBrain: need ≥30 trades, have {len(trades)}")
            return False

        rows = []
        for t in trades:
            try:
                cap   = float(t.get("capital_usdt") or 0)
                conf  = float(t.get("confidence_score") or 50)
                pnl   = float(t.get("pnl_pct") or 0)
                lev   = int(t.get("leverage") or 1)
                dur   = int(t.get("duration_minutes") or 0)
                strat = str(t.get("strategy") or "unknown")
                reg   = str(t.get("regime") or "unknown")

                if cap <= 0:
                    continue

                rows.append({
                    "capital_usdt":     cap,
                    "confidence_score": conf,
                    "pnl_pct":          pnl,
                    "leverage":         lev,
                    "duration_minutes": dur,
                    "strategy":         strat,
                    "regime":           reg,
                    "won":              float(pnl > 0),
                    # Capital efficiency: return per dollar of margin
                    "capital_efficiency": pnl / max(cap, 1.0),
                })
            except Exception:
                continue

        if len(rows) < 20:
            return False

        df = pd.DataFrame(rows)

        # ── Build Sharpe-based multipliers per condition bin ──────────────────

        # Confidence bins (10pp wide)
        df["conf_bin"] = (df["confidence_score"] // 10 * 10).astype(int)

        # Leverage bins
        df["lev_bin"]  = pd.cut(df["leverage"], bins=[0, 3, 7, 11, 100],
                                  labels=["low_lev", "mid_lev", "high_lev", "ultra_lev"])

        # Build fallback bin multipliers (mean capital_efficiency per conf_bin)
        bin_stats = df.groupby("conf_bin")["capital_efficiency"].agg(
            ["mean", "std", "count"])
        bin_stats["sharpe"] = (bin_stats["mean"] /
                                (bin_stats["std"] + 1e-10))

        overall_sharpe = float(df["capital_efficiency"].mean() /
                                (df["capital_efficiency"].std() + 1e-10))

        new_bins = {}
        for conf_bin, row2 in bin_stats.iterrows():
            if row2["count"] < 5:
                mult = 1.0   # not enough data → neutral
            else:
                # Multiplier: Sharpe of this bin / overall Sharpe
                mult = float(np.clip(row2["sharpe"] / (overall_sharpe + 0.01) * 1.0,
                                      0.5, 2.0))
            new_bins[int(conf_bin)] = mult

        with self._lock:
            self._bin_multipliers = new_bins

        # ── Gradient Boosting regression (generalises across bins) ────────────
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.preprocessing import LabelEncoder

            # Features: confidence, leverage, confidence_sq, lev_sq, strat_enc, reg_enc
            le_strat = LabelEncoder().fit(df["strategy"])
            le_reg   = LabelEncoder().fit(df["regime"])

            X = np.column_stack([
                df["confidence_score"].values,
                df["leverage"].values,
                df["confidence_score"].values ** 2,
                np.log1p(df["duration_minutes"].values),
                le_strat.transform(df["strategy"]),
                le_reg.transform(df["regime"]),
            ])

            # Target: capital efficiency per trade (return / capital)
            y = df["capital_efficiency"].values

            model = GradientBoostingRegressor(
                n_estimators=100, max_depth=3,
                learning_rate=0.1, subsample=0.8,
                random_state=42
            )
            model.fit(X, y)

            # Compute baseline efficiency for normalisation
            baseline = float(y.mean())

            with self._lock:
                self._model      = (model, le_strat, le_reg, baseline)
                self._is_trained = True
                self._n_trades   = len(df)

            log.info(f"CapitalBrain trained on {len(df)} trades — "
                     f"baseline_eff={baseline:.4f}  "
                     f"{len(new_bins)} conf-bins learned")
            self.save()
            return True

        except ImportError:
            # sklearn not available: use bin table only
            with self._lock:
                self._is_trained = len(new_bins) >= 3
                self._n_trades   = len(df)
            log.info(f"CapitalBrain: bin-only mode ({len(new_bins)} bins, no sklearn)")
            self.save()
            return self._is_trained

        except Exception as _e:
            log.warning(f"CapitalBrain GB training error: {_e} — using bin fallback")
            with self._lock:
                self._is_trained = len(new_bins) >= 3
            return self._is_trained

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, confidence: float, strategy: str = "",
                 regime: str = "unknown", leverage: int = 1,
                 duration_hint_min: float = 30.0) -> float:
        """
        Predict capital multiplier for a new trade signal.

        Returns float in [0.5, 2.0]:
            < 1.0 → reduce capital (historically bad conditions)
            1.0   → neutral (use base risk_manager formula)
            > 1.0 → increase capital (historically strong conditions)

        Called from risk_manager.calculate_position_size() after the base
        formula computes target_per_slot.
        """
        with self._lock:
            model_data       = self._model
            bin_mult         = dict(self._bin_multipliers)
            is_trained       = self._is_trained

        if not is_trained:
            return 1.0   # not trained yet → neutral

        # ── Try full GB model first ──────────────────────────────────────────
        if model_data is not None:
            try:
                model, le_strat, le_reg, baseline = model_data

                # Encode strategy / regime (use 0 if unseen label)
                try:
                    strat_enc = le_strat.transform([strategy])[0]
                except ValueError:
                    strat_enc = 0
                try:
                    reg_enc = le_reg.transform([regime])[0]
                except ValueError:
                    reg_enc = 0

                X = np.array([[
                    confidence,
                    leverage,
                    confidence ** 2,
                    np.log1p(duration_hint_min),
                    strat_enc,
                    reg_enc,
                ]])
                pred_eff = float(model.predict(X)[0])

                # Multiplier = predicted efficiency / baseline efficiency
                if abs(baseline) > 1e-6:
                    mult = float(np.clip(pred_eff / baseline, 0.5, 2.0))
                else:
                    mult = 1.0

                return mult
            except Exception as _pe:
                log.debug(f"CapitalBrain GB predict error: {_pe}")

        # ── Fallback: confidence bin lookup ──────────────────────────────────
        conf_bin = int(confidence // 10 * 10)
        # Try exact bin, then nearest bin
        if conf_bin in bin_mult:
            return float(bin_mult[conf_bin])
        # Nearest bin
        if bin_mult:
            nearest = min(bin_mult.keys(), key=lambda b: abs(b - conf_bin))
            return float(bin_mult[nearest])
        return 1.0

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        try:
            import joblib
            with self._lock:
                data = {
                    "model":           self._model,
                    "bin_multipliers": self._bin_multipliers,
                    "is_trained":      self._is_trained,
                    "n_trades":        self._n_trades,
                }
            joblib.dump(data, _SAVE_PATH)
        except Exception as _e:
            log.debug(f"CapitalBrain save error: {_e}")

    def load(self) -> bool:
        try:
            if not _SAVE_PATH.exists():
                return False
            import joblib
            data = joblib.load(_SAVE_PATH)
            with self._lock:
                self._model           = data.get("model")
                self._bin_multipliers = data.get("bin_multipliers", {})
                self._is_trained      = data.get("is_trained", False)
                self._n_trades        = data.get("n_trades", 0)
            log.info(f"CapitalBrain loaded — {self._n_trades} trades, "
                     f"trained={self._is_trained}")
            return True
        except Exception as _e:
            log.debug(f"CapitalBrain load error: {_e}")
            return False

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "is_trained":    self._is_trained,
                "n_trades":      self._n_trades,
                "n_conf_bins":   len(self._bin_multipliers),
                "model_type":    "GradientBoosting" if self._model else "bin_table",
                "bin_preview":   {str(k): round(v, 3)
                                  for k, v in sorted(self._bin_multipliers.items())},
            }


# ── Module singleton ──────────────────────────────────────────────────────────

_brain: Optional[CapitalBrain] = None
_brain_lock = threading.Lock()


def get_capital_brain() -> CapitalBrain:
    """Returns the singleton CapitalBrain, loading from disk if available."""
    global _brain
    with _brain_lock:
        if _brain is None:
            _brain = CapitalBrain()
    return _brain


def maybe_retrain(force: bool = False) -> None:
    """
    Retrain CapitalBrain if ≥50 new closed trades are available.
    Called from ml/trainer.py incremental_update() every training cycle.
    """
    try:
        brain = get_capital_brain()
        from database.db_manager import get_closed_trades
        trades = get_closed_trades(mode="paper", limit=2000)
        n = len(trades)

        if n < 30:
            return
        if not force and n < brain._n_trades + 50:
            return   # wait for 50 more trades

        log.info(f"CapitalBrain retraining on {n} closed trades...")
        brain.train(trades)
    except Exception as _e:
        log.debug(f"CapitalBrain retrain error: {_e}")
