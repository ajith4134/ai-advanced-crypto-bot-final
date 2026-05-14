"""
Causal Inference for Crypto Trading
====================================
Current ML models find CORRELATIONS. This module finds CAUSATION.

The difference matters enormously:
  - RSI and price are correlated. But does RSI CAUSE price to move, or does
    price movement cause RSI to change? (Answer: price causes RSI, not vice versa)
  - High BTC volume often precedes price moves. But is the volume causing the move,
    or is an external event (news) causing BOTH volume AND price to move simultaneously?

If a strategy relies on spurious correlation rather than causal relationship,
it will fail when that correlation breaks (regime change, new market participants, etc.)

Four tools implemented:
  1. Granger Causality  — does feature X help PREDICT future returns?
  2. DoWhy / Structural Causal Model — explicit causal graph reasoning
  3. Propensity Score Matching — estimate treatment effects (e.g., "what's the
     effect of high funding rate on 4h returns, controlling for confounders?")
  4. Counterfactual Trade Analysis — "what if I had exited 2 bars earlier?"

Integration:
  - CausalFeatureRanker: ranks features by causal impact, not just correlation
  - Used by ml/features.py to weight features in ensemble
  - CausalSignalValidator: validates each strategy's signals have causal backing
  - Filters spurious strategies from selector
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import threading
import json

from core.logger import get_logger

log = get_logger("causal_inference")

_RESULTS_DIR = Path("storage/causal_analysis")
_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Optional imports
try:
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    from statsmodels.tsa.vector_ar.var_model import VAR
    _STATSMODELS = True
except ImportError:
    _STATSMODELS = False
    log.warning("statsmodels not available — Granger causality disabled")

try:
    import dowhy
    from dowhy import CausalModel
    _DOWHY = True
    log.info("DoWhy available — full causal graph reasoning enabled")
except ImportError:
    _DOWHY = False
    log.debug("DoWhy not installed — using Granger + IV fallbacks")


# ── 1. Granger Causality Tester ───────────────────────────────────────────────

class GrangerCausalityAnalyzer:
    """
    Tests whether time series X Granger-causes Y.
    X Granger-causes Y if past values of X improve prediction of Y
    beyond what Y's own past values provide.

    For trading: Does RSI Granger-cause returns? Does volume Granger-cause vol?
    This is NOT true causality but a strong predictive causal signal.
    """

    def __init__(self, max_lag: int = 5, significance: float = 0.05):
        self.max_lag      = max_lag
        self.significance = significance
        self._cache: Dict[str, Dict] = {}

    def test(self, cause: pd.Series, effect: pd.Series,
             name: str = "") -> Dict:
        """
        Test if `cause` Granger-causes `effect`.
        Returns dict with p_value, is_causal, optimal_lag, f_stat.
        """
        if not _STATSMODELS:
            return {"is_causal": False, "p_value": 1.0, "source": "unavailable"}

        cache_key = f"{name}_{len(cause)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            # Align and clean
            df = pd.DataFrame({"y": effect, "x": cause}).dropna()
            if len(df) < self.max_lag * 5:
                return {"is_causal": False, "p_value": 1.0, "reason": "insufficient_data"}

            # Stationarity check
            _, p_adf, *_ = adfuller(df["y"].values, maxlag=self.max_lag)
            if p_adf > 0.1:
                df["y"] = df["y"].diff().dropna()
                df = df.dropna()

            data = df[["y", "x"]].values
            results = grangercausalitytests(data, maxlag=self.max_lag, verbose=False)

            # Find optimal lag (minimum p-value)
            best_lag   = 1
            best_pval  = 1.0
            best_fstat = 0.0
            for lag, result in results.items():
                pval  = result[0]["ssr_ftest"][1]
                fstat = result[0]["ssr_ftest"][0]
                if pval < best_pval:
                    best_pval  = pval
                    best_lag   = lag
                    best_fstat = fstat

            is_causal = best_pval < self.significance
            result = {
                "is_causal":   is_causal,
                "p_value":     float(best_pval),
                "optimal_lag": best_lag,
                "f_stat":      float(best_fstat),
                "significance": self.significance,
                "interpretation": (
                    f"Feature causally precedes target with lag={best_lag}"
                    if is_causal else
                    "No Granger-causal relationship found"
                ),
            }
            self._cache[cache_key] = result
            return result

        except Exception as e:
            log.debug(f"Granger test error: {e}")
            return {"is_causal": False, "p_value": 1.0, "error": str(e)}

    def rank_features_by_causality(self, features_df: pd.DataFrame,
                                     target: pd.Series) -> pd.DataFrame:
        """
        Test all features for Granger causality with target.
        Returns DataFrame sorted by causal strength (F-stat).
        """
        results = []
        for col in features_df.columns:
            r = self.test(features_df[col], target, name=col)
            results.append({
                "feature":     col,
                "is_causal":   r.get("is_causal", False),
                "p_value":     r.get("p_value", 1.0),
                "f_stat":      r.get("f_stat", 0.0),
                "optimal_lag": r.get("optimal_lag", 1),
            })

        df = pd.DataFrame(results)
        df["causal_score"] = df["f_stat"] * df["is_causal"].astype(float)
        return df.sort_values("causal_score", ascending=False)


# ── 2. Structural Causal Model ────────────────────────────────────────────────

class StructuralCausalModel:
    """
    Explicit causal graph for crypto trading features.
    Encodes domain knowledge about causal relationships.

    Known causal structure in crypto:
      - External events (news, macro) → sentiment → price
      - Order flow imbalance → short-term price impact (direct)
      - Funding rate ← price trend (not the other way around in most cases)
      - Volume ↔ volatility (bidirectional, mediated by liquidity)
      - RSI ← price (RSI is computed from price, doesn't cause it)

    Uses DoWhy if available for do-calculus interventions.
    Falls back to partial correlation with confounders controlled.
    """

    CRYPTO_CAUSAL_GRAPH = """
    digraph {
        news_sentiment -> price_return;
        order_flow_imbalance -> price_return;
        macro_btc_return -> price_return;
        volatility -> price_return;
        liquidity -> price_return;
        price_return -> rsi_14;
        price_return -> macd;
        price_return -> volume;
        volume -> volatility;
        price_trend -> funding_rate;
        funding_rate -> sentiment;
        sentiment -> price_return;
        order_flow_imbalance -> volume;
    }
    """

    def __init__(self):
        self._results: Dict = {}

    def estimate_causal_effect(self, data: pd.DataFrame,
                                treatment: str,
                                outcome: str = "price_return",
                                confounders: List[str] = None) -> Dict:
        """
        Estimate the causal effect of `treatment` on `outcome`.
        Answers: "What is the effect of high OFI on next-bar return,
                  controlling for volatility and sentiment?"
        """
        if confounders is None:
            confounders = []

        if _DOWHY and treatment in data.columns and outcome in data.columns:
            return self._dowhy_estimate(data, treatment, outcome, confounders)
        else:
            return self._partial_correlation_estimate(data, treatment, outcome, confounders)

    def _dowhy_estimate(self, data: pd.DataFrame, treatment: str,
                         outcome: str, confounders: List[str]) -> Dict:
        """Full DoWhy causal estimation."""
        try:
            model = CausalModel(
                data     = data,
                treatment= treatment,
                outcome  = outcome,
                common_causes = confounders if confounders else None,
                graph    = self.CRYPTO_CAUSAL_GRAPH if treatment in self.CRYPTO_CAUSAL_GRAPH else None,
            )
            identified  = model.identify_effect(proceed_when_unidentifiable=True)
            estimate    = model.estimate_effect(
                identified,
                method_name="backdoor.linear_regression",
            )
            refutation  = model.refute_estimate(
                identified, estimate,
                method_name="random_common_cause",
            )
            return {
                "causal_effect":    float(estimate.value),
                "p_value":          float(getattr(estimate, "p_value", 0.5)),
                "refutation_score": float(getattr(refutation, "new_effect", estimate.value)),
                "is_robust":        abs(float(getattr(refutation, "new_effect",
                                        estimate.value)) - float(estimate.value)) < 0.1,
                "method":           "dowhy",
                "interpretation":   f"1-unit increase in {treatment} causes "
                                    f"{estimate.value:.4f} change in {outcome}",
            }
        except Exception as e:
            log.debug(f"DoWhy estimate error: {e}")
            return self._partial_correlation_estimate(data, treatment, outcome, confounders)

    def _partial_correlation_estimate(self, data: pd.DataFrame,
                                       treatment: str, outcome: str,
                                       confounders: List[str]) -> Dict:
        """
        Partial correlation as fallback.
        Controls for confounders by regressing them out before computing correlation.
        """
        try:
            from scipy import stats

            if treatment not in data.columns or outcome not in data.columns:
                return {"causal_effect": 0.0, "p_value": 1.0, "method": "unavailable"}

            clean = data[[treatment, outcome] + confounders].dropna()
            if len(clean) < 30:
                return {"causal_effect": 0.0, "p_value": 1.0,
                        "method": "partial_corr", "reason": "insufficient_data"}

            if confounders:
                from sklearn.linear_model import LinearRegression
                lr = LinearRegression()
                # Residualize treatment and outcome against confounders
                X_conf = clean[confounders].values
                t_resid = clean[treatment].values - lr.fit(X_conf, clean[treatment]).predict(X_conf)
                o_resid = clean[outcome].values   - lr.fit(X_conf, clean[outcome]).predict(X_conf)
                corr, pval = stats.pearsonr(t_resid, o_resid)
            else:
                corr, pval = stats.pearsonr(clean[treatment].values,
                                             clean[outcome].values)

            return {
                "causal_effect": float(corr),
                "p_value":       float(pval),
                "is_robust":     pval < 0.05,
                "method":        "partial_correlation",
                "n_samples":     len(clean),
                "interpretation": f"Partial correlation of {treatment} with {outcome}: {corr:.4f}",
            }
        except Exception as e:
            return {"causal_effect": 0.0, "p_value": 1.0, "error": str(e)}

    def identify_spurious_features(self, features_df: pd.DataFrame,
                                    returns: pd.Series) -> Dict[str, bool]:
        """
        For each feature, test if its correlation with returns survives
        controlling for known confounders (BTC return, volatility).
        Returns dict: feature → is_spurious
        """
        spurious = {}
        confounders = [c for c in ["btc_return", "volatility", "volume"]
                       if c in features_df.columns]

        for col in features_df.columns:
            if col in confounders:
                continue
            data = features_df[[col] + confounders].copy()
            data["returns"] = returns
            result = self._partial_correlation_estimate(data, col, "returns", confounders)
            # Spurious = significant raw correlation but insignificant partial
            raw_corr  = features_df[col].corr(returns)
            partial   = result.get("causal_effect", 0)
            spurious[col] = (abs(raw_corr) > 0.1 and result.get("p_value", 1.0) > 0.1)

        return spurious


# ── 3. Propensity Score Matching ──────────────────────────────────────────────

class PropensityScoreAnalyzer:
    """
    Estimates Average Treatment Effect (ATE) using propensity score matching.

    Example: "What is the causal effect of high funding rate (treatment)
    on 4h returns (outcome), controlling for the fact that high funding
    usually coincides with bull markets?"

    Matching ensures we compare "similar" market conditions — apples to apples.
    """

    def estimate_treatment_effect(self, data: pd.DataFrame,
                                   treatment_col: str,
                                   outcome_col: str,
                                   covariate_cols: List[str],
                                   threshold: float = None) -> Dict:
        """
        Args:
          treatment_col: binary or continuous treatment variable
          outcome_col:   what we want to measure the effect on
          covariate_cols: confounders to control for
          threshold:     if not None, binarize treatment at this threshold
        """
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            df = data[[treatment_col, outcome_col] + covariate_cols].dropna()
            if len(df) < 50:
                return {"ate": 0.0, "method": "propensity_score",
                        "reason": "insufficient_data"}

            # Binarize treatment
            if threshold is not None:
                treated = (df[treatment_col] > threshold).astype(int)
            else:
                median  = df[treatment_col].median()
                treated = (df[treatment_col] > median).astype(int)

            X = df[covariate_cols].values
            y = treated.values

            scaler = StandardScaler()
            X_s    = scaler.fit_transform(X)

            # Estimate propensity scores P(T=1 | X)
            ps_model = LogisticRegression(max_iter=500, C=1.0)
            ps_model.fit(X_s, y)
            propensity = ps_model.predict_proba(X_s)[:, 1]

            # IPW (Inverse Probability Weighting) estimator
            # ATE = E[Y(1) - Y(0)]
            outcome = df[outcome_col].values
            w1 = treated / np.clip(propensity, 0.05, 0.95)
            w0 = (1 - treated) / np.clip(1 - propensity, 0.05, 0.95)

            ate_treated  = np.mean(w1 * outcome) / np.mean(w1)
            ate_control  = np.mean(w0 * outcome) / np.mean(w0)
            ate          = ate_treated - ate_control

            # Bootstrap confidence interval
            n_boot = 200
            boot_ates = []
            for _ in range(n_boot):
                idx   = np.random.choice(len(outcome), len(outcome), replace=True)
                b_out = outcome[idx]
                b_t   = treated.values[idx]
                b_ps  = propensity[idx]
                bw1   = b_t / np.clip(b_ps, 0.05, 0.95)
                bw0   = (1-b_t) / np.clip(1-b_ps, 0.05, 0.95)
                if bw1.sum() > 0 and bw0.sum() > 0:
                    boot_ates.append(
                        np.mean(bw1*b_out)/np.mean(bw1) - np.mean(bw0*b_out)/np.mean(bw0))

            ci_lo = float(np.percentile(boot_ates, 2.5))  if boot_ates else ate - 0.01
            ci_hi = float(np.percentile(boot_ates, 97.5)) if boot_ates else ate + 0.01
            pval  = float(np.mean(np.array(boot_ates) < 0)) if ate > 0 else \
                    float(np.mean(np.array(boot_ates) > 0))

            return {
                "ate":          float(ate),
                "ci_lo":        ci_lo,
                "ci_hi":        ci_hi,
                "p_value":      2 * min(pval, 1 - pval),
                "n_treated":    int(treated.sum()),
                "n_control":    int((1 - treated).sum()),
                "is_significant": abs(ate) > 0 and (ci_lo > 0 or ci_hi < 0),
                "method":       "ipw_propensity_score",
                "interpretation": (
                    f"High {treatment_col} causes {ate:+.4f} change in "
                    f"{outcome_col} (95% CI: [{ci_lo:.4f}, {ci_hi:.4f}])"
                ),
            }
        except Exception as e:
            log.debug(f"Propensity score error: {e}")
            return {"ate": 0.0, "p_value": 1.0, "error": str(e)}


# ── 4. Counterfactual Trade Analyzer ─────────────────────────────────────────

class CounterfactualTradeAnalyzer:
    """
    Answers "what if?" questions about past trades.

    - "What if I had exited 3 bars earlier?"
    - "What if I had used a tighter stop loss?"
    - "What if I had entered on the 4h signal instead of 15m?"

    Uses historical price data to simulate counterfactual outcomes.
    Results stored as training signal for the exit AI.
    """

    def __init__(self):
        self._analyses: List[Dict] = []

    def analyze_trade(self, trade_data: Dict,
                       price_history: pd.Series) -> Dict:
        """
        Analyze a closed trade and compute counterfactual outcomes.

        trade_data keys: entry_price, exit_price, entry_bar, exit_bar,
                         direction, stop_loss, take_profit, capital, leverage
        price_history: Series of prices indexed by bar number
        """
        entry   = float(trade_data.get("entry_price", 0))
        exit_p  = float(trade_data.get("exit_price", entry))
        direction = int(trade_data.get("direction", 1))
        sl      = float(trade_data.get("stop_loss", 0))
        tp      = float(trade_data.get("take_profit", 0))
        capital = float(trade_data.get("capital", 100))
        lev     = float(trade_data.get("leverage", 1))

        if entry <= 0 or len(price_history) < 3:
            return {}

        actual_pnl_pct = (exit_p - entry) / entry * direction * 100

        counterfactuals = {}

        # CF1: Exit 2 bars earlier
        if len(price_history) >= 3:
            cf_exit = float(price_history.iloc[-3])
            cf_pnl  = (cf_exit - entry) / entry * direction * 100
            counterfactuals["exit_2_bars_earlier"] = {
                "exit_price": cf_exit,
                "pnl_pct":    cf_pnl,
                "delta":      cf_pnl - actual_pnl_pct,
                "verdict":    "better" if cf_pnl > actual_pnl_pct else "worse",
            }

        # CF2: Exit at MFE (peak profit)
        if direction == 1:
            mfe_price = float(price_history.max())
        else:
            mfe_price = float(price_history.min())
        cf_mfe_pnl = (mfe_price - entry) / entry * direction * 100
        counterfactuals["exit_at_mfe"] = {
            "exit_price": mfe_price,
            "pnl_pct":    cf_mfe_pnl,
            "delta":      cf_mfe_pnl - actual_pnl_pct,
            "profit_left_on_table": max(0, cf_mfe_pnl - actual_pnl_pct),
        }

        # CF3: Tighter stop loss (50% of current SL distance)
        if sl > 0:
            sl_dist  = abs(entry - sl)
            tight_sl = entry - direction * sl_dist * 0.5
            # Would we have been stopped out?
            if direction == 1:
                min_price = float(price_history.min())
                stopped   = min_price <= tight_sl
            else:
                max_price = float(price_history.max())
                stopped   = max_price >= tight_sl

            if stopped:
                cf_sl_pnl = (tight_sl - entry) / entry * direction * 100
                counterfactuals["tighter_stop"] = {
                    "would_stop_out": True,
                    "pnl_pct": cf_sl_pnl,
                    "delta": cf_sl_pnl - actual_pnl_pct,
                    "verdict": "better" if cf_sl_pnl > actual_pnl_pct else "worse",
                }
            else:
                counterfactuals["tighter_stop"] = {
                    "would_stop_out": False,
                    "pnl_pct": actual_pnl_pct,
                    "delta": 0.0,
                    "verdict": "same",
                }

        # CF4: Exit at first 50% of TP
        if tp > 0:
            half_tp = entry + direction * abs(tp - entry) * 0.5
            # Did price reach half TP?
            if direction == 1:
                reached = float(price_history.max()) >= half_tp
            else:
                reached = float(price_history.min()) <= half_tp

            if reached:
                cf_half_pnl = (half_tp - entry) / entry * direction * 100
                counterfactuals["exit_at_half_tp"] = {
                    "reached": True,
                    "pnl_pct": cf_half_pnl,
                    "delta": cf_half_pnl - actual_pnl_pct,
                }

        # Summary
        best_cf = max(counterfactuals.items(),
                      key=lambda x: x[1].get("pnl_pct", actual_pnl_pct),
                      default=(None, {}))

        analysis = {
            "actual_pnl_pct":     actual_pnl_pct,
            "counterfactuals":    counterfactuals,
            "best_alternative":   best_cf[0],
            "best_alternative_pnl": best_cf[1].get("pnl_pct", actual_pnl_pct),
            "regret":             max(0, best_cf[1].get("pnl_pct", actual_pnl_pct)
                                      - actual_pnl_pct),
            "capture_ratio":      actual_pnl_pct / max(cf_mfe_pnl, 0.01),
        }
        self._analyses.append(analysis)
        return analysis

    def get_aggregate_insights(self) -> Dict:
        """Summarize counterfactual analyses for strategy improvement."""
        if not self._analyses:
            return {"message": "No counterfactual analyses yet"}

        regrets      = [a["regret"]        for a in self._analyses]
        captures     = [a["capture_ratio"] for a in self._analyses]
        best_alts    = [a["best_alternative"] for a in self._analyses if a["best_alternative"]]

        from collections import Counter
        alt_counts = Counter(best_alts)

        return {
            "total_analyses":     len(self._analyses),
            "avg_regret_pct":     float(np.mean(regrets)),
            "avg_capture_ratio":  float(np.mean(captures)),
            "most_profitable_cf": alt_counts.most_common(1)[0] if alt_counts else None,
            "interpretation": (
                f"Average {np.mean(regrets):.2f}% profit left on table per trade. "
                f"Most common improvement: {alt_counts.most_common(1)[0][0] if alt_counts else 'N/A'}"
            ),
        }


# ── CausalFeatureRanker — used by ml/features.py ─────────────────────────────

class CausalFeatureRanker:
    """
    Ranks features by causal impact on returns.
    Feeds into feature engineering — causal features get higher weight.
    Non-causal (spurious) features get down-weighted or removed.
    """

    def __init__(self):
        self._granger    = GrangerCausalityAnalyzer(max_lag=4)
        self._scm        = StructuralCausalModel()
        self._rankings:  Dict[str, float] = {}
        self._spurious:  Dict[str, bool]  = {}
        self._lock       = threading.Lock()

    def analyze_features(self, features_df: pd.DataFrame,
                          returns: pd.Series,
                          save_results: bool = True) -> Dict[str, float]:
        """
        Full causal analysis of all features.
        Returns dict: feature_name → causal_weight (0-1)
        """
        log.info(f"Running causal feature analysis on {len(features_df.columns)} features...")

        # 1. Granger causality ranking
        granger_df   = self._granger.rank_features_by_causality(features_df, returns)
        granger_scores = dict(zip(granger_df["feature"],
                                   granger_df["causal_score"] / (granger_df["causal_score"].max() + 1e-8)))

        # 2. Spurious correlation detection
        spurious = self._scm.identify_spurious_features(features_df, returns)

        # 3. Combine into causal weight
        causal_weights = {}
        for col in features_df.columns:
            g_score = float(granger_scores.get(col, 0.0))
            is_spur = spurious.get(col, False)

            # Down-weight spurious features
            weight = g_score * (0.2 if is_spur else 1.0)
            causal_weights[col] = float(np.clip(weight, 0.0, 1.0))

        with self._lock:
            self._rankings = causal_weights
            self._spurious = spurious

        # Save results
        if save_results:
            self._save_results({
                "causal_weights": causal_weights,
                "spurious":       spurious,
                "granger_top10":  granger_df.head(10).to_dict("records"),
            })

        n_causal   = sum(1 for v in causal_weights.values() if v > 0.1)
        n_spurious = sum(1 for v in spurious.values() if v)
        log.info(f"Causal analysis: {n_causal} causal features, {n_spurious} spurious")

        return causal_weights

    def get_feature_weight(self, feature_name: str) -> float:
        """Get causal weight for a single feature (default 0.5 if not analyzed)."""
        with self._lock:
            return self._rankings.get(feature_name, 0.5)

    def is_spurious(self, feature_name: str) -> bool:
        with self._lock:
            return self._spurious.get(feature_name, False)

    def _save_results(self, results: Dict) -> None:
        try:
            path = _RESULTS_DIR / "causal_feature_analysis.json"
            # Convert numpy types for JSON serialization
            def convert(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                if isinstance(obj, np.bool_):
                    return bool(obj)
                return obj

            import json
            class NpEncoder(json.JSONEncoder):
                def default(self, o):
                    if isinstance(o, (np.integer, np.floating)):
                        return float(o)
                    if isinstance(o, np.bool_):
                        return bool(o)
                    return super().default(o)

            with open(path, "w") as f:
                json.dump(results, f, indent=2, cls=NpEncoder)
        except Exception as e:
            log.debug(f"Save causal results error: {e}")


# ── CausalSignalValidator — validates strategy signals ────────────────────────

class CausalSignalValidator:
    """
    Validates that each strategy's signals have causal (not just correlational)
    relationship with profitable outcomes.

    Strategies with spurious signals get lower weight in the selector.
    """

    def __init__(self):
        self._granger    = GrangerCausalityAnalyzer(max_lag=3)
        self._ps         = PropensityScoreAnalyzer()
        self._results:   Dict[str, Dict] = {}

    def validate_strategy(self, strategy_name: str,
                           signals: pd.Series,
                           returns: pd.Series,
                           confounders: pd.DataFrame = None) -> Dict:
        """
        Test if strategy signals causally precede profitable outcomes.
        Returns causal validity score 0-1.
        """
        # Granger: do signals Granger-cause returns?
        granger = self._granger.test(signals, returns, name=strategy_name)

        # Treatment effect: what's the ATE of signal=1 vs signal=0 on returns?
        if confounders is not None and len(confounders.columns) > 0:
            data = confounders.copy()
            data["signal"]  = signals
            data["returns"] = returns
            ps_result = self._ps.estimate_treatment_effect(
                data, "signal", "returns",
                covariate_cols=list(confounders.columns)[:5],
                threshold=0.0,
            )
        else:
            ps_result = {"ate": signals.corr(returns), "p_value": 0.5}

        # Combined causal score
        granger_score = float(granger.get("f_stat", 0)) / 10.0
        ps_significant = ps_result.get("is_significant", False) or \
                         ps_result.get("p_value", 1.0) < 0.1
        ate_positive   = ps_result.get("ate", 0) > 0

        causal_score = (
            0.4 * min(granger_score, 1.0) +
            0.3 * float(granger.get("is_causal", False)) +
            0.2 * float(ps_significant) +
            0.1 * float(ate_positive)
        )

        result = {
            "strategy":     strategy_name,
            "causal_score": float(causal_score),
            "is_causal":    causal_score > 0.3,
            "granger":      granger,
            "treatment_effect": ps_result,
            "recommendation": (
                "Use with full weight — strong causal signal" if causal_score > 0.6 else
                "Use with reduced weight — moderate causal evidence" if causal_score > 0.3 else
                "Use with caution — signal may be spurious"
            ),
        }
        self._results[strategy_name] = result
        return result

    def get_all_results(self) -> Dict[str, Dict]:
        return dict(self._results)

    def get_strategy_weight_adjustment(self, strategy_name: str) -> float:
        """Returns multiplier for strategy weight based on causal validity."""
        result = self._results.get(strategy_name, {})
        score  = result.get("causal_score", 0.5)
        # Scale: 0 causal score → 0.2x weight, 1.0 → 1.5x weight
        return float(np.clip(0.2 + score * 1.3, 0.2, 1.5))


# ── Module-level singletons ───────────────────────────────────────────────────

_ranker_instance:    Optional[CausalFeatureRanker]    = None
_validator_instance: Optional[CausalSignalValidator]  = None
_cf_instance:        Optional[CounterfactualTradeAnalyzer] = None
_lock = threading.Lock()


def get_causal_feature_ranker() -> CausalFeatureRanker:
    global _ranker_instance
    with _lock:
        if _ranker_instance is None:
            _ranker_instance = CausalFeatureRanker()
    return _ranker_instance


def get_signal_validator() -> CausalSignalValidator:
    global _validator_instance
    with _lock:
        if _validator_instance is None:
            _validator_instance = CausalSignalValidator()
    return _validator_instance


def get_counterfactual_analyzer() -> CounterfactualTradeAnalyzer:
    global _cf_instance
    with _lock:
        if _cf_instance is None:
            _cf_instance = CounterfactualTradeAnalyzer()
    return _cf_instance
