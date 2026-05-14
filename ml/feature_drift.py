"""
Feature Importance Drift Detector

Tracks the top-10 feature importance rankings (by mean absolute SHAP value)
after each batch training run. Compares the current ranking to the previous
snapshot and flags drift when a feature that was in the top-5 drops out of
the top-15.

The drift flag is:
  1. Stored in storage/feature_importance_history.json
  2. Fed to ConceptDriftMonitor as an additional drift signal
  3. Displayed on the Intelligence dashboard (tab-intel)

Drift is NOT an alarm — it is an early-warning that market structure may be
shifting BEFORE win rate drops. The bot should not halt; it should trigger a
retrain priority increase.
"""
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from core.logger import get_logger

log = get_logger("ml.feature_drift")

_HISTORY_PATH  = Path("storage/feature_importance_history.json")
_TOP_N_TRACK   = 10    # record top-N features per snapshot
_DRIFT_TOP_K   = 5     # if a top-K feature drops below rank...
_DRIFT_RANK    = 15    # ...this rank, flag drift
_lock          = threading.Lock()


def _load_history() -> List[Dict]:
    try:
        if _HISTORY_PATH.exists():
            return json.loads(_HISTORY_PATH.read_text())
    except Exception:
        pass
    return []


def _save_history(history: List[Dict]) -> None:
    try:
        _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Keep last 100 snapshots only
        _HISTORY_PATH.write_text(json.dumps(history[-100:], indent=2))
    except Exception as e:
        log.debug(f"[FeatureDrift] save error: {e}")


def record_feature_importance(feature_imp: Dict) -> Optional[Dict]:
    """
    Record a feature importance snapshot and check for drift vs. previous.

    feature_imp: dict of {feature_name: importance_score} from tree ensemble.
    Returns a drift report dict if drift detected, else None.
    """
    if not feature_imp:
        return None

    with _lock:
        history = _load_history()

        # Sort features by importance descending, take top-N
        ranked = sorted(feature_imp.items(), key=lambda x: -abs(float(x[1])))
        top_names = [name for name, _ in ranked[:_TOP_N_TRACK]]

        snapshot = {
            "ts":        time.time(),
            "top_names": top_names,
            "scores":    {k: float(v) for k, v in ranked[:_TOP_N_TRACK]},
        }

        drift_report = None

        # Compare to previous snapshot
        if history:
            prev = history[-1]
            prev_top = prev.get("top_names", [])
            prev_top_k = set(prev_top[:_DRIFT_TOP_K])

            # Find features that were in top-K before but fell out of top-DRIFT_RANK now
            dropped = []
            for feat in prev_top_k:
                current_rank = (top_names.index(feat) + 1
                                if feat in top_names else _TOP_N_TRACK + 1)
                if current_rank > _DRIFT_RANK:
                    dropped.append((feat, current_rank))

            if dropped:
                drift_report = {
                    "type":    "feature_importance_drift",
                    "dropped": dropped,
                    "prev_top5": list(prev_top_k),
                    "curr_top10": top_names,
                    "ts": snapshot["ts"],
                }
                snapshot["drift_detected"] = True
                log.warning(
                    f"[FeatureDrift] DRIFT DETECTED — features dropped from top-{_DRIFT_TOP_K}: "
                    f"{[f'{n} (now rank {r})' for n, r in dropped]}"
                )
                # Feed into ConceptDrift monitor as additional signal
                try:
                    from ml.concept_drift import get_drift_monitor
                    dm = get_drift_monitor()
                    if hasattr(dm, "record_feature_drift"):
                        dm.record_feature_drift(drift_report)
                except Exception:
                    pass
            else:
                snapshot["drift_detected"] = False

        history.append(snapshot)
        _save_history(history)
        return drift_report


def get_latest_drift_status() -> Dict:
    """
    Returns the most recent feature importance snapshot and drift status.
    Used by the dashboard.
    """
    with _lock:
        history = _load_history()
    if not history:
        return {"status": "no_data", "top_names": [], "drift_detected": False}
    latest = history[-1]
    return {
        "status":         "drift" if latest.get("drift_detected") else "stable",
        "top_names":      latest.get("top_names", []),
        "drift_detected": latest.get("drift_detected", False),
        "snapshot_count": len(history),
        "last_ts":        latest.get("ts", 0),
    }
