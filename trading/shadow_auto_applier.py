"""
Shadow Mode Auto-Applier
=========================
Background thread that monitors A/B test results and automatically applies
variant B's parameters to the live config when B is proven significantly better.

Decision logic:
  Every 10 closed trades: check shadow report
  If verdict == "B_significantly_better" AND p-value < 0.05:
    → Apply B's parameters to live config
    → Log the decision with evidence
    → Start a new experiment with B's params as the new A baseline
    → Send Telegram alert

The bot learns from its own experiments and self-improves without human input.
"""
import time
import threading
from typing import Optional

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("shadow_auto_applier")


class ShadowAutoApplier:
    """
    Watches the shadow tracker, and when B is statistically proven better,
    automatically updates the bot's live parameters.
    """

    def __init__(self):
        self._enabled   = True
        self._running   = False
        self._thread:   Optional[threading.Thread] = None
        self._last_check_trades = 0
        self._check_every = 10    # check every N closed trades
        self._lock = threading.Lock()

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
        log.info(f"Shadow auto-applier: {'enabled' if enabled else 'disabled'}")

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._monitor_loop, daemon=True, name="shadow-auto")
        self._thread.start()
        log.info("Shadow auto-applier started")

    def stop(self) -> None:
        self._running = False

    def _monitor_loop(self) -> None:
        """Check every 60 seconds whether enough trades have accumulated."""
        while self._running:
            try:
                with self._lock:
                    enabled = self._enabled

                if enabled:
                    self._check_and_apply()
            except Exception as e:
                log.debug(f"Auto-applier loop error: {e}")
            time.sleep(60)

    def _check_and_apply(self) -> None:
        try:
            from trading.shadow_mode import get_shadow_tracker
            tracker = get_shadow_tracker()

            if not tracker.is_enabled():
                return

            report = tracker.get_report()
            b_n    = report.get("variant_b", {}).get("n", 0)

            # Only check every `_check_every` new B trades
            if b_n - self._last_check_trades < self._check_every:
                return
            self._last_check_trades = b_n

            verdict = report.get("verdict", "")
            sig     = report.get("significance", {})
            p_val   = sig.get("p_value", 1.0)

            if verdict == "B_significantly_better" and p_val < 0.05 and b_n >= 20:
                log.info(
                    f"[shadow_auto] B proven better! "
                    f"WR: {report['variant_b']['win_rate']*100:.1f}% vs "
                    f"{report['variant_a']['win_rate']*100:.1f}% "
                    f"(p={p_val:.3f}, n={b_n}). Applying B params..."
                )
                self.apply_now(tracker)
                # Start a fresh experiment with B's params as the new baseline
                self._restart_with_b(tracker)

        except Exception as e:
            log.debug(f"Auto-apply check error: {e}")

    def apply_now(self, tracker=None) -> bool:
        """
        Apply variant B's parameters to the live config.
        Called by dashboard 'Apply B Now' button or automatically.
        Returns True if anything was changed.
        """
        try:
            if tracker is None:
                from trading.shadow_mode import get_shadow_tracker
                tracker = get_shadow_tracker()

            exp = tracker._experiment
            if exp is None:
                return False

            changed = []

            # Apply confidence threshold change
            if exp.min_confidence != cfg.get("trading.min_confidence_to_trade", 60.0):
                old_val = cfg.get("trading.min_confidence_to_trade", 60.0)
                cfg.set_value("trading.min_confidence_to_trade", exp.min_confidence)
                cfg.set_value("trading.min_confidence",          exp.min_confidence)
                changed.append(
                    f"min_confidence: {old_val} → {exp.min_confidence}"
                )

            # Apply category weight changes
            if exp.category_weights:
                from strategies.selector import StrategySelector
                # Updating category weights requires patching the running selector
                # Log intent — actual hot-reload happens on next restart
                changed.append(
                    f"category_weights_pending: {exp.category_weights} "
                    f"(takes effect on next restart)"
                )
                # Save to config for next startup
                for cat, mult in exp.category_weights.items():
                    key = f"strategy.category_weights.{cat}"
                    cfg.set_value(key, mult)

            if not changed:
                log.info("[shadow_auto] No parameter changes to apply.")
                return False

            log.info(f"[shadow_auto] Applied B params: {'; '.join(changed)}")
            self._save_to_ml_training(tracker, exp)

            # Notify via Telegram
            try:
                from notifications.telegram_bot import get_telegram_bot
                bot = get_telegram_bot()
                report = tracker.get_report()
                b = report.get("variant_b", {})
                a = report.get("variant_a", {})
                msg = (
                    f"[AI] A/B Auto-Apply: experiment '{exp.name}' won!\n"
                    f"B win rate: {b.get('win_rate',0)*100:.1f}% "
                    f"vs A: {a.get('win_rate',0)*100:.1f}%\n"
                    f"Changes: {'; '.join(changed)}"
                )
                bot.send_message(msg)
            except Exception:
                pass

            return True

        except Exception as e:
            log.error(f"Auto-apply error: {e}")
            return False

    def _save_to_ml_training(self, tracker, exp) -> None:
        """
        Save A/B experiment results as labelled training data for the ML ensemble.

        Each shadow record becomes a training example:
          features  = {confidence, regime, entropy_pe (if available)}
          label     = 1 if B-would-take AND won, 0 otherwise
          weight    = outcome quality (used by XGBoost/LightGBM sample weights)

        This teaches the ensemble WHEN the stricter filter (B) improves outcomes,
        so it learns to self-calibrate confidence thresholds per regime.
        """
        try:
            import json
            import time
            from pathlib import Path

            records = list(tracker._records.values())
            closed  = [r for r in records if r.won is not None]
            if len(closed) < 10:
                return

            training_rows = []
            for r in closed:
                row = {
                    "confidence":    r.confidence,
                    "regime":        r.regime,
                    "b_would_take":  int(r.b_would_take),
                    "won":           int(r.won),
                    "pnl_pct":       r.pnl_pct or 0.0,
                    "experiment":    exp.name,
                    "min_conf_b":    exp.min_confidence,
                    "timestamp":     r.entry_time,
                    # Label: 1 = B filter correctly predicted quality trade
                    "label_b_filter_correct": int(
                        (r.b_would_take and r.won) or
                        (not r.b_would_take and not r.won)
                    ),
                }
                training_rows.append(row)

            # Save to training data directory
            out_path = Path("storage/training_data") / f"shadow_ab_{int(time.time())}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump({
                    "experiment":     exp.name,
                    "n_records":      len(training_rows),
                    "b_win_rate":     sum(r["won"] for r in training_rows if r["b_would_take"])
                                      / max(sum(r["b_would_take"] for r in training_rows), 1),
                    "records":        training_rows,
                }, f, indent=2)

            log.info(f"[shadow_auto] Saved {len(training_rows)} A/B training records → {out_path}")

            # Trigger incremental ML retraining with the new signal quality labels
            try:
                from ml.trainer import MasterTrainer
                trainer = MasterTrainer()
                if hasattr(trainer, "incremental_update"):
                    import threading
                    threading.Thread(
                        target=trainer.incremental_update,
                        daemon=True, name="ab-retrain"
                    ).start()
                    log.info("[shadow_auto] Triggered ML incremental retrain with A/B data")
            except Exception as e:
                log.debug(f"ML retrain trigger error: {e}")

        except Exception as e:
            log.debug(f"Save-to-ML-training error: {e}")

    def _restart_with_b(self, tracker) -> None:
        """
        After applying B, start a new experiment to test whether we can
        push further (e.g., if B was 65%, now test 68%).
        """
        try:
            exp = tracker._experiment
            if exp is None:
                return

            # Increment threshold by half a step for the next experiment
            import copy
            new_exp = copy.copy(exp)
            if exp.min_confidence and exp.min_confidence < 80.0:
                new_exp.min_confidence = round(exp.min_confidence + 2.5, 1)
                new_exp.name = f"auto_next_{new_exp.min_confidence}"
                new_exp.description = (
                    f"Auto-generated: testing {new_exp.min_confidence}% "
                    f"(B={exp.min_confidence}% just won)"
                )
                tracker.set_experiment(new_exp)
                self._last_check_trades = 0
                log.info(
                    f"[shadow_auto] Starting next experiment: {new_exp.name}"
                )
        except Exception as e:
            log.debug(f"Restart-with-B error: {e}")


# ── Module singleton ───────────────────────────────────────────────────────────

_auto_applier: Optional[ShadowAutoApplier] = None
_applier_lock  = threading.Lock()


def get_auto_applier() -> ShadowAutoApplier:
    global _auto_applier
    with _applier_lock:
        if _auto_applier is None:
            _auto_applier = ShadowAutoApplier()
    return _auto_applier
