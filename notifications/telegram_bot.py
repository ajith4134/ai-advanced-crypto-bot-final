"""
Telegram Bot — sends real-time alerts to a configured Telegram chat.

Alert types:
  1. Trade opened (entry price, direction, strategy, confidence, leverage)
  2. Trade closed (P&L, reason, total capital)
  3. Daily summary (P&L, win rate, best/worst trade, open positions)
  4. Kill switch activated (daily loss limit hit)
  5. AI leverage upgrade (new max leverage unlocked)
  6. Model retrain complete (accuracy metrics)
  7. Emergency stop triggered
  8. System start / stop

Uses python-telegram-bot in async mode with a thread-safe queue.
Messages are batched to avoid rate limits (30 messages/second for bots).
"""

import threading
import queue
import time
import json
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any

from core.logger import get_logger
from core import config_manager as cfg
from core.event_bus import subscribe, Events

log = get_logger("telegram_bot")

try:
    import requests as req_lib
    _REQUESTS = True
except ImportError:
    _REQUESTS = False
    log.warning("requests not installed — Telegram alerts disabled")


class TelegramMessage:
    def __init__(self, text: str, parse_mode: str = "HTML", priority: int = 5):
        self.text       = text
        self.parse_mode = parse_mode
        self.priority   = priority   # 1=highest, 10=lowest
        self.created_at = datetime.now(timezone.utc)


class TelegramBot:
    """
    Thread-safe Telegram alert sender.
    Subscribes to EventBus events and formats messages for each event type.
    """

    def __init__(self):
        self._token    = cfg.cred("telegram.bot_token", "") or cfg.get("telegram.bot_token", "")
        self._chat_id  = cfg.cred("telegram.chat_id",   "") or cfg.get("telegram.chat_id",   "")
        self._enabled  = bool(self._token and self._chat_id)
        self._queue:   queue.PriorityQueue = queue.PriorityQueue(maxsize=500)
        self._running  = False
        self._thread:  Optional[threading.Thread] = None
        self._base_url = f"https://api.telegram.org/bot{self._token}"
        self._lock     = threading.Lock()

        # Rate limiting
        self._min_interval = 1.0 / 20     # 20 msg/s max
        self._last_sent    = 0.0

        # Daily summary
        self._daily_trades: List[Dict] = []
        self._summary_hour = cfg.get("telegram.daily_summary_hour", 23)

        # Alert toggles
        self._alert_trade_open  = cfg.get("telegram.alert_trade_open", True)
        self._alert_trade_close = cfg.get("telegram.alert_trade_close", True)
        self._alert_kill_switch = cfg.get("telegram.alert_kill_switch", True)
        self._alert_leverage    = cfg.get("telegram.alert_leverage_upgrade", True)
        self._alert_retrain     = cfg.get("telegram.alert_model_retrain", True)
        self._alert_daily       = cfg.get("telegram.alert_daily_summary", True)

        if not self._enabled:
            log.info("Telegram bot disabled (no token/chat_id configured)")

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        if not self._enabled:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._send_loop, daemon=True, name="telegram_bot")
        self._thread.start()

        # Subscribe to events
        subscribe(Events.TRADE_OPENED,      self._on_trade_opened)
        subscribe(Events.TRADE_CLOSED,      self._on_trade_closed)
        subscribe(Events.KILL_SWITCH,       self._on_kill_switch)
        subscribe(Events.LEVERAGE_UPGRADED, self._on_leverage_upgraded)
        subscribe(Events.MODEL_RETRAINED,   self._on_model_retrained)
        subscribe(Events.SYSTEM_READY,      self._on_system_ready)
        # Previously dead — these were published but had no consumer:
        subscribe(Events.SIGNAL_GENERATED,  self._on_signal_generated)
        subscribe(Events.CONCEPT_DRIFT,     self._on_concept_drift)
        subscribe(Events.BOT_STARTED,       self._on_bot_started)
        subscribe(Events.BOT_STOPPED,       self._on_bot_stopped)

        # Daily summary thread
        summary_thread = threading.Thread(
            target=self._daily_summary_loop, daemon=True, name="telegram_daily")
        summary_thread.start()

        self.send_message("🤖 <b>Bot Started</b>\nCrypto trading bot is online and ready.", priority=3)
        log.info("Telegram bot started")

    def stop(self) -> None:
        if not self._enabled:
            return
        self.send_message("⚠️ <b>Bot Stopping</b>\nTrading bot has been stopped.", priority=2)
        time.sleep(2)
        self._running = False

    # ── Public send API ────────────────────────────────────────────────────────

    def send_message(self, text: str, parse_mode: str = "HTML", priority: int = 5) -> None:
        if not self._enabled:
            return
        msg = TelegramMessage(text, parse_mode, priority)
        try:
            self._queue.put_nowait((priority, time.time(), msg))
        except queue.Full:
            log.debug("Telegram queue full — message dropped")

    def send_trade_open(self, trade_data: Dict) -> None:
        if not self._alert_trade_open:
            return
        d = trade_data
        direction = "🟢 LONG" if d.get("direction") == 1 else "🔴 SHORT"
        mode_tag  = "📊 PAPER" if d.get("mode") == "paper" else "💰 LIVE"
        text = (
            f"{mode_tag} <b>Trade Opened</b>\n"
            f"Symbol: <code>{d.get('symbol')}</code> {direction}\n"
            f"Entry: <code>{d.get('entry_price', 0):.4f}</code>\n"
            f"Qty: <code>{d.get('quantity', 0)}</code> | Lev: <code>{d.get('leverage', 1)}x</code>\n"
            f"Capital: <code>${d.get('capital', 0):.2f}</code>\n"
            f"SL: <code>{d.get('stop_loss', 0):.4f}</code> | TP: <code>{d.get('take_profit', 0):.4f}</code>\n"
            f"Strategy: <code>{d.get('strategy', 'N/A')}</code>\n"
            f"Confidence: <code>{d.get('confidence', 0):.1f}%</code>\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=4)

    def send_trade_close(self, trade_data: Dict) -> None:
        if not self._alert_trade_close:
            return
        d = trade_data
        pnl_usdt = d.get("pnl_usdt", 0)
        pnl_pct  = d.get("pnl_pct", 0)
        emoji    = "✅" if pnl_usdt >= 0 else "❌"
        direction = "LONG" if d.get("direction") == 1 else "SHORT"
        mode_tag  = "📊 PAPER" if d.get("mode") == "paper" else "💰 LIVE"
        text = (
            f"{mode_tag} {emoji} <b>Trade Closed</b>\n"
            f"Symbol: <code>{d.get('symbol')}</code> {direction}\n"
            f"Entry: <code>{d.get('entry_price', 0):.4f}</code> → "
            f"Exit: <code>{d.get('exit_price', 0):.4f}</code>\n"
            f"P&L: <code>${pnl_usdt:+.2f}</code> (<code>{pnl_pct:+.2f}%</code>)\n"
            f"Reason: <code>{d.get('reason', 'N/A')}</code>\n"
            f"Strategy: <code>{d.get('strategy', 'N/A')}</code>\n"
            f"MFE: <code>{d.get('mfe_ratio', 0):.2f}</code> | "
            f"MAE: <code>{d.get('mae_ratio', 0):.2f}</code>\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=4)

        # Track for daily summary
        with self._lock:
            self._daily_trades.append({
                "symbol":   d.get("symbol"),
                "pnl_usdt": pnl_usdt,
                "pnl_pct":  pnl_pct,
                "won":      pnl_usdt > 0,
            })

    def send_kill_switch(self, data: Dict) -> None:
        text = (
            f"🚨 <b>KILL SWITCH ACTIVATED</b>\n"
            f"Daily loss limit reached!\n"
            f"Daily P&L: <code>${data.get('daily_pnl', 0):.2f}</code>\n"
            f"Loss %: <code>{data.get('loss_pct', 0):.2f}%</code>\n"
            f"All trading halted until tomorrow.\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=1)

    def send_leverage_upgrade(self, data: Dict) -> None:
        if not self._alert_leverage:
            return
        text = (
            f"🚀 <b>AI Leverage Unlocked!</b>\n"
            f"New max leverage: <code>{data.get('new_max', 25)}x</code>\n"
            f"Win rate: <code>{data.get('win_rate', 0):.1%}</code>\n"
            f"AI has proven accuracy and earned higher leverage!\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=3)

    def send_model_retrain(self, data: Dict) -> None:
        if not self._alert_retrain:
            return
        text = (
            f"🧠 <b>Models Retrained</b>\n"
            f"Symbols: <code>{data.get('symbols_count', 0)}</code>\n"
            f"Records used: <code>{data.get('records', 0)}</code>\n"
            f"Accuracy: <code>{data.get('accuracy', 0):.1%}</code>\n"
            f"Duration: <code>{data.get('duration_s', 0):.0f}s</code>\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=5)

    def send_daily_summary(self, stats: Dict) -> None:
        if not self._alert_daily:
            return
        pnl   = stats.get("daily_pnl", 0)
        pnl_p = stats.get("daily_pnl_pct", 0)
        emoji = "🟢" if pnl >= 0 else "🔴"

        with self._lock:
            today_trades = list(self._daily_trades)
            self._daily_trades.clear()

        if today_trades:
            wins  = sum(1 for t in today_trades if t["won"])
            total = len(today_trades)
            wr    = wins / total * 100 if total > 0 else 0
            best  = max(today_trades, key=lambda t: t["pnl_usdt"])
            worst = min(today_trades, key=lambda t: t["pnl_usdt"])
            trades_line = (
                f"Trades: <code>{total}</code> | WR: <code>{wr:.1f}%</code>\n"
                f"Best: <code>{best['symbol']} ${best['pnl_usdt']:+.2f}</code>\n"
                f"Worst: <code>{worst['symbol']} ${worst['pnl_usdt']:+.2f}</code>\n"
            )
        else:
            trades_line = "No trades today.\n"

        text = (
            f"{emoji} <b>Daily Summary</b>\n"
            f"Date: <code>{datetime.now(timezone.utc).strftime('%Y-%m-%d')}</code>\n"
            f"P&L: <code>${pnl:+.2f}</code> (<code>{pnl_p:+.2f}%</code>)\n"
            f"Capital: <code>${stats.get('capital', 0):.2f}</code>\n"
            + trades_line +
            f"Open positions: <code>{stats.get('open_positions', 0)}</code>\n"
            f"<i>Generated at {datetime.now(timezone.utc).strftime('%H:%M UTC')}</i>"
        )
        self.send_message(text, priority=3)

    def send_emergency_stop(self, reason: str = "") -> None:
        text = (
            f"🆘 <b>EMERGENCY STOP</b>\n"
            f"Reason: <code>{reason or 'Manual trigger'}</code>\n"
            f"All positions are being closed!\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>"
        )
        self.send_message(text, priority=1)

    def send_error(self, error: str, context: str = "") -> None:
        text = (
            f"⚠️ <b>System Error</b>\n"
            f"Context: <code>{context}</code>\n"
            f"Error: <code>{error[:200]}</code>\n"
            f"<i>{datetime.now(timezone.utc).strftime('%H:%M UTC')}</i>"
        )
        self.send_message(text, priority=3)

    # ── Event handlers ─────────────────────────────────────────────────────────

    def _on_trade_opened(self, data: Dict) -> None:
        self.send_trade_open(data)

    def _on_trade_closed(self, data: Dict) -> None:
        self.send_trade_close(data)

    def _on_kill_switch(self, data: Dict) -> None:
        self.send_kill_switch(data)

    def _on_leverage_upgraded(self, data: Dict) -> None:
        self.send_leverage_upgrade(data)

    def _on_model_retrained(self, data: Dict) -> None:
        self.send_model_retrain(data)

    def _on_system_ready(self, data: Dict) -> None:
        mode = data.get("mode", "unknown")
        cap  = data.get("capital", 0)
        emoji = "📊" if mode == "paper" else "💰"
        self.send_message(
            f"{emoji} <b>System Ready ({mode.upper()})</b>\n"
            f"Capital: <code>${cap:.2f}</code> USDT\n"
            f"<i>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</i>",
            priority=3,
        )

    def _on_signal_generated(self, data: Dict) -> None:
        """Forward critical signal events (e.g. liquidation cascades) to chat."""
        if not data:
            return
        sig_type = str(data.get("type", "signal"))
        msg = str(data.get("message") or data.get("symbol") or sig_type)
        score = data.get("score")
        score_str = f" score={float(score):.2f}" if score is not None else ""
        self.send_message(f"⚡ <b>{sig_type.replace('_', ' ').title()}</b>\n{msg}{score_str}",
                          priority=3)

    def _on_concept_drift(self, data: Dict) -> None:
        """Notify when ConceptDriftMonitor flags distribution shift."""
        if not data:
            return
        detector = str(data.get("detector", "drift"))
        feature  = str(data.get("feature", "?"))
        magnitude = data.get("magnitude")
        mag_str = f" Δ={float(magnitude):.3f}" if magnitude is not None else ""
        self.send_message(
            f"🌀 <b>Concept Drift Detected</b>\n"
            f"Detector: <code>{detector}</code> on <code>{feature}</code>{mag_str}\n"
            f"Models will retrain at the next cycle.",
            priority=2,
        )

    def _on_bot_started(self, data: Dict) -> None:
        mode = str(data.get("mode", "?"))
        cap = float(data.get("capital", 0) or 0)
        self.send_message(f"▶️ <b>Trader started</b> ({mode})  capital=${cap:.2f}",
                          priority=3)

    def _on_bot_stopped(self, data: Dict) -> None:
        mode = str(data.get("mode", "?"))
        self.send_message(f"⏹️ <b>Trader stopped</b> ({mode})", priority=3)

    # ── Send loop ──────────────────────────────────────────────────────────────

    def _send_loop(self) -> None:
        while self._running or not self._queue.empty():
            try:
                _, _, msg = self._queue.get(timeout=1)
                self._send_telegram(msg.text, msg.parse_mode)
                # Rate limiting
                now = time.time()
                elapsed = now - self._last_sent
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
                self._last_sent = time.time()
                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                log.error(f"Telegram send loop error: {e}")
                time.sleep(1)

    def _send_telegram(self, text: str, parse_mode: str = "HTML") -> bool:
        if not _REQUESTS:
            return False
        try:
            url = f"{self._base_url}/sendMessage"
            payload = {
                "chat_id":    self._chat_id,
                "text":       text[:4096],
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            }
            resp = req_lib.post(url, json=payload, timeout=10)
            if resp.status_code == 429:
                # Rate limited — wait and retry
                retry_after = int(resp.json().get("parameters", {}).get("retry_after", 5))
                log.debug(f"Telegram rate limited, waiting {retry_after}s")
                time.sleep(retry_after)
                resp = req_lib.post(url, json=payload, timeout=10)

            if resp.status_code == 200:
                return True
            else:
                log.warning(f"Telegram send failed: {resp.status_code} {resp.text[:200]}")
                return False
        except Exception as e:
            log.debug(f"Telegram send error: {e}")
            return False

    # ── Daily summary loop ─────────────────────────────────────────────────────

    def _daily_summary_loop(self) -> None:
        last_summary_date = None
        while self._running:
            now = datetime.now(timezone.utc)
            if (now.hour == self._summary_hour and
                    last_summary_date != now.date()):
                try:
                    from database.db_manager import get_trade_stats, get_daily_performance
                    stats = get_trade_stats()
                    daily = get_daily_performance(now.date().isoformat())
                    self.send_daily_summary({
                        "daily_pnl":     daily.get("pnl_usdt", 0),
                        "daily_pnl_pct": daily.get("pnl_pct", 0),
                        "capital":       stats.get("current_capital", 0),
                        "open_positions": 0,
                    })
                    last_summary_date = now.date()
                except Exception as e:
                    log.error(f"Daily summary error: {e}")
            time.sleep(60)


# Module-level singleton
_telegram_instance: Optional[TelegramBot] = None
_telegram_lock = threading.Lock()


def get_telegram_bot() -> TelegramBot:
    global _telegram_instance
    with _telegram_lock:
        if _telegram_instance is None:
            _telegram_instance = TelegramBot()
    return _telegram_instance
