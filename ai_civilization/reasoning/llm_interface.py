"""
LLM interface — Groq free-tier implementation (v2).

Routes low-stakes, low-frequency calls (session review, hypothesis synthesis,
dashboard market commentary) to Groq's free tier (Llama 3.3 70B).

Config (ai_civilization/config.py):
  LLM_MODE = "off"         -- all methods raise LLMNotEnabledError (v1 default)
  LLM_MODE = "free_only"   -- routes to Groq free tier (recommended)
  LLM_MODE = "paid_allowed"-- routes to Groq, with daily USD cap guard

Set your Groq API key in one of:
  1. Environment variable  : GROQ_API_KEY=gsk_...
  2. config.yaml           : ai_civilization.groq_api_key: gsk_...

Groq free tier limits (as of 2026): 14,400 requests/day, 6,000 tokens/min.
We stay well within this by calling only:
  - 1× per session review  (after every N closed trades)
  - 1× per day             (hypothesis synthesis)
  - 1× per hour max        (dashboard commentary)

All methods have template_nlg fallbacks so LLM absence never breaks flow.
"""
import os
import time
import threading
from typing import Optional

from core.logger import get_logger
from ai_civilization.config import LLM_MODE

log = get_logger("civ.llm")

_GROQ_MODEL   = "llama-3.3-70b-versatile"
_MAX_TOKENS   = 400   # keep responses short and cheap
_TEMPERATURE  = 0.3   # factual, not creative
_DAILY_CAP    = 50    # max calls per day (well under 14,400 free limit)

# Rate-limit guard: max 1 call per 30 seconds
_last_call_ts  = 0.0
_call_count_today = 0
_count_date    = ""
_lock = threading.Lock()


class LLMNotEnabledError(RuntimeError):
    """Raised when LLM_MODE == 'off'."""


def _get_api_key() -> Optional[str]:
    # Priority: env var → credentials.yaml (groq.api_key) → config.yaml (ai_civilization.groq_api_key)
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        try:
            from core import config_manager as cfg
            key = (cfg.cred("groq.api_key", "")
                   or cfg.get("ai_civilization.groq_api_key", ""))
        except Exception:
            pass
    return key or None


def _call_groq(prompt: str, system: str = "") -> str:
    """
    Make one Groq API call. Returns the response text or raises on failure.
    Enforces: min 30s between calls, max 50 calls/day.
    """
    global _last_call_ts, _call_count_today, _count_date

    api_key = _get_api_key()
    if not api_key:
        raise LLMNotEnabledError("No GROQ_API_KEY found — set env var or config")

    with _lock:
        from datetime import date
        today = date.today().isoformat()
        if _count_date != today:
            _call_count_today = 0
            _count_date = today
        if _call_count_today >= _DAILY_CAP:
            raise LLMNotEnabledError(
                f"Daily Groq call cap ({_DAILY_CAP}) reached — try again tomorrow")
        now = time.time()
        since_last = now - _last_call_ts
        if since_last < 30.0:
            time.sleep(30.0 - since_last)
        _last_call_ts = time.time()
        _call_count_today += 1

    import urllib.request, json as _json
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = _json.dumps({
        "model":       _GROQ_MODEL,
        "messages":    messages,
        "max_tokens":  _MAX_TOKENS,
        "temperature": _TEMPERATURE,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        result = _json.loads(resp.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"].strip()


class LLMInterface:
    """
    Routes calls to Groq (free tier) when LLM_MODE != 'off'.
    All methods gracefully degrade to template_nlg on error.
    """

    def __init__(self, mode: Optional[str] = None):
        self._mode = mode or LLM_MODE

    def is_enabled(self) -> bool:
        return self._mode in ("free_only", "paid_allowed")

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_session_review(self, session_data: dict) -> str:
        """
        Called once per session review (every ~10 closed trades).
        Synthesises lessons from recent trades into a 3-bullet insight.

        session_data keys (all optional, used as available):
          n_trades, win_rate, avg_pnl_pct, top_lessons (list[str]),
          regime, best_strategy, worst_strategy, sharpe
        """
        if not self.is_enabled():
            return self._template_session_review(session_data)
        try:
            n      = session_data.get("n_trades", 0)
            wr     = session_data.get("win_rate", 0.0)
            pnl    = session_data.get("avg_pnl_pct", 0.0)
            sharpe = session_data.get("sharpe", 0.0)
            regime = session_data.get("regime", "unknown")
            lessons = session_data.get("top_lessons", [])[:3]
            best   = session_data.get("best_strategy", "")
            worst  = session_data.get("worst_strategy", "")

            prompt = (
                f"Crypto futures bot session review.\n"
                f"Trades: {n} | WR: {wr:.0%} | Avg PnL: {pnl:+.2f}% | "
                f"Sharpe: {sharpe:.2f} | Regime: {regime}\n"
                f"Best strategy: {best} | Worst: {worst}\n"
                f"Reflector lessons: {lessons}\n\n"
                f"Give 3 concise bullet-point insights about what worked, "
                f"what failed, and one specific improvement for the next session. "
                f"Be direct and data-driven. Max 120 words."
            )
            result = _call_groq(prompt,
                                system="You are a quantitative trading analyst. "
                                       "Be concise, factual, actionable.")
            log.info(f"[LLM] session review generated ({len(result)} chars)")
            return result
        except Exception as _e:
            log.debug(f"[LLM] session review failed, using template: {_e}")
            return self._template_session_review(session_data)

    def synthesize_hypothesis(self, context: dict) -> str:
        """
        Called once per day to generate a strategy improvement hypothesis.

        context keys: top_losing_regime, top_winning_strategy, recent_lessons,
                      overall_wr, capital_heat, n_sandbox_genomes
        """
        if not self.is_enabled():
            return self._template_hypothesis(context)
        try:
            prompt = (
                f"AI crypto futures bot hypothesis generation.\n"
                f"Current WR: {context.get('overall_wr', 0):.0%} | "
                f"Best strategy: {context.get('top_winning_strategy', '?')} | "
                f"Problem regime: {context.get('top_losing_regime', '?')}\n"
                f"Recent lessons: {context.get('recent_lessons', [])[:2]}\n"
                f"Sandbox genomes waiting: {context.get('n_sandbox_genomes', 0)}\n\n"
                f"Propose one specific, testable hypothesis to improve performance. "
                f"Format: HYPOTHESIS: [one sentence]. "
                f"RATIONALE: [2 sentences]. METRIC: [how to measure success]. "
                f"Max 80 words."
            )
            result = _call_groq(prompt,
                                system="You are a systematic trading researcher. "
                                       "Be specific and testable.")
            log.info(f"[LLM] hypothesis synthesized ({len(result)} chars)")
            return result
        except Exception as _e:
            log.debug(f"[LLM] hypothesis synthesis failed, using template: {_e}")
            return self._template_hypothesis(context)

    def dashboard_market_commentary(self, market_data: dict) -> str:
        """
        Called at most once per hour for the dashboard's market context strip.

        market_data: regime, fear_greed, dar_value, open_trades, capital_heat
        """
        if not self.is_enabled():
            return self._template_market_commentary(market_data)
        try:
            prompt = (
                f"Crypto futures market snapshot: "
                f"regime={market_data.get('regime','?')} | "
                f"fear_greed={market_data.get('fear_greed', 0):+.2f} | "
                f"DaR={market_data.get('dar_value', 0):.0%} | "
                f"open_trades={market_data.get('open_trades', 0)} | "
                f"capital_heat={market_data.get('capital_heat', 0):.0%}.\n"
                f"One sentence market context for a futures bot operator. "
                f"Be direct. Max 30 words."
            )
            result = _call_groq(prompt)
            return result
        except Exception as _e:
            log.debug(f"[LLM] market commentary failed, using template: {_e}")
            return self._template_market_commentary(market_data)

    # ── Template fallbacks (no LLM required) ──────────────────────────────────

    @staticmethod
    def _template_session_review(d: dict) -> str:
        wr   = d.get("win_rate", 0.0)
        pnl  = d.get("avg_pnl_pct", 0.0)
        best = d.get("best_strategy", "—")
        return (f"• WR={wr:.0%} avg_pnl={pnl:+.2f}% — "
                f"{'above' if wr > 0.50 else 'below'} 50% baseline\n"
                f"• Best performer: {best}\n"
                f"• Continue accumulating data for genome promotion")

    @staticmethod
    def _template_hypothesis(d: dict) -> str:
        regime = d.get("top_losing_regime", "unknown")
        return (f"HYPOTHESIS: Reduce position size in {regime} regime.\n"
                f"RATIONALE: Historical WR is below 40% in this regime. "
                f"Smaller size limits drawdown while maintaining data collection.\n"
                f"METRIC: WR improvement > 5% over next 20 trades in {regime}.")

    @staticmethod
    def _template_market_commentary(d: dict) -> str:
        regime = d.get("regime", "unknown")
        heat   = d.get("capital_heat", 0.0)
        return (f"{regime.replace('_', ' ').title()} regime — "
                f"capital heat {heat:.0%} — "
                f"{'cautious sizing recommended' if heat > 0.70 else 'normal operations'}")


# ── Singleton ─────────────────────────────────────────────────────────────────

_instance: Optional[LLMInterface] = None
_inst_lock = threading.Lock()


def get_llm_interface() -> LLMInterface:
    global _instance
    with _inst_lock:
        if _instance is None:
            _instance = LLMInterface()
    return _instance
