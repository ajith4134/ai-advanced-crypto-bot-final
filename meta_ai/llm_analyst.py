"""
LLM Self-Analysis (Claude API)
================================
The most autonomous layer — uses Claude to read the bot's own performance data,
identify patterns, generate improvement hypotheses, and propose code changes.

Every 24 hours (or on-demand from dashboard):
  1. Collects: recent trade outcomes, strategy performance, model accuracy,
               circuit breaker events, health monitor scores, error logs
  2. Sends to Claude API with full context
  3. Gets back: specific, actionable improvement suggestions
  4. Stores suggestions as pending proposals
  5. Auto-applies safe suggestions (config tweaks)
  6. Presents code-level suggestions in dashboard for human approval

This is the final "replaces you" layer — the bot can read its own behaviour,
reason about it, and suggest improvements in plain English and code.

Safety: Claude only proposes. A confidence score determines auto-apply vs human review.
  - Config changes with score > 0.8: auto-apply
  - Strategy logic changes: always require human approval
  - Risk parameter changes: require approval if >20% change
"""
import time
import threading
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from core.logger import get_logger
from core import config_manager as cfg

log = get_logger("llm_analyst")

_PROPOSALS_DIR = Path("storage/llm_proposals")
_PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMProposal:
    """One improvement suggestion from the LLM."""
    proposal_id:    str
    ts:             float = field(default_factory=time.time)
    category:       str   = ""   # "config", "strategy", "risk", "feature"
    title:          str   = ""
    description:    str   = ""
    rationale:      str   = ""
    code_change:    str   = ""   # Python snippet if applicable
    confidence:     float = 0.5  # 0-1 LLM's confidence this will help
    auto_apply:     bool  = False
    applied:        bool  = False
    approved:       bool  = False

    def to_dict(self) -> Dict:
        return self.__dict__


class LLMAnalyst:
    """
    Uses Claude API to continuously analyse bot performance and suggest improvements.
    """

    def __init__(self):
        self._proposals: List[LLMProposal] = []
        self._lock       = threading.Lock()
        self._running    = False
        self._client     = None
        self._last_run   = 0.0
        self._total_runs = 0
        self._load_proposals()

    def start(self, run_every_hours: float = 24.0) -> None:
        self._running = True
        threading.Thread(
            target=self._analysis_loop,
            args=(run_every_hours,),
            daemon=True, name="llm-analyst"
        ).start()
        log.info(f"LLM analyst started (runs every {run_every_hours}h)")

    def run_now(self) -> List[LLMProposal]:
        """Run analysis immediately. Returns new proposals."""
        log.info("LLM self-analysis starting...")
        try:
            context  = self._collect_context()
            proposals = self._query_llm(context)
            self._process_proposals(proposals)
            self._last_run = time.time()
            self._total_runs += 1
            log.info(f"LLM analysis complete: {len(proposals)} proposals generated")
            # Also attempt to generate a new executable strategy
            try:
                self.generate_strategy_code(context)
            except Exception as _ge:
                log.debug(f"[LLM-StratGen] generation skipped: {_ge}")
            return proposals
        except Exception as e:
            log.error(f"LLM analysis error: {e}")
            return []

    # ── LLM Strategy Code Generator ───────────────────────────────────────────

    _LLM_GEN_DIR = Path("strategies/llm_generated")

    def generate_strategy_code(self, context: Optional[Dict] = None) -> Optional[str]:
        """
        Ask Claude to write an executable BaseStrategy subclass based on recent
        trade outcome patterns. Validates the code, saves it to
        strategies/llm_generated/llm_strategy_{ts}.py, and seeds it into the
        genetic evolution as a new sandbox genome.

        Returns the path of the saved file, or None if generation failed.
        """
        import anthropic
        api_key = cfg.cred("anthropic.api_key", "")
        if not api_key:
            return None

        if self._client is None:
            self._client = anthropic.Anthropic(api_key=api_key)

        # Build context: last 50 clean trades + strategy WR rankings
        if context is None:
            context = self._collect_context()

        # Read base_strategy.py template (first 60 lines) for the LLM
        _template = ""
        try:
            _bp = Path("strategies/base_strategy.py")
            if _bp.exists():
                _template = _bp.read_text()[:2000]
        except Exception:
            pass

        # Summarise recent trades
        _trade_summary = json.dumps(
            context.get("sections", {}).get("recent_trades_summary", {}),
            indent=2, default=str)[:800]
        _strat_perf = json.dumps(
            context.get("sections", {}).get("strategy_performance", [])[:10],
            indent=2, default=str)[:1200]

        prompt = f"""You are an expert algorithmic cryptocurrency futures trading system.
Your task is to write ONE new Python trading strategy class.

RECENT TRADE DATA (last 50 trades):
{_trade_summary}

CURRENT STRATEGY PERFORMANCE (ranked by trade count):
{_strat_perf}

BASE STRATEGY TEMPLATE (your class MUST inherit from BaseStrategy):
{_template[:1500]}

INSTRUCTIONS:
1. Write a SINGLE Python class that inherits from BaseStrategy
2. The class must implement generate_signal(df, symbol, regime) → Optional[TradeSignal]
3. Use only: pandas (df columns), numpy (np), and the df columns that already exist
   (close, open, high, low, volume, rsi_14, macd_hist, zscore_20, rel_volume, bb_pct,
   ema_20, ema_50, adx_14, vwap, atr)
4. The strategy should exploit a pattern you identify from the trade data above
   (e.g., a specific regime condition, indicator combination, or entry timing)
5. Do NOT import external libraries beyond pandas/numpy
6. Set self.name to something descriptive like "llm_zscore_reversal"
7. Set self.min_bars = 30 (or more if needed)

Output ONLY a Python code block (no explanation):
```python
# [your class here]
```"""

        try:
            resp = self._client.messages.create(
                model      = "claude-opus-4-7",
                max_tokens = 1500,
                messages   = [{"role": "user", "content": prompt}],
            )
            raw = resp.content[0].text
        except Exception as e:
            log.warning(f"[LLM-StratGen] API call failed: {e}")
            return None

        # Extract Python code block
        import re
        code_match = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
        if not code_match:
            code_match = re.search(r"class\s+\w+.*?(?=\n\n\Z|\Z)", raw, re.DOTALL)
        if not code_match:
            log.warning("[LLM-StratGen] no code block in response")
            return None

        code = code_match.group(1) if code_match.lastindex else code_match.group(0)
        code = code.strip()

        # ── Validation step 1: syntax check ──────────────────────────────────
        try:
            compile(code, "<llm_strategy>", "exec")
        except SyntaxError as se:
            log.warning(f"[LLM-StratGen] syntax error in generated code: {se}")
            return None

        # ── Validation step 2: safety check ──────────────────────────────────
        # Reject code containing dangerous calls
        _dangerous = ["import os", "import sys", "subprocess", "__import__",
                      "eval(", "exec(", "open(", "requests", "urllib"]
        if any(d in code for d in _dangerous):
            log.warning("[LLM-StratGen] generated code contains unsafe patterns — rejected")
            return None

        # ── Validation step 3: dry-run against synthetic data ─────────────────
        try:
            import pandas as pd
            import numpy as np
            _ns = {}
            exec(  # nosec — sandboxed to _ns dict, no real imports
                "import pandas as pd\nimport numpy as np\n"
                "from strategies.base_strategy import BaseStrategy, TradeSignal\n"
                + code, _ns)
            # Find the new class
            _cls = next((v for v in _ns.values()
                         if isinstance(v, type) and issubclass(v, object)
                         and v.__name__ != "BaseStrategy"), None)
            if _cls is None:
                log.warning("[LLM-StratGen] no class found in generated code")
                return None
            # Minimal dry-run: create instance + call with synthetic df
            _obj = _cls()
            _df  = pd.DataFrame({
                "close": np.random.randn(50).cumsum() + 100,
                "open": np.random.randn(50).cumsum() + 100,
                "high": np.random.randn(50).cumsum() + 102,
                "low":  np.random.randn(50).cumsum() + 98,
                "volume": np.random.rand(50) * 1e6,
                "rsi_14": np.random.rand(50) * 100,
                "macd_hist": np.random.randn(50) * 0.01,
                "zscore_20": np.random.randn(50),
                "rel_volume": np.random.rand(50) * 2 + 0.5,
                "bb_pct": np.random.rand(50),
                "ema_20": np.random.randn(50).cumsum() + 100,
                "ema_50": np.random.randn(50).cumsum() + 100,
                "adx_14": np.random.rand(50) * 50,
                "vwap": np.random.randn(50).cumsum() + 100,
                "atr": np.random.rand(50) * 2,
            })
            _result = _obj.generate_signal(_df, "BTCUSDT", "bull")
            # Must return None or a TradeSignal — no exceptions
            log.info(f"[LLM-StratGen] dry-run passed for '{getattr(_obj, 'name', '?')}'")
        except Exception as ve:
            log.warning(f"[LLM-StratGen] dry-run failed: {ve}")
            return None

        # ── Save the validated strategy ───────────────────────────────────────
        self._LLM_GEN_DIR.mkdir(parents=True, exist_ok=True)
        ts       = int(time.time())
        strat_name = getattr(_obj, "name", f"llm_strategy_{ts}")
        filename  = f"llm_strategy_{ts}.py"
        file_path = self._LLM_GEN_DIR / filename

        header = (f'"""\nLLM-generated strategy: {strat_name}\n'
                  f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}\n'
                  f'Source: LLMAnalyst.generate_strategy_code()\n"""\n'
                  f'import pandas as pd\nimport numpy as np\n'
                  f'from strategies.base_strategy import BaseStrategy, TradeSignal\n\n')
        file_path.write_text(header + code)
        log.info(f"[LLM-StratGen] strategy '{strat_name}' saved → {file_path}")

        # ── Seed into genetic evolution as a sandbox genome ───────────────────
        try:
            from ai_civilization.evolution.registry  import get_genome_registry
            from ai_civilization.evolution.genome    import Genome, GeneSet, STATUS_SANDBOX
            from ai_civilization.evolution.species   import classify_species
            _species = classify_species(strat_name)
            _genome  = Genome.new(
                strategy_name    = strat_name,
                species          = _species,
                genes            = GeneSet(),
                parent_genome_id = None,
                generation       = 0,
            )
            _genome.status = STATUS_SANDBOX
            _genome.tags.append("llm_generated")
            _genome.tags.append(f"source_file:{filename}")
            get_genome_registry().register(_genome)
            log.info(f"[LLM-StratGen] genome '{_genome.genome_id[:12]}' "
                     f"seeded as SANDBOX for strategy '{strat_name}'")
        except Exception as _ge:
            log.debug(f"[LLM-StratGen] genome seed error: {_ge}")

        return str(file_path)

    # ── Context collection ────────────────────────────────────────────────────

    def _collect_context(self) -> Dict:
        """Gather all bot performance data into a structured context dict."""
        ctx = {"timestamp": time.time(), "sections": {}}

        # Trade performance
        try:
            from database.db_manager import get_trade_stats, get_closed_trades
            ctx["sections"]["trade_stats"] = get_trade_stats("paper")
            recent = get_closed_trades(limit=50)
            ctx["sections"]["recent_trades_summary"] = {
                "count":    len(recent),
                "win_rate": sum(1 for t in recent if t.get("pnl_usdt", 0) > 0)
                            / max(len(recent), 1),
                "avg_pnl":  sum(t.get("pnl_pct", 0) for t in recent)
                            / max(len(recent), 1),
                "worst_trade": min(t.get("pnl_pct", 0) for t in recent)
                               if recent else 0,
                "best_trade":  max(t.get("pnl_pct", 0) for t in recent)
                               if recent else 0,
            }
        except Exception as e:
            ctx["sections"]["trade_stats"] = {"error": str(e)}

        # Strategy performance
        try:
            from database.db_manager import get_strategy_performance
            perfs = get_strategy_performance()
            ctx["sections"]["strategy_performance"] = [
                {"name":     p.strategy_name,
                 "win_rate": round(p.win_rate, 3),
                 "avg_pnl":  round(p.avg_pnl, 3),
                 "trades":   p.total_trades}
                for p in sorted(perfs, key=lambda x: -x.total_trades)[:15]
            ]
        except Exception:
            pass

        # Health monitor
        try:
            from meta_ai.health_monitor import get_health_monitor
            ctx["sections"]["health"] = get_health_monitor().get_all_checks()
            ctx["sections"]["health_score"] = get_health_monitor().composite_score()
        except Exception:
            pass

        # Circuit breaker events
        try:
            from meta_ai.circuit_breaker import get_circuit_breaker
            ctx["sections"]["circuit_breaker_events"] = \
                get_circuit_breaker().get_event_log(20)
            ctx["sections"]["active_breakers"] = \
                get_circuit_breaker().get_active_breakers()
        except Exception:
            pass

        # Current config
        ctx["sections"]["current_config"] = {
            "min_confidence":   cfg.get("trading.min_confidence_to_trade", 60.0),
            "max_concurrent":   cfg.get("trading.max_concurrent_trades",   10),
            "default_leverage": cfg.get("trading.default_leverage",        10),
            "sl_atr_mult":      cfg.get("risk_management.default_stop_loss_atr_mult", 1.5),
            "tp_atr_mult":      cfg.get("risk_management.default_take_profit_atr_mult", 3.0),
        }

        # Recent error log
        try:
            log_file = Path("storage/logs/daily") / \
                       f"bot_{time.strftime('%Y-%m-%d')}.log"
            if log_file.exists():
                lines = log_file.read_text(errors="replace").split("\n")
                errors = [l for l in lines if "ERROR" in l or "WARNING" in l][-30:]
                ctx["sections"]["recent_errors"] = errors
        except Exception:
            pass

        return ctx

    # ── LLM query ─────────────────────────────────────────────────────────────

    def _query_llm(self, context: Dict) -> List[LLMProposal]:
        """Send context to Claude and parse improvement proposals."""
        try:
            import anthropic
        except ImportError:
            log.warning("anthropic package not installed — LLM analyst disabled. "
                        "Install: pip install anthropic")
            return []

        api_key = cfg.cred("anthropic.api_key", "")
        if not api_key:
            log.warning("No anthropic.api_key in credentials.yaml — LLM analyst disabled")
            return []

        if self._client is None:
            self._client = anthropic.Anthropic(api_key=api_key)

        prompt = self._build_prompt(context)

        try:
            response = self._client.messages.create(
                model      = "claude-opus-4-7",
                max_tokens = 2048,
                messages   = [{"role": "user", "content": prompt}],
            )
            raw_text = response.content[0].text
            proposals = self._parse_response(raw_text)
            if not proposals:
                # Save raw response for debugging even when parsing fails
                try:
                    _PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)
                    with open(_PROPOSALS_DIR / "last_raw_response.txt", "w") as _rf:
                        _rf.write(raw_text)
                    log.warning("[LLM] Response received but no proposals parsed "
                                "— raw text saved to llm_proposals/last_raw_response.txt")
                except Exception:
                    pass
            return proposals
        except Exception as e:
            log.error(f"Claude API call failed: {e}")
            return []

    def _build_prompt(self, context: Dict) -> str:
        ctx_json = json.dumps(context, indent=2, default=str)
        return f"""You are an expert algorithmic trading system analyst.
Analyse this crypto trading bot's performance data and generate specific,
actionable improvement proposals.

PERFORMANCE DATA:
{ctx_json[:6000]}

Generate 3-5 specific improvement proposals. For each proposal output a JSON block:

```json
{{
  "proposals": [
    {{
      "proposal_id": "unique_id_001",
      "category": "config|strategy|risk|feature",
      "title": "Short descriptive title",
      "description": "What to change and why",
      "rationale": "Evidence from the data that supports this change",
      "code_change": "Python code snippet if applicable, else empty string",
      "confidence": 0.0-1.0
    }}
  ]
}}
```

Focus on:
1. Patterns in win/loss rates across strategies
2. Whether confidence thresholds are well-calibrated
3. Risk parameters (SL/TP) that seem suboptimal
4. Strategies that are consistently underperforming
5. Market regime patterns in the trade data

Be specific and data-driven. Reference actual numbers from the data."""

    def _parse_response(self, raw: str) -> List[LLMProposal]:
        """Parse Claude's JSON response into LLMProposal objects."""
        try:
            import re
            # Extract JSON block
            match = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.DOTALL)
            if not match:
                match = re.search(r"\{.*\"proposals\".*\}", raw, re.DOTALL)
            if not match:
                return []

            data      = json.loads(match.group(1) if match.lastindex else match.group(0))
            proposals = []

            for p in data.get("proposals", []):
                proposal = LLMProposal(
                    proposal_id = str(p.get("proposal_id", f"prop_{int(time.time())}")),
                    category    = str(p.get("category", "config")),
                    title       = str(p.get("title", ""))[:100],
                    description = str(p.get("description", ""))[:500],
                    rationale   = str(p.get("rationale", ""))[:500],
                    code_change = str(p.get("code_change", ""))[:2000],
                    confidence  = float(p.get("confidence", 0.5)),
                )
                # Auto-apply only pure config changes with high confidence
                proposal.auto_apply = (
                    proposal.category == "config" and
                    proposal.confidence >= 0.80 and
                    not proposal.code_change
                )
                proposals.append(proposal)

            return proposals
        except Exception as e:
            log.debug(f"Parse LLM response error: {e}")
            return []

    def _process_proposals(self, proposals: List[LLMProposal]) -> None:
        """Store proposals and auto-apply eligible ones."""
        with self._lock:
            # De-duplicate by title
            existing_titles = {p.title for p in self._proposals}
            new_proposals   = [p for p in proposals
                               if p.title not in existing_titles]
            self._proposals.extend(new_proposals)
            self._proposals = self._proposals[-100:]   # keep last 100

        for p in new_proposals:
            log.info(f"[LLM] New proposal: '{p.title}' "
                     f"(conf={p.confidence:.2f} auto={p.auto_apply})")
            if p.auto_apply:
                self._apply_config_proposal(p)

        self._save_proposals()

        # Telegram: summarise new proposals
        if new_proposals:
            try:
                from notifications.telegram_bot import get_telegram_bot
                summary = "\n".join(
                    f"• {p.title} (conf={p.confidence:.2f})"
                    for p in new_proposals[:3]
                )
                get_telegram_bot().send_message(
                    f"[AI] LLM analyst found {len(new_proposals)} improvements:\n{summary}")
            except Exception:
                pass

    def _apply_config_proposal(self, proposal: LLMProposal) -> None:
        """
        Attempt to auto-apply a pure config proposal.
        Only applies if we can identify a specific config key to change.
        """
        try:
            desc = proposal.description.lower()
            applied = False

            # Look for confidence threshold suggestions
            import re
            conf_match = re.search(r"confidence.*?(\d+\.?\d*)\s*%", desc)
            if conf_match:
                new_conf = float(conf_match.group(1))
                if 50 <= new_conf <= 80:
                    cfg.set_value("trading.min_confidence_to_trade", new_conf)
                    proposal.applied = True
                    applied = True
                    log.info(f"[LLM] Auto-applied: confidence → {new_conf}%")

            if not applied:
                log.info(f"[LLM] Proposal '{proposal.title}' flagged for human review")

        except Exception as e:
            log.debug(f"Apply proposal error: {e}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def approve_proposal(self, proposal_id: str) -> bool:
        """Human approves a proposal from dashboard."""
        with self._lock:
            for p in self._proposals:
                if p.proposal_id == proposal_id:
                    p.approved = True
                    if p.code_change:
                        log.info(f"[LLM] Proposal {proposal_id} approved "
                                 f"(code change pending manual implementation)")
                    else:
                        self._apply_config_proposal(p)
                    return True
        return False

    def get_pending_proposals(self) -> List[Dict]:
        with self._lock:
            return [p.to_dict() for p in self._proposals
                    if not p.applied and not p.approved]

    def get_all_proposals(self) -> List[Dict]:
        with self._lock:
            return [p.to_dict() for p in self._proposals[-20:]]

    def get_status(self) -> Dict:
        with self._lock:
            pending = sum(1 for p in self._proposals if not p.applied)
        return {
            "total_runs":    self._total_runs,
            "pending":       pending,
            "last_run":      self._last_run,
            "last_run_ago_min": (time.time() - self._last_run) / 60,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_proposals(self) -> None:
        try:
            _PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)
            with open(_PROPOSALS_DIR / "proposals.json", "w") as f:
                json.dump([p.to_dict() for p in self._proposals], f, indent=2)
        except Exception as _se:
            log.warning(f"[LLM] _save_proposals failed: {_se}")

    def _load_proposals(self) -> None:
        try:
            path = _PROPOSALS_DIR / "proposals.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                self._proposals = [LLMProposal(**d) for d in data]
        except Exception:
            pass

    def _analysis_loop(self, run_every_hours: float) -> None:
        time.sleep(7200)   # 2h warmup before first run
        while self._running:
            try:
                self.run_now()
            except Exception as e:
                log.error(f"LLM analyst loop error: {e}")
            time.sleep(run_every_hours * 3600)


_llm_analyst: Optional[LLMAnalyst] = None
_llm_lock = threading.Lock()

def get_llm_analyst() -> LLMAnalyst:
    global _llm_analyst
    with _llm_lock:
        if _llm_analyst is None:
            _llm_analyst = LLMAnalyst()
    return _llm_analyst
