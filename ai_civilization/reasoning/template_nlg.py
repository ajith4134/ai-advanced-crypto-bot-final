"""
Template NLG — centralized text rendering for the civilization.

Every renderer takes structured data and produces grounded, factual prose.
No LLM. No hallucination. Each word maps to a real number. Dashboard widgets
and logs both use these renderers so output is consistent across surfaces.
"""
from typing import Any


# ── Civilization status ──────────────────────────────────────────────────────

def render_civilization_status() -> str:
    lines: list[str] = []

    # Control mode + kill switch
    try:
        from ai_civilization.control_mode import get_control
        from ai_civilization.governance.kill_switch import get_kill_switch
        ctl = get_control().status()
        ks = get_kill_switch().status()
        lines.append(
            f"Control mode: {ctl['mode']}  bot_mode={ctl['bot_mode']}  "
            f"kill_switch_engaged={ks['engaged']}"
        )
    except Exception:
        pass

    # Genome counts
    try:
        from ai_civilization.evolution.registry import get_genome_registry
        reg = get_genome_registry()
        n_active   = len([g for g in reg.all() if g.status == "active"])
        n_sandbox  = len([g for g in reg.all() if g.status == "sandbox"])
        n_grave    = len([g for g in reg.all() if g.status == "graveyard"])
        lines.append(
            f"Genomes: {n_active} active / {n_sandbox} sandbox / {n_grave} graveyard"
        )
    except Exception:
        pass

    # Agent society
    try:
        from ai_civilization.society.registry import get_registry
        ar = get_registry()
        lines.append(
            f"Agents: {ar.count_active()} active / {ar.count()} total"
        )
    except Exception:
        pass

    # Memory tiers
    try:
        from ai_civilization.memory import (
            get_short_term, get_episodic, get_semantic, get_procedural,
            get_psychological, get_strategic,
        )
        lines.append(
            "Memory: "
            f"short={get_short_term().count()}  episodic={get_episodic().count()}  "
            f"semantic={get_semantic().count()}  procedural={get_procedural().count()}  "
            f"psych={get_psychological().count()}  strategic={get_strategic().count()}"
        )
    except Exception:
        pass

    # Last meta-board health
    try:
        from ai_civilization.councils.meta import get_meta_council_board
        last = get_meta_council_board().last_audit() or {}
        councils = last.get("councils") or {}
        if councils:
            health = {n: d.get("overall_health") for n, d in councils.items()}
            lines.append(f"Meta health: {health}")
    except Exception:
        pass

    # Reflection counters
    try:
        from ai_civilization.reflection import get_reflector
        s = get_reflector().status()
        lines.append(
            f"Reflection: post_mortems={s['post_mortems_run']}  "
            f"lessons_added={s['lessons_added']}  "
            f"episodic_recorded={s['episodic_recorded']}"
        )
    except Exception:
        pass

    return "\n".join(lines) if lines else "(civilization status unavailable)"


# ── World snapshot ───────────────────────────────────────────────────────────

def render_world_snapshot(snapshot=None) -> str:
    try:
        if snapshot is None:
            from ai_civilization.world_model import get_world_model
            snapshot = get_world_model().snapshot()
    except Exception:
        return "(world snapshot unavailable)"
    return (
        f"[World @ {snapshot.timestamp}]\n"
        f"  regime={snapshot.regime.regime} "
        f"conf={snapshot.regime.confidence:.2f} "
        f"continuation={snapshot.regime.continuation_prob:.2f}\n"
        f"  liquidity={snapshot.liquidity.health:.2f} flags={snapshot.liquidity.flags}\n"
        f"  fear_greed={snapshot.fear_greed.fear_greed:+.2f} ({snapshot.fear_greed.label})\n"
        f"  -> {snapshot.awareness.summary_text}"
    )


# ── Meta-board audit ─────────────────────────────────────────────────────────

def render_meta_audit(audit_dict: dict) -> str:
    if not audit_dict:
        return "(no meta audit available)"
    lines = [
        f"[Meta-Council Board] overall_health={audit_dict.get('overall_health')}  "
        f"ts={audit_dict.get('timestamp')}"
    ]
    for cname, cdata in (audit_dict.get("councils") or {}).items():
        lines.append(f"  - {cname} ({cdata.get('overall_health')})")
        for issue in cdata.get("issues", []) or []:
            lines.append(f"      [{issue['severity'].upper()}] "
                         f"{issue['code']}: {issue['message']}")
    return "\n".join(lines)


# ── Promotion criteria ───────────────────────────────────────────────────────

def render_promotion_criteria(report) -> str:
    if not report or not getattr(report, "criteria", None):
        return "(no promotion criteria available)"
    head = (
        f"[Trust Graduation Gate -> {report.target_stage}]  "
        f"all_passed={report.all_passed}"
    )
    rows = [head]
    for c in report.criteria:
        mark = "OK " if c.passed else "ERR"
        cur = c.current
        if isinstance(cur, float):
            cur_s = f"{cur:.2f}"
        else:
            cur_s = str(cur)
        req = c.required
        if isinstance(req, float):
            req_s = f"{req:.2f}"
        else:
            req_s = str(req)
        rows.append(f"  [{mark}] {c.label}  current={cur_s}  required={req_s}")
        if c.blocking_message:
            rows.append(f"        -> {c.blocking_message}")
    if report.blocking_summary:
        rows.append(f"  blocking_summary: {report.blocking_summary}")
    return "\n".join(rows)


# ── Genome card ──────────────────────────────────────────────────────────────

def render_genome_card(genome) -> str:
    return (
        f"[Genome {genome.genome_id}]\n"
        f"  strategy={genome.strategy_name}  species={genome.species}  "
        f"status={genome.status}  generation={genome.generation}\n"
        f"  performance: n={genome.n_trades}  WR={genome.win_rate:.2f}  "
        f"avg_pnl={genome.avg_pnl_pct:+.2f}  sharpe={genome.sharpe:+.2f}  "
        f"max_dd={genome.max_drawdown_pct:+.2f}\n"
        f"  ranking: trust={genome.trust_score:.2f}  "
        f"robust={genome.robustness_score:.2f}  "
        f"anti_frag={genome.anti_fragility_score:.2f}  "
        f"overfit={genome.overfitting_risk_score:.2f}  "
        f"calib={genome.confidence_calibration_score:.2f}\n"
        f"  regime_compat: {genome.regime_compatibility}\n"
        f"  parent: {genome.parent_genome_id or '(none)'}  "
        f"crossbred_from: {genome.crossbreed_parents}"
    )


# ── Agent card ───────────────────────────────────────────────────────────────

def render_agent_card(agent) -> str:
    perf = agent.performance
    return (
        f"[Agent {agent.agent_id}]\n"
        f"  kind={agent.kind}  name={agent.name}  status={agent.status}\n"
        f"  specialization={agent.specialization}  generation={agent.lineage.generation}\n"
        f"  trust={agent.trust_score:.2f}  confidence={agent.confidence:.2f}  "
        f"WR={perf.win_rate():.2f} ({perf.decisions_made} decisions)  "
        f"recent_WR={perf.recent_win_rate(25):.2f}  "
        f"avg_pnl={perf.avg_pnl_attributed:+.2f}\n"
        f"  bias: {agent.personality_bias}\n"
        f"  parent: {agent.lineage.parent_id or '(none)'}"
    )


# ── EnrichedVerdict (Step 2 + civ analysis) ─────────────────────────────────

def render_enriched_verdict(v) -> str:
    base_line = (
        f"base.decision={v.decision}  size_x{v.size_multiplier:.2f}  "
        f"sl_tighten={v.sl_tighten_pct:.0f}%  defer={v.defer_pct:.2f}"
    )
    civ_line = ""
    if v.civ_decision is not None:
        civ_line = (
            f"\ncivilization.decision={v.civ_decision}  "
            f"size_x{(v.civ_size_multiplier or 1.0):.2f}  "
            f"sl_tighten={(v.civ_sl_tighten_pct or 0.0):.0f}%"
        )
    parts = [f"[Verdict trade={v.trade_id}]\n  {base_line}{civ_line}"]
    if v.alpha_thesis:
        parts.append("  " + v.alpha_thesis.thesis_text.replace("\n", "\n  "))
    if v.catastrophe_report:
        parts.append("  " + v.catastrophe_report.threat_text.replace("\n", "\n  "))
    if v.governor_decision:
        parts.append("  " + v.governor_decision.reasoning_text.replace("\n", "\n  "))
    return "\n".join(parts)
