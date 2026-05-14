"""
Reasoning — pure local text generation + analysis + hypothesis synthesis.

  template_nlg            — centralized rendering for dashboard / logs / debate text
  post_mortem_batch       — factor clustering across many trades (extends Step 4)
  hypothesis_synthesizer  — non-LLM strategy idea generator (consumes memory +
                            evolution + world model)
  llm_interface           — empty slot. v1 raises NotImplementedError; v2 may plug
                            Ollama / Groq / OpenAI / etc behind this interface.

v1 ships zero LLM dependency. The civilization works entirely with local code.
"""
from ai_civilization.reasoning.template_nlg          import (
    render_civilization_status,
    render_world_snapshot,
    render_meta_audit,
    render_promotion_criteria,
    render_genome_card,
    render_agent_card,
    render_enriched_verdict,
)
from ai_civilization.reasoning.post_mortem_batch     import (
    BatchPostMortem, run_batch_post_mortem,
)
from ai_civilization.reasoning.hypothesis_synthesizer import (
    Hypothesis, HypothesisSynthesizer, get_hypothesis_synthesizer,
)
from ai_civilization.reasoning.llm_interface         import (
    LLMInterface, LLMNotEnabledError,
)

__all__ = [
    "render_civilization_status",
    "render_world_snapshot",
    "render_meta_audit",
    "render_promotion_criteria",
    "render_genome_card",
    "render_agent_card",
    "render_enriched_verdict",
    "BatchPostMortem", "run_batch_post_mortem",
    "Hypothesis", "HypothesisSynthesizer", "get_hypothesis_synthesizer",
    "LLMInterface", "LLMNotEnabledError",
]
